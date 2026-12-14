"""
backend/ai/ml_bridge.py — Pont OSINT scrapers → ML → SHAP → LLM

ARCHITECTURE FINALE :
  ─────────────────────────────────────────────────────────────────────────
  Pour target_type == "ip" :
    • OSINT (Shodan, VirusTotal, AbuseIPDB, OTX) = sources indépendantes.
    • Modèle ML A0 = ip_best_model_tuned.joblib (XGBoost, seuil=0.50)
      → 5 features comportementales UNIQUEMENT.
      → VT / AbuseIPDB / OTX ne rentrent PAS dans ce modèle.
      → Résultat dans "ip_ml" (ip_ml_score, ip_ml_label, ip_ml_level).
    • L'ancien pipeline XGBoost OSINT (6 features VT+AbuseIPDB) est DÉSACTIVÉ
      pour les IPs — conservé en backup dans ml_pipeline.py.

  Pour target_type == "domain" :
    • OSINT (VT, Whois, AbuseIPDB, OTX, URLhaus) = sources indépendantes.
    • Modèle ML Domain = domain_model.joblib (ExtraTrees, seuil=0.45)
      → 65 features lexicales UNIQUEMENT (13 num + 52 TLD one-hot).
      → VT / AbuseIPDB / OTX / Whois ne rentrent PAS dans ce modèle.
      → Résultat dans "domain_ml" (domain_ml_score, domain_ml_label, domain_ml_level).
    • Le LLM contextualise OSINT + ML Domain sans les fusionner.

  Pour les autres types (url, email, username, phone) :
    • Pipeline XGBoost OSINT (6 features) + SHAP + LLM = inchangé.

Règles fondamentales :
  - Une donnée absente reste None/NaN. On ne substitue jamais par 0.
  - risk_probability/label/level IP viennent EXCLUSIVEMENT de ip_model (A0).
  - risk_probability/label/level Domain viennent EXCLUSIVEMENT de domain_model.
  - Pour les autres types : viennent de ml_pipeline (XGBoost OSINT).
  - Le LLM ne peut jamais modifier les scores ML — lecture seule.
  - SHAP explique la prédiction locale (autres types uniquement).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Extraction des features depuis les résultats scrapers
# ---------------------------------------------------------------------------

def _safe(val: Any) -> Optional[float]:
    """Retourne float ou None si manquant / NaN. Ne substitue jamais par 0."""
    if val is None:
        return None
    try:
        v = float(val)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def extract_features_from_scrapers(
    scraper_results: List[Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    """
    Extrait les 6 features ML depuis les résultats bruts des scrapers OSINT.

    Mapping source → features :
      virustotal  → vt_malicious    (data.malicious)
                  → vt_suspicious   (data.suspicious)
      whois       → domain_age_days (data.domain_age_days)
      shodan      → ports_open_count (len(data.ports) ou data.ports_open)
      abuseipdb   → abuse_score     (data.abuse_confidence_score)
                  → abuse_reports   (data.total_reports)

    Retourne un dict avec les 6 clés. Valeur None = donnée absente.
    XGBoost gère les NaN nativement — ne pas remplacer par 0.
    """
    features: Dict[str, Optional[float]] = {
        "vt_malicious":    None,
        "vt_suspicious":   None,
        "domain_age_days": None,
        "ports_open_count": None,
        "abuse_score":     None,
        "abuse_reports":   None,
    }

    for item in scraper_results:
        source = item.get("source", "")
        result = item.get("result", {})
        if not isinstance(result, dict) or result.get("status") != "success":
            continue
        data = result.get("data", {})
        if not isinstance(data, dict):
            continue

        # ── VirusTotal → vt_malicious, vt_suspicious ────────────────────────
        if source == "virustotal":
            v_mal = _safe(data.get("malicious"))
            v_sus = _safe(data.get("suspicious"))
            # Prendre la valeur non-None la plus élevée (plusieurs passes possibles)
            if v_mal is not None:
                features["vt_malicious"] = (
                    max(features["vt_malicious"], v_mal)
                    if features["vt_malicious"] is not None else v_mal
                )
            if v_sus is not None:
                features["vt_suspicious"] = (
                    max(features["vt_suspicious"], v_sus)
                    if features["vt_suspicious"] is not None else v_sus
                )

        # ── WHOIS → domain_age_days ─────────────────────────────────────────
        elif source == "whois":
            age = _safe(data.get("domain_age_days"))
            if age is not None and features["domain_age_days"] is None:
                features["domain_age_days"] = age

        # ── Shodan → ports_open_count ────────────────────────────────────────
        elif source == "shodan":
            # Priorité : ports_open (liste) > ports_open (count direct)
            ports_raw = data.get("ports")
            if isinstance(ports_raw, list):
                features["ports_open_count"] = float(len(ports_raw))
            elif isinstance(ports_raw, str) and "|" in ports_raw:
                features["ports_open_count"] = float(
                    len([p for p in ports_raw.split("|") if p.strip()])
                )
            else:
                count = _safe(data.get("ports_open")) or _safe(data.get("ports_open_count"))
                if count is not None and features["ports_open_count"] is None:
                    features["ports_open_count"] = count

        # ── AbuseIPDB → abuse_score, abuse_reports ───────────────────────────
        elif source == "abuseipdb":
            score   = _safe(data.get("abuse_confidence_score"))
            reports = _safe(data.get("total_reports"))
            if score is not None and features["abuse_score"] is None:
                features["abuse_score"] = score
            if reports is not None and features["abuse_reports"] is None:
                features["abuse_reports"] = reports

    logger.debug("Features extraites : %s", features)
    return features


def extract_osint_context(
    scraper_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Extrait le contexte OSINT étendu pour le LLM (au-delà des 5 features A0).
    Ces données enrichissent l'analyse narrative — elles ne servent PAS de
    features au modèle ML.

    Champs remontés :
      VirusTotal  → vt_malicious, vt_suspicious, country
      AbuseIPDB   → abuse_score, abuse_reports, abuse_categories,
                    is_tor, distinct_reporters
      Shodan      → ports_open (liste), vulnerability_count, max_cvss,
                    has_known_exploited_vulnerability, kev_count, isp, country
      OTX/ThreatFox → malware_family, threat_type, otx_pulse_count,
                       otx_risk_score, otx_adversaries
      WHOIS       → registrar, recently_created, country
    """
    ctx: Dict[str, Any] = {
        # VirusTotal
        "vt_malicious":                    None,
        "vt_suspicious":                   None,
        # AbuseIPDB
        "abuse_score":                     None,
        "abuse_reports":                   None,
        "abuse_categories":                None,
        "is_tor":                          None,
        "distinct_reporters":              None,
        # Shodan
        "ports_open":                      None,
        "ports_open_count":                None,
        "vulnerability_count":             None,
        "max_cvss":                        None,
        "has_known_exploited_vulnerability": None,
        "kev_count":                       None,
        # Threat intelligence
        "malware_family":                  None,
        "threat_type":                     None,
        "otx_pulse_count":                 None,
        "otx_risk_score":                  None,
        "otx_adversaries":                 None,
        # URLhaus — flux de malwares URL (présent uniquement pour domain/url)
        # urlhaus_url_count > 0 ou urlhaus_online=True → signal malveillance confirmée
        "urlhaus_url_count":               None,
        "urlhaus_online":                  None,
        # Géo / réseau
        "country":                         None,
        "isp":                             None,
        # Domaine (pertinent si IP héberge un domaine)
        "registrar":                       None,
        "recently_created":                None,
        # Hash (présent uniquement pour target_type=hash)
        "hash_status":                     None,
        "hash_found":                      None,
        "total_engines":                   None,
    }

    for item in scraper_results:
        source = item.get("source", "")
        result = item.get("result", {})
        if not isinstance(result, dict) or result.get("status") != "success":
            continue
        data = result.get("data", {})
        if not isinstance(data, dict):
            continue

        if source == "virustotal":
            # Scores de réputation — critiques pour la synthèse LLM
            # Supporte deux formats de champs :
            #   IP/domain : data.malicious / data.suspicious
            #   Hash      : data.vt_malicious / data.vt_suspicious (préfixe vt_)
            if ctx["vt_malicious"] is None:
                ctx["vt_malicious"] = _safe(data.get("malicious") if data.get("malicious") is not None
                                            else data.get("vt_malicious"))
            if ctx["vt_suspicious"] is None:
                ctx["vt_suspicious"] = _safe(data.get("suspicious") if data.get("suspicious") is not None
                                             else data.get("vt_suspicious"))
            if ctx["country"] is None:
                ctx["country"] = data.get("country")
            # Hash spécifique : remonter hash_status et total_engines dans le contexte
            if ctx.get("hash_status") is None and data.get("hash_status") is not None:
                ctx["hash_status"]    = data.get("hash_status")
                ctx["hash_found"]     = data.get("hash_found")
                ctx["total_engines"]  = _safe(data.get("total_engines"))

        elif source == "abuseipdb":
            if ctx["abuse_score"] is None:
                ctx["abuse_score"] = _safe(data.get("abuse_confidence_score"))
            if ctx["abuse_reports"] is None:
                ctx["abuse_reports"] = _safe(data.get("total_reports"))
            if ctx["abuse_categories"] is None:
                ctx["abuse_categories"] = data.get("abuse_categories")
            if ctx["is_tor"] is None:
                ctx["is_tor"] = data.get("is_tor")
            if ctx["distinct_reporters"] is None:
                ctx["distinct_reporters"] = _safe(data.get("distinct_reporters"))

        elif source == "shodan":
            if ctx["country"] is None:
                ctx["country"] = data.get("country")
            if ctx["isp"] is None:
                ctx["isp"] = data.get("org") or data.get("isp")
            if ctx["vulnerability_count"] is None:
                ctx["vulnerability_count"] = _safe(data.get("vulnerability_count"))
            if ctx["max_cvss"] is None:
                ctx["max_cvss"] = _safe(data.get("max_cvss"))
            if ctx["has_known_exploited_vulnerability"] is None:
                ctx["has_known_exploited_vulnerability"] = data.get("has_known_exploited_vulnerability")
            if ctx["kev_count"] is None:
                ctx["kev_count"] = _safe(data.get("kev_count"))
            ports_raw = data.get("ports")
            if isinstance(ports_raw, list) and ctx["ports_open"] is None:
                ctx["ports_open"]       = ports_raw
                ctx["ports_open_count"] = float(len(ports_raw))
            elif isinstance(ports_raw, str) and "|" in ports_raw and ctx["ports_open"] is None:
                parts = [p for p in ports_raw.split("|") if p.strip()]
                ctx["ports_open"]       = parts
                ctx["ports_open_count"] = float(len(parts))

        elif source in ("alienvault_otx", "threatfox"):
            if ctx["malware_family"] is None:
                ctx["malware_family"] = data.get("malware_family")
            if ctx["threat_type"] is None:
                ctx["threat_type"] = data.get("threat_type")
            if source == "alienvault_otx":
                if ctx["otx_pulse_count"] is None:
                    ctx["otx_pulse_count"] = _safe(data.get("otx_pulse_count"))
                if ctx["otx_risk_score"] is None:
                    ctx["otx_risk_score"] = _safe(data.get("otx_risk_score"))
                if ctx["otx_adversaries"] is None:
                    ctx["otx_adversaries"] = data.get("otx_adversaries")

        elif source == "whois":
            if ctx["registrar"] is None:
                ctx["registrar"] = data.get("registrar")
            if ctx["recently_created"] is None:
                ctx["recently_created"] = data.get("recently_created")
            if ctx["country"] is None:
                ctx["country"] = data.get("country")

        elif source == "urlhaus":
            # URLhaus confirme la présence de l'URL dans une base de malwares
            # urlhaus_url_count > 0 ou urlhaus_online=True = preuve directe de malveillance
            # Note : malware_family N'est PAS remonté depuis URLhaus —
            # cette clé est réservée à OTX/ThreatFox (sources multi-angles).
            # URLhaus seul → MEDIUM maximum via urlhaus_url_count / urlhaus_online.
            if ctx["urlhaus_url_count"] is None:
                ctx["urlhaus_url_count"] = _safe(data.get("urlhaus_url_count"))
            if ctx["urlhaus_online"] is None:
                ctx["urlhaus_online"] = data.get("urlhaus_online")

    return ctx


# ---------------------------------------------------------------------------
# Pipeline principal : scrapers → ML → SHAP → LLM → ai_analysis
# ---------------------------------------------------------------------------

def compute_final_risk(ml_level: str, osint_level: str) -> str:
    """
    Matrice de décision ML × OSINT — 16 combinaisons exhaustives.

    Tableau complet :
      LOW   + LOW      → LOW
      LOW   + MEDIUM   → MEDIUM
      LOW   + HIGH     → MEDIUM
      LOW   + CRITICAL → HIGH
      MEDIUM + LOW     → MEDIUM
      MEDIUM + MEDIUM  → MEDIUM
      MEDIUM + HIGH    → HIGH
      MEDIUM + CRITICAL→ HIGH
      HIGH   + LOW     → MEDIUM
      HIGH   + MEDIUM  → HIGH
      HIGH   + HIGH    → HIGH
      HIGH   + CRITICAL→ CRITICAL
      CRITICAL + LOW   → HIGH
      CRITICAL + MEDIUM→ HIGH
      CRITICAL + HIGH  → CRITICAL
      CRITICAL + CRITICAL → CRITICAL

    Retourne : "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    """
    # Table de correspondance explicite — toutes les 16 combinaisons
    _MATRIX = {
        ("LOW",      "LOW"):      "LOW",
        ("LOW",      "MEDIUM"):   "MEDIUM",
        ("LOW",      "HIGH"):     "MEDIUM",
        ("LOW",      "CRITICAL"): "HIGH",
        ("MEDIUM",   "LOW"):      "MEDIUM",
        ("MEDIUM",   "MEDIUM"):   "MEDIUM",
        ("MEDIUM",   "HIGH"):     "HIGH",
        ("MEDIUM",   "CRITICAL"): "HIGH",
        ("HIGH",     "LOW"):      "MEDIUM",
        ("HIGH",     "MEDIUM"):   "HIGH",
        ("HIGH",     "HIGH"):     "HIGH",
        ("HIGH",     "CRITICAL"): "CRITICAL",
        ("CRITICAL", "LOW"):      "HIGH",
        ("CRITICAL", "MEDIUM"):   "HIGH",
        ("CRITICAL", "HIGH"):     "CRITICAL",
        ("CRITICAL", "CRITICAL"): "CRITICAL",
    }
    ml  = ml_level.upper()  if ml_level  else "LOW"
    osl = osint_level.upper() if osint_level else "LOW"
    return _MATRIX.get((ml, osl), "MEDIUM")


def compute_domain_osint_level(osint_ctx: Dict[str, Any]) -> tuple:
    """
    Calcule le niveau de risque OSINT pour un domaine.

    Sources utilisées — uniquement des indicateurs propres au domaine :
      - VirusTotal  : vt_malicious   (analyse du domaine lui-même)
      - OTX         : otx_pulse_count, otx_risk_score, malware_family
      - URLhaus     : urlhaus_url_count, urlhaus_online
      - WHOIS       : recently_created

    Sources délibérément exclues :
      - abuse_score, is_tor : proviennent de l'IP résolue au moment de la collecte,
        pas du domaine lui-même. Un domaine légitime en shared hosting ou derrière
        un CDN peut partager une IP avec des centaines d'autres domaines.
      - registrar : collecté mais non exploité dans le calcul du niveau OSINT.
        Conservé pour affichage informatif uniquement (usage futur possible).

    Seuils :
      CRITICAL : vt_malicious >= 5  OU  otx_risk_score >= 75
                 OU  malware_family présente  OU  URLhaus actif en ligne
      HIGH     : vt_malicious >= 2  OU  otx_risk_score >= 50
                 OU  otx_pulse_count >= 3  OU  URLhaus présent (non actif)
      MEDIUM   : vt_malicious >= 1  OU  otx_pulse_count >= 1
                 OU  recently_created == True
      LOW      : aucun signal

    Retourne : (level: str, signals: List[str])
    """
    vt_mal      = osint_ctx.get("vt_malicious") or 0.0
    otx_sc      = osint_ctx.get("otx_risk_score") or 0.0
    otx_pulses  = osint_ctx.get("otx_pulse_count") or 0.0
    mal_family  = osint_ctx.get("malware_family")
    urlhaus_cnt = osint_ctx.get("urlhaus_url_count") or 0.0
    urlhaus_on  = osint_ctx.get("urlhaus_online")
    recent      = osint_ctx.get("recently_created")

    signals: List[str] = []

    if vt_mal >= 1:
        signals.append(f"VT : {int(vt_mal)} moteur(s) malveillant(s)")
    if otx_pulses >= 1:
        s = f"OTX : {int(otx_pulses)} pulse(s) (score {otx_sc:.0f}/100)"
        if mal_family:
            s += f" — {mal_family}"
        signals.append(s)
    if urlhaus_cnt >= 1:
        status = "active" if urlhaus_on else "non active"
        signals.append(f"URLhaus : {int(urlhaus_cnt)} URL malveillante(s) ({status})")
    if recent:
        signals.append("Domaine récemment créé (< 30 jours)")

    if vt_mal >= 5 or otx_sc >= 75 or mal_family or (urlhaus_cnt >= 1 and urlhaus_on):
        return ("CRITICAL", signals)
    if vt_mal >= 3 or otx_sc >= 50 or otx_pulses >= 3 or urlhaus_cnt >= 1:
        return ("HIGH", signals)
    if vt_mal >= 1 or otx_pulses >= 1 or recent:
        return ("MEDIUM", signals)
    return ("LOW", signals)


def compute_url_osint_level(osint_ctx: Dict[str, Any]) -> tuple:
    """
    Calcule le niveau de risque OSINT pour une URL.

    Sources utilisées — uniquement des indicateurs propres à l'URL exacte :
      - URLhaus     : urlhaus_url_count, urlhaus_online
        (interrogé sur l'URL complète dans run_scrapers → urlhaus.query(target_value))

    Sources délibérément exclues :
      - vt_malicious    : VT est interrogé sur le domaine extrait (process_domain),
                          pas sur l'URL complète. Signal hérité du domaine hébergeur.
      - otx_*           : OTX n'est pas appelé pour les URL dans run_scrapers().
      - abuse_score     : provient de l'IP sous-jacente, pas de l'URL.
      - recently_created: provient du domaine, pas de l'URL.
      - ThreatFox       : ThreatFoxScraper n'est PAS appelé au runtime en production.
                          Utilisé uniquement pour la construction du dataset d'entraînement.

    LIMITATION DOCUMENTÉE :
      Le niveau MEDIUM est structurellement inatteignable pour l'OSINT URL dans
      cette version. URLhaus est la seule source propre à l'URL, et elle est
      binaire : présente (HIGH ou CRITICAL) ou absente (LOW).
      Il n'existe pas de signal intermédiaire URL-natif dans les sources
      actuellement collectées en production.

    Seuils :
      CRITICAL : urlhaus_url_count >= 1 ET urlhaus_online == True
      HIGH     : urlhaus_url_count >= 1  (présent mais non actif en ligne)
      MEDIUM   : structurellement inatteignable (aucune source intermédiaire disponible)
      LOW      : défaut

    Retourne : (level: str, signals: List[str])
    """
    urlhaus_cnt = osint_ctx.get("urlhaus_url_count") or 0.0
    urlhaus_on  = osint_ctx.get("urlhaus_online")

    signals: List[str] = []
    if urlhaus_cnt >= 1:
        status = "active en ligne" if urlhaus_on else "non active"
        signals.append(f"URLhaus : {int(urlhaus_cnt)} URL malveillante(s) ({status})")

    if urlhaus_cnt >= 1 and urlhaus_on:
        return ("CRITICAL", signals)
    if urlhaus_cnt >= 1:
        return ("HIGH", signals)
    return ("LOW", signals)


def compute_ip_decision(
    ip_ml: Dict[str, Any],
    osint_ctx: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Post-processing : combine ML A0 + OSINT pour produire une décision finale.

    Les deux sources restent INDÉPENDANTES — ce bloc ne modifie pas le modèle.

    Matrice de décision (16 combinaisons, exhaustive) :
    ┌──────────────┬──────────────┬──────────────────────────────────────────────┐
    │ ML A0        │ OSINT        │ Décision finale                              │
    ├──────────────┼──────────────┼──────────────────────────────────────────────┤
    │ LOW          │ LOW          │ 🟢 LOW      / BÉNIN                          │
    │ LOW          │ MEDIUM       │ 🟠 MEDIUM   / À SURVEILLER                   │
    │ LOW          │ HIGH         │ 🔴 CRITICAL / MENACE DÉTECTÉE  (OSINT prime) │
    │ LOW          │ CRITICAL     │ 🔴 CRITICAL / MENACE DÉTECTÉE  (OSINT prime) │
    │ MEDIUM       │ LOW          │ 🟠 MEDIUM   / À SURVEILLER                   │
    │ MEDIUM       │ MEDIUM       │ 🟠 MEDIUM   / À SURVEILLER                   │
    │ MEDIUM       │ HIGH         │ 🔴 CRITICAL / MENACE DÉTECTÉE  (OSINT prime) │
    │ MEDIUM       │ CRITICAL     │ 🔴 CRITICAL / MENACE DÉTECTÉE  (OSINT prime) │
    │ HIGH         │ LOW          │ 🟠 MEDIUM   / À SURVEILLER  (faux+ possible) │
    │ HIGH         │ MEDIUM       │ 🔴 CRITICAL / MENACE DÉTECTÉE  (ML+OSINT)    │
    │ HIGH         │ HIGH         │ 🔴 CRITICAL / MENACE DÉTECTÉE                │
    │ HIGH         │ CRITICAL     │ 🔴 CRITICAL / MENACE DÉTECTÉE                │
    │ CRITICAL     │ LOW          │ 🟠 MEDIUM   / À SURVEILLER  (faux+ possible) │
    │ CRITICAL     │ MEDIUM       │ 🔴 CRITICAL / MENACE DÉTECTÉE  (ML+OSINT)    │
    │ CRITICAL     │ HIGH         │ 🔴 CRITICAL / MENACE DÉTECTÉE                │
    │ CRITICAL     │ CRITICAL     │ 🔴 CRITICAL / MENACE DÉTECTÉE                │
    └──────────────┴──────────────┴──────────────────────────────────────────────┘

    Règles d'implémentation (par ordre de priorité) :
      1. OSINT >= HIGH (rank >= 2)              → combined = 3  (CRITICAL)
      2. ML >= HIGH + OSINT >= MEDIUM (rank>=1) → combined = 3  (CRITICAL)
      3. ML >= HIGH + OSINT == LOW  (rank==0)   → combined = 1  (MEDIUM — faux positif probable)
      4. sinon                                  → combined = max(ml_rank, osint_rank)
         • LOW+LOW   → 0 → BÉNIN
         • LOW+MED / MED+LOW / MED+MED → 1 → À SURVEILLER

    Returns dict :
        final_level   : str  LOW | MEDIUM | CRITICAL
        final_label   : str  "BÉNIN" | "À SURVEILLER" | "MENACE DÉTECTÉE"
        final_icon    : str  🟢 | 🟠 | 🔴
        action        : str  texte de l'action recommandée
        divergence    : bool ML et OSINT divergent
        osint_level   : str  niveau OSINT calculé indépendamment
        ml_level      : str  niveau A0
        reason        : str  explication lisible de la décision
        signals       : list signaux OSINT détectés
    """
    ml_score   = ip_ml.get("ip_ml_score") or 0.0
    ml_level   = ip_ml.get("ip_ml_level") or "LOW"

    # ── Calcul osint_level ────────────────────────────────────────────────────
    vt_mal     = osint_ctx.get("vt_malicious") or 0.0
    abuse_sc   = osint_ctx.get("abuse_score") or 0.0
    otx_sc     = osint_ctx.get("otx_risk_score") or 0.0
    mal_family = osint_ctx.get("malware_family")
    otx_pulses = osint_ctx.get("otx_pulse_count") or 0.0
    abuse_rep  = osint_ctx.get("abuse_reports") or 0.0
    kev        = osint_ctx.get("has_known_exploited_vulnerability")
    is_tor     = osint_ctx.get("is_tor")

    if vt_mal >= 10 or otx_sc >= 75 or abuse_sc >= 75 or mal_family or kev:
        osint_level = "CRITICAL"
    elif vt_mal >= 5 or otx_sc >= 50 or abuse_sc >= 50 or otx_pulses >= 5:
        osint_level = "HIGH"
    elif vt_mal >= 1 or otx_sc >= 25 or abuse_sc >= 25 or otx_pulses >= 1:
        osint_level = "MEDIUM"
    else:
        osint_level = "LOW"

    # Signaux OSINT détectés (pour l'affichage)
    signals: List[str] = []
    if vt_mal >= 1:
        signals.append(f"VT : {int(vt_mal)} moteur(s) malveillant(s)")
    if abuse_sc >= 25:
        signals.append(f"AbuseIPDB : {abuse_sc}/100 ({int(abuse_rep)} signalements)")
    if otx_pulses >= 1:
        s = f"OTX : {int(otx_pulses)} pulse(s)"
        if mal_family:
            s += f" — {mal_family}"
        signals.append(s)
    if kev:
        signals.append("CISA KEV : vulnérabilité exploitée confirmée")
    if is_tor:
        signals.append("Nœud TOR détecté")

    # ── Matrice de décision ───────────────────────────────────────────────────
    final_level = compute_final_risk(ml_level, osint_level)

    _LABELS = {
        "CRITICAL": ("MENACE DÉTECTÉE", "🔴", "Bloquer immédiatement et escalader"),
        "HIGH":     ("MENACE PROBABLE", "🟠", "Investigation prioritaire sous 24h"),
        "MEDIUM":   ("À SURVEILLER",    "🟡", "Investigation et surveillance — sans blocage immédiat"),
        "LOW":      ("BÉNIN",           "🟢", "Surveillance standard"),
    }
    final_label, final_icon, action = _LABELS.get(final_level, _LABELS["MEDIUM"])

    divergence = (ml_level != osint_level)

    # ── Raison lisible ────────────────────────────────────────────────────────
    _RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
    ml_rank    = _RANK.get(ml_level, 0)
    osint_rank = _RANK.get(osint_level, 0)
    if divergence and osint_rank > ml_rank:
        reason = (
            f"Le modèle A0 prédit {ml_level} (score {ml_score:.4f}) basé sur "
            f"l'infrastructure réseau uniquement. "
            f"L'OSINT signale {osint_level} : {'; '.join(signals) if signals else 'signaux détectés'}. "
            f"La décision finale suit l'OSINT — les preuves de menace réelle prévalent sur le profil réseau."
        )
    elif divergence and ml_rank > osint_rank:
        reason = (
            f"Le modèle A0 prédit {ml_level} (score {ml_score:.4f}) sur la base "
            f"de l'empreinte réseau. L'OSINT ne confirme pas de menace active ({osint_level}). "
            f"Surveiller sans blocage immédiat."
        )
    elif final_level == "LOW":
        reason = (
            f"ML A0 : {ml_level} (score {ml_score:.4f}). "
            f"OSINT : aucun signal de menace détecté. Les deux sources concordent."
        )
    elif final_level == "CRITICAL":
        reason = (
            f"ML A0 : {ml_level}. OSINT : {osint_level}. "
            f"Signaux détectés : {'; '.join(signals) if signals else 'N/A'}."
        )
    else:
        reason = (
            f"ML A0 : {ml_level} (score {ml_score:.4f}). "
            f"OSINT : {osint_level}. "
            f"{'; '.join(signals) if signals else 'Signaux modérés détectés'}."
        )

    return {
        "final_level" : final_level,
        "final_label" : final_label,
        "final_icon"  : final_icon,
        "action"      : action,
        "divergence"  : divergence,
        "osint_level" : osint_level,
        "ml_level"    : ml_level,
        "ml_score"    : ml_score,
        "reason"      : reason,
        "signals"     : signals,
    }


def _run_ip_pipeline(
    target: str,
    scraper_results: List[Dict[str, Any]],
    llm_provider=None,
) -> Dict[str, Any]:
    """
    Pipeline pour target_type="ip" (intégration finale A0).

    Modèle actif  : ip_best_model_tuned.joblib (XGBoost A0, seuil=0.50)
    Features      : 5 features comportementales (ip_version, has_reverse_dns,
                    reverse_dns_pattern, asn_type, is_cloud_provider)
    Sources OSINT : retournées séparément dans "osint_sources" — ne rentrent
                    PAS comme features du modèle.

    ANCIEN pipeline XGBoost OSINT (6 features VT+AbuseIPDB) : DÉSACTIVÉ pour
    les IPs. Son code reste intact dans ml_pipeline.py comme backup.
    """
    from backend.ai.ip_model import predict_ip
    from backend.ai.llm_recommender import LLMRecommendationEngine, MockLLMProvider

    # 1. Score ML A0 — indépendant des sources OSINT
    try:
        ip_ml = predict_ip(target)
        logger.info(
            "[IP Model A0] target=%s  score=%.4f  level=%s",
            target,
            ip_ml.get("ip_ml_score"),
            ip_ml.get("ip_ml_level"),
        )
    except Exception as exc:
        logger.error("[IP Model A0] predict_ip(%s) : %s", target, exc)
        ip_ml = {
            "ip_ml_score"    : None,
            "ip_ml_label"    : None,
            "ip_ml_level"    : None,
            "ip_ml_threshold": 0.50,
            "features_used"  : {},
            "model_available": False,
            "error"          : True,
            "error_message"  : str(exc),
        }

    # 2. Résumé OSINT (VT, AbuseIPDB, Shodan, OTX) — indépendant du modèle
    osint_ctx = extract_osint_context(scraper_results)
    osint_sources = _summarize_ip_osint_sources(scraper_results)

    # 3. Fusion ML A0 + OSINT — calculée AVANT le LLM pour que final_level soit disponible
    ip_decision_pre = compute_ip_decision(ip_ml, osint_ctx)
    final_level_ip  = ip_decision_pre["final_level"]

    # 4. LLM contextualise OSINT + ML A0 ensemble (lecture seule)
    llm_result = None
    try:
        provider = llm_provider or MockLLMProvider()
        engine   = LLMRecommendationEngine(provider=provider)

        from backend.ai.ml_pipeline import build_threat_data

        # pseudo_prediction : expose le niveau FINAL fusionné au LLM
        # risk_level = final_level (fusion ML+OSINT), pas ml_level brut
        # risk_probability reste le score ML brut (informatif)
        pseudo_prediction = {
            "risk_probability"  : ip_ml.get("ip_ml_score") or 0.0,
            "risk_label"        : ip_ml.get("ip_ml_label") or 0,
            "risk_level"        : final_level_ip,           # ← niveau final fusionné
            "features_used"     : ip_ml.get("features_used", {}),
            "missing_features"  : [],
            "shap_contributions": [],
        }

        osint_for_llm = {**osint_ctx}

        # Calcul du risk_level OSINT pour le contexte de divergence
        vt_mal     = osint_ctx.get("vt_malicious") or 0.0
        abuse_sc   = osint_ctx.get("abuse_score") or 0.0
        otx_sc     = osint_ctx.get("otx_risk_score") or 0.0
        mal_family = osint_ctx.get("malware_family")

        if vt_mal >= 10 or otx_sc >= 75 or abuse_sc >= 75 or mal_family:
            osint_level = "CRITICAL"
        elif vt_mal >= 5 or otx_sc >= 50 or abuse_sc >= 50:
            osint_level = "HIGH"
        elif vt_mal >= 1 or otx_sc >= 25 or abuse_sc >= 25:
            osint_level = "MEDIUM"
        else:
            osint_level = "LOW"

        threat_data = build_threat_data(target, "ip", osint_for_llm, pseudo_prediction)

        # Enrichir le threat_data avec les données OSINT complètes et la divergence
        threat_data["indicators"].update({
            "vt_malicious"         : osint_ctx.get("vt_malicious"),
            "vt_suspicious"        : osint_ctx.get("vt_suspicious"),
            "abuse_score"          : osint_ctx.get("abuse_score"),
            "abuse_reports"        : osint_ctx.get("abuse_reports"),
            "ports_open_count"     : osint_ctx.get("ports_open_count"),
            "ports_open"           : osint_ctx.get("ports_open"),
            "otx_pulse_count"      : osint_ctx.get("otx_pulse_count"),
            "otx_risk_score"       : osint_ctx.get("otx_risk_score"),
            "malware_family"       : osint_ctx.get("malware_family"),
            "threat_type"          : osint_ctx.get("threat_type"),
            "is_tor"               : osint_ctx.get("is_tor"),
            "distinct_reporters"   : osint_ctx.get("distinct_reporters"),
        })

        # Contexte divergence ML A0 ↔ OSINT — transmis explicitement au LLM
        threat_data["ml_context"]["model"]             = "XGBoost A0 (ip_best_model_tuned)"
        threat_data["ml_context"]["ml_features_note"]  = (
            "Score ML A0 basé sur 5 features comportementales (ip_version, "
            "has_reverse_dns, reverse_dns_pattern, asn_type, is_cloud_provider). "
            "VT/AbuseIPDB/OTX ne sont PAS des features du modèle."
        )
        threat_data["ml_context"]["osint_level"]       = osint_level
        threat_data["ml_context"]["divergence"]        = (
            osint_level != (ip_ml.get("ip_ml_level") or "LOW")
        )
        threat_data["ml_context"]["divergence_note"]   = (
            f"DIVERGENCE ML↔OSINT : le modèle A0 prédit {ip_ml.get('ip_ml_level')} "
            f"(basé sur l'infrastructure), les sources OSINT indiquent {osint_level} "
            f"(VT={vt_mal} moteurs, OTX score={otx_sc}, AbuseIPDB={abuse_sc}/100, "
            f"malware={mal_family or 'N/A'}). "
            f"L'analyste doit s'appuyer sur les preuves OSINT pour confirmer la menace."
        ) if threat_data["ml_context"]["divergence"] else (
            f"ML A0 et OSINT concordent : niveau {osint_level}."
        )

        llm_result = engine.generate_recommendation(threat_data)

    except Exception as exc:
        logger.warning("[ML Bridge / IP] LLM failed : %s", exc)
        llm_result = {"error": True, "error_message": str(exc)}

    # 5. Assemblage ai_analysis — deux blocs clairement séparés
    ip_decision = ip_decision_pre  # calculé à l'étape 3, avant le LLM
    return {
        "error": ip_ml.get("error", False),
        # ── Bloc ML A0 (modèle final, features comportementales) ─────────────
        "ip_ml": ip_ml,
        # ── Bloc OSINT (sources indépendantes, ne servent pas de features ML) ─
        "osint_sources": osint_sources,
        # ── Contexte géographique / réseau enrichi ────────────────────────────
        "osint_context": osint_ctx,
        # ── Décision finale post-processing (ML A0 + OSINT) ─────────────────
        "ip_decision": ip_decision,
        # ── LLM contextualisation (lecture seule des deux blocs) ──────────────
        "llm_analysis": llm_result if llm_result and not llm_result.get("error") else None,
        "llm_error":    llm_result.get("error_message") if llm_result and llm_result.get("error") else None,
        # ── Marqueur de version du pipeline ───────────────────────────────────
        "pipeline_version": "ip_a0_v1",
        # ── Compatibilité : champs attendus par main.py (risk_score global) ───
        "risk_probability": ip_ml.get("ip_ml_score"),
        "risk_label":       ip_ml.get("ip_ml_label"),
        "risk_level":       ip_decision["final_level"],   # décision finale, pas juste A0
    }


def _summarize_ip_osint_sources(scraper_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Résume les scores des sources OSINT pour une IP.
    Ces valeurs sont affichées côte à côte avec le score ML A0 — elles ne
    servent jamais de features d'entrée au modèle.
    """
    summary: Dict[str, Any] = {
        "virustotal"  : None,
        "abuseipdb"   : None,
        "shodan"      : None,
        "alienvault_otx": None,
    }
    for item in scraper_results:
        source = item.get("source", "")
        result = item.get("result", {})
        if not isinstance(result, dict) or result.get("status") != "success":
            continue
        data = result.get("data", {})
        if not isinstance(data, dict):
            continue

        if source == "virustotal":
            summary["virustotal"] = {
                "malicious"  : data.get("malicious"),
                "suspicious" : data.get("suspicious"),
                "harmless"   : data.get("harmless"),
                "risk_score" : data.get("risk_score"),
            }
        elif source == "abuseipdb":
            summary["abuseipdb"] = {
                "abuse_confidence_score": data.get("abuse_confidence_score"),
                "total_reports"         : data.get("total_reports"),
                "distinct_reporters"    : data.get("distinct_reporters"),
                "is_tor"                : data.get("is_tor"),
                "risk_score"            : data.get("risk_score"),
            }
        elif source == "shodan":
            summary["shodan"] = {
                "ports"              : data.get("ports"),
                "ports_open_count"   : (
                    len(data["ports"]) if isinstance(data.get("ports"), list)
                    else data.get("ports_open_count")
                ),
                "vulnerability_count": data.get("vulnerability_count"),
                "max_cvss"           : data.get("max_cvss"),
                "kev_count"          : data.get("kev_count"),
                "risk_score"         : data.get("risk_score"),
            }
        elif source == "alienvault_otx":
            summary["alienvault_otx"] = {
                "otx_pulse_count": data.get("otx_pulse_count"),
                "otx_risk_score" : data.get("otx_risk_score"),
                "malware_family" : data.get("malware_family"),
                "threat_type"    : data.get("threat_type"),
            }
    return summary


def _run_domain_pipeline(
    target: str,
    scraper_results: List[Dict[str, Any]],
    llm_provider=None,
) -> Dict[str, Any]:
    """
    Pipeline pour target_type="domain".

    Modèle actif  : domain_model.joblib (ExtraTrees, seuil=0.45)
    Preprocessor  : domain_preprocessor.joblib (OneHotEncoder handle_unknown="ignore")
    Features      : 65 features lexicales (13 num + 52 TLD one-hot)
    Sources OSINT : retournées séparément dans "osint_sources" — ne rentrent
                    PAS comme features du modèle.
    """
    from backend.ai.domain_model import predict_domain
    from backend.ai.llm_recommender import LLMRecommendationEngine, MockLLMProvider

    # 1. Score ML Domain — indépendant des sources OSINT
    try:
        domain_ml = predict_domain(target)
        logger.info(
            "[Domain Model] target=%s  score=%.4f  level=%s",
            target,
            domain_ml.get("domain_ml_score"),
            domain_ml.get("domain_ml_level"),
        )
    except Exception as exc:
        logger.error("[Domain Model] predict_domain(%s) : %s", target, exc)
        domain_ml = {
            "domain_ml_score"    : None,
            "domain_ml_label"    : None,
            "domain_ml_level"    : None,
            "domain_ml_threshold": 0.45,
            "features_used"      : {},
            "model_available"    : False,
            "error"              : True,
            "error_message"      : str(exc),
        }

    # 2. Contexte OSINT (VT, Whois, AbuseIPDB, OTX, URLhaus) — indépendant du modèle
    osint_ctx     = extract_osint_context(scraper_results)
    osint_sources = _summarize_domain_osint_sources(scraper_results)

    # 3. Fusion ML + OSINT Domain — calculée AVANT le LLM
    domain_ml_level                        = domain_ml.get("domain_ml_level") or "LOW"
    osint_level_domain, osint_signals_domain = compute_domain_osint_level(osint_ctx)
    final_level_domain                     = compute_final_risk(domain_ml_level, osint_level_domain)

    _LABELS_D = {
        "CRITICAL": ("MENACE DÉTECTÉE", "🔴", "Bloquer l'accès et investiguer"),
        "HIGH":     ("MENACE PROBABLE",  "🟠", "Investigation prioritaire recommandée"),
        "MEDIUM":   ("À SURVEILLER",     "🟡", "Surveillance renforcée"),
        "LOW":      ("BÉNIN",            "🟢", "Surveillance standard"),
    }
    final_label_d, final_icon_d, action_d = _LABELS_D.get(
        final_level_domain, _LABELS_D["LOW"]
    )

    # 4. LLM contextualise OSINT + ML Domain avec le niveau final fusionné
    llm_result = None
    try:
        provider = llm_provider or MockLLMProvider()
        engine   = LLMRecommendationEngine(provider=provider)

        from backend.ai.ml_pipeline import build_threat_data

        # risk_level = niveau final fusionné — pas le niveau ML brut
        pseudo_prediction = {
            "risk_probability"  : domain_ml.get("domain_ml_score") or 0.0,
            "risk_label"        : domain_ml.get("domain_ml_label") or 0,
            "risk_level"        : final_level_domain,       # ← niveau final fusionné
            "features_used"     : domain_ml.get("features_used", {}),
            "missing_features"  : [],
            "shap_contributions": [],
        }

        threat_data = build_threat_data(target, "domain", osint_ctx, pseudo_prediction)
        threat_data["ml_context"]["model"] = "ExtraTrees Domain (domain_model)"
        threat_data["ml_context"]["ml_features_note"] = (
            "Score ML Domain basé sur 65 features lexicales "
            "(longueurs, entropie, chiffres, sous-domaines, TLD). "
            "VT/AbuseIPDB/OTX/Whois ne sont PAS des features du modèle."
        )
        threat_data["ml_context"]["osint_level"]   = osint_level_domain
        threat_data["ml_context"]["ml_level"]      = domain_ml_level
        threat_data["ml_context"]["divergence"]    = (domain_ml_level != osint_level_domain)
        if domain_ml_level != osint_level_domain:
            threat_data["ml_context"]["divergence_note"] = (
                f"DIVERGENCE ML↔OSINT : le modèle Domain prédit {domain_ml_level} "
                f"(score lexical {domain_ml.get('domain_ml_score', 0):.4f}), "
                f"les sources OSINT indiquent {osint_level_domain}. "
                f"Signaux OSINT : {'; '.join(osint_signals_domain) if osint_signals_domain else 'N/A'}."
            )

        llm_result = engine.generate_recommendation(threat_data)

    except Exception as exc:
        logger.warning("[ML Bridge / Domain] LLM failed : %s", exc)
        llm_result = {"error": True, "error_message": str(exc)}

    # 5. Assemblage ai_analysis
    return {
        "error": domain_ml.get("error", False),
        # ── Bloc ML Domain (features lexicales uniquement) ────────────────────
        "domain_ml": domain_ml,
        # ── Bloc OSINT (sources indépendantes) ───────────────────────────────
        "osint_sources":  osint_sources,
        "osint_context":  osint_ctx,
        # ── Décision finale fusionnée ML + OSINT ─────────────────────────────
        "domain_decision": {
            "ml_level":    domain_ml_level,
            "osint_level": osint_level_domain,
            "final_level": final_level_domain,
            "final_label": final_label_d,
            "final_icon":  final_icon_d,
            "action":      action_d,
            "divergence":  domain_ml_level != osint_level_domain,
            "signals":     osint_signals_domain,
        },
        # ── LLM contextualisation (lecture seule) ─────────────────────────────
        "llm_analysis": llm_result if llm_result and not llm_result.get("error") else None,
        "llm_error":    llm_result.get("error_message") if llm_result and llm_result.get("error") else None,
        # ── Marqueur de version ────────────────────────────────────────────────
        "pipeline_version": "domain_extratrees_v1",
        # ── Compatibilité : champs attendus par main.py ───────────────────────
        "risk_probability": domain_ml.get("domain_ml_score"),
        "risk_label":       domain_ml.get("domain_ml_label"),
        "risk_level":       final_level_domain,   # décision finale, pas juste ML
    }


def _summarize_domain_osint_sources(scraper_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Résume les scores des sources OSINT pour un domaine."""
    summary: Dict[str, Any] = {
        "virustotal"     : None,
        "whois"          : None,
        "abuseipdb"      : None,
        "alienvault_otx" : None,
        "urlhaus"        : None,
    }
    for item in scraper_results:
        source = item.get("source", "")
        result = item.get("result", {})
        if not isinstance(result, dict) or result.get("status") != "success":
            continue
        data = result.get("data", {})
        if not isinstance(data, dict):
            continue

        if source == "virustotal":
            summary["virustotal"] = {
                "malicious"  : data.get("malicious"),
                "suspicious" : data.get("suspicious"),
                "harmless"   : data.get("harmless"),
                "risk_score" : data.get("risk_score"),
            }
        elif source == "whois":
            summary["whois"] = {
                "registrar"       : data.get("registrar"),
                "domain_age_days" : data.get("domain_age_days"),
                "recently_created": data.get("recently_created"),
                "creation_date"   : data.get("creation_date"),
                "expiration_date" : data.get("expiration_date"),
            }
        elif source == "abuseipdb":
            summary["abuseipdb"] = {
                "abuse_confidence_score": data.get("abuse_confidence_score"),
                "total_reports"         : data.get("total_reports"),
                "resolved_from"         : data.get("resolved_from"),
            }
        elif source == "alienvault_otx":
            summary["alienvault_otx"] = {
                "otx_pulse_count": data.get("otx_pulse_count"),
                "otx_risk_score" : data.get("otx_risk_score"),
                "malware_family" : data.get("malware_family"),
                "threat_type"    : data.get("threat_type"),
            }
        elif source == "urlhaus":
            summary["urlhaus"] = {
                "urlhaus_url_count": data.get("urlhaus_url_count"),
                "urlhaus_online"   : data.get("urlhaus_online"),
                "malware_family"   : data.get("malware_family"),
            }
    return summary


def _run_url_pipeline(
    target: str,
    scraper_results: List[Dict[str, Any]],
    llm_provider=None,
) -> Dict[str, Any]:
    """
    Pipeline pour target_type="url".

    Modèle actif  : url_xgboost_final.joblib (XGBoost, seuil=0.525)
    Preprocessor  : url_ohe_final.joblib (OneHotEncoder handle_unknown="ignore")
    Features      : 834 total = 19 features lexicales + 815 TLD one-hot
    Sources OSINT : retournées séparément dans "osint_sources" — ne rentrent
                    PAS comme features du modèle.
    """
    from backend.ai.url_model import predict_url
    from backend.ai.llm_recommender import LLMRecommendationEngine, MockLLMProvider

    # 1. Score ML URL — indépendant des sources OSINT
    try:
        url_ml = predict_url(target)
        logger.info(
            "[URL Model] target=%s  score=%.4f  level=%s",
            target,
            url_ml.get("url_ml_score"),
            url_ml.get("url_ml_level"),
        )
    except Exception as exc:
        logger.error("[URL Model] predict_url(%s) : %s", target, exc)
        url_ml = {
            "url_ml_score"    : None,
            "url_ml_label"    : None,
            "url_ml_level"    : None,
            "url_ml_threshold": 0.525,
            "features_used"   : {},
            "model_available" : False,
            "error"           : True,
            "error_message"   : str(exc),
        }

    # 2. Contexte OSINT (VT, URLhaus, AbuseIPDB, OTX) — indépendant du modèle
    osint_ctx     = extract_osint_context(scraper_results)
    osint_sources = _summarize_domain_osint_sources(scraper_results)

    # 3. Fusion ML + OSINT URL — calculée AVANT le LLM
    url_ml_level                           = url_ml.get("url_ml_level") or "LOW"
    osint_level_url, osint_signals_url     = compute_url_osint_level(osint_ctx)
    final_level_url                        = compute_final_risk(url_ml_level, osint_level_url)

    _LABELS_U = {
        "CRITICAL": ("PHISHING CONFIRMÉ",   "🔴", "Bloquer immédiatement"),
        "HIGH":     ("URL SUSPECTE",         "🟠", "Investigation prioritaire"),
        "MEDIUM":   ("À SURVEILLER",         "🟡", "Surveillance renforcée"),
        "LOW":      ("LÉGITIME",             "🟢", "Surveillance standard"),
    }
    final_label_u, final_icon_u, action_u = _LABELS_U.get(
        final_level_url, _LABELS_U["LOW"]
    )

    # 4. LLM contextualise OSINT + ML URL avec le niveau final fusionné
    llm_result = None
    try:
        provider = llm_provider or MockLLMProvider()
        engine   = LLMRecommendationEngine(provider=provider)

        from backend.ai.ml_pipeline import build_threat_data

        # risk_level = niveau final fusionné — pas le niveau ML brut
        pseudo_prediction = {
            "risk_probability"  : url_ml.get("url_ml_score") or 0.0,
            "risk_label"        : url_ml.get("url_ml_label") or 0,
            "risk_level"        : final_level_url,          # ← niveau final fusionné
            "features_used"     : url_ml.get("features_used", {}),
            "missing_features"  : [],
            "shap_contributions": [],
        }

        threat_data = build_threat_data(target, "url", osint_ctx, pseudo_prediction)
        threat_data["ml_context"]["model"] = "XGBoost URL (url_xgboost_final)"
        threat_data["ml_context"]["ml_features_note"] = (
            "Score ML URL basé sur 19 features lexicales "
            "(longueurs, entropie, chiffres, sous-domaines, mots-clés, HTTPS, TLD). "
            "VT/AbuseIPDB/OTX/URLhaus ne sont PAS des features du modèle."
        )
        threat_data["ml_context"]["osint_level"]   = osint_level_url
        threat_data["ml_context"]["ml_level"]      = url_ml_level
        threat_data["ml_context"]["divergence"]    = (url_ml_level != osint_level_url)
        if url_ml_level != osint_level_url:
            threat_data["ml_context"]["divergence_note"] = (
                f"DIVERGENCE ML↔OSINT : le modèle URL prédit {url_ml_level} "
                f"(score lexical {url_ml.get('url_ml_score', 0):.4f}), "
                f"les sources OSINT indiquent {osint_level_url}. "
                f"Signaux OSINT : {'; '.join(osint_signals_url) if osint_signals_url else 'N/A'}."
            )

        llm_result = engine.generate_recommendation(threat_data)

    except Exception as exc:
        logger.warning("[ML Bridge / URL] LLM failed : %s", exc)
        llm_result = {"error": True, "error_message": str(exc)}

    # 5. Assemblage ai_analysis
    return {
        "error"           : url_ml.get("error", False),
        # ── Bloc ML URL (features lexicales uniquement) ─────────────────────
        "url_ml"          : url_ml,
        # ── Bloc OSINT (sources indépendantes) ──────────────────────────────
        "osint_sources"   : osint_sources,
        "osint_context"   : osint_ctx,
        # ── Décision finale fusionnée ML + OSINT ─────────────────────────────
        "url_decision": {
            "ml_level":    url_ml_level,
            "osint_level": osint_level_url,
            "final_level": final_level_url,
            "final_label": final_label_u,
            "final_icon":  final_icon_u,
            "action":      action_u,
            "divergence":  url_ml_level != osint_level_url,
            "signals":     osint_signals_url,
        },
        # ── LLM contextualisation (lecture seule) ────────────────────────────
        "llm_analysis"    : llm_result if llm_result and not llm_result.get("error") else None,
        "llm_error"       : llm_result.get("error_message") if llm_result and llm_result.get("error") else None,
        # ── Marqueur de version ──────────────────────────────────────────────
        "pipeline_version": "url_xgboost_v1",
        # ── Compatibilité : champs attendus par main.py ──────────────────────
        "risk_probability": url_ml.get("url_ml_score"),
        "risk_label"      : url_ml.get("url_ml_label"),
        "risk_level"      : final_level_url,    # décision finale, pas juste ML
    }


def _run_osint_only_pipeline(
    target: str,
    target_type: str,
    scraper_results: List[Dict[str, Any]],
    llm_provider=None,
) -> Dict[str, Any]:
    """
    Pipeline OSINT uniquement — pour hash, email, username, phone.
    Aucun modèle ML n'est appelé. Le score provient exclusivement des scrapers OSINT.
    Le LLM explique les résultats disponibles sans inventer de données.

    Règles :
      - risk_probability = None  (pas de modèle ML)
      - risk_label       = None  (pas de classification ML)
      - risk_level       = dérivé des signaux OSINT disponibles, ou "UNKNOWN" si aucun
      - hash inconnu VT  ≠ bénin → hash_status = "unknown", pas LOW
      - None             ≠ bénin
    """
    from backend.ai.llm_recommender import LLMRecommendationEngine, MockLLMProvider

    osint_ctx = extract_osint_context(scraper_results)

    # ── Calcul du risk_level depuis OSINT (sans ML) ───────────────────────────
    # Pour les hashes : on se base sur vt_malicious et hash_status
    # Pour email/username : on se base sur le risk_score calculé par le scraper
    osint_risk_level, osint_risk_score, osint_notes = _compute_osint_risk(
        target_type, scraper_results, osint_ctx
    )

    logger.info(
        "[OSINT-Only] target=%s type=%s osint_level=%s osint_score=%s",
        target, target_type, osint_risk_level, osint_risk_score,
    )

    # ── LLM : explication des résultats OSINT ────────────────────────────────
    llm_result = None
    try:
        provider = llm_provider or MockLLMProvider()
        engine   = LLMRecommendationEngine(provider=provider)

        # threat_data compatible avec le schéma LLM existant
        # risk_score = score OSINT normalisé (0-1) si disponible, sinon 0
        normalized_score = (osint_risk_score / 100.0) if osint_risk_score is not None else 0.0

        threat_data = {
            "target":      target,
            "target_type": target_type,
            "risk_score":  normalized_score,
            "risk_level":  osint_risk_level,
            "risk_label":  1 if osint_risk_level in ("HIGH", "CRITICAL") else 0,
            "indicators":  _build_osint_only_indicators(target_type, scraper_results, osint_ctx),
            "ml_context": {
                "model":               f"N/A — aucun modèle ML pour le type '{target_type}'",
                "risk_probability":    None,
                "risk_label":          None,
                "feature_names":       [],
                "missing_features":    [],
                "top_shap_contributions": [],
                "ml_note":             osint_notes,
            },
        }

        llm_result = engine.generate_recommendation(threat_data)

    except Exception as exc:
        logger.warning("[OSINT-Only] LLM failed : %s", exc)
        llm_result = {"error": True, "error_message": str(exc)}

    return {
        "error":            False,
        # Pas de score ML — explicitement None pour éviter toute confusion
        "risk_probability": None,
        "risk_label":       None,
        "risk_level":       osint_risk_level,
        # Champs ML absents — None, pas 0
        "features_used":    None,
        "missing_features": None,
        "shap_contributions": [],
        # Contexte OSINT
        "osint_context":    osint_ctx,
        "osint_score":      osint_risk_score,
        "osint_notes":      osint_notes,
        # LLM
        "llm_analysis":     llm_result if llm_result and not llm_result.get("error") else None,
        "llm_error":        llm_result.get("error_message") if llm_result and llm_result.get("error") else None,
        "pipeline_version": f"osint_only_{target_type}_v1",
    }


def _compute_osint_risk(
    target_type: str,
    scraper_results: List[Dict[str, Any]],
    osint_ctx: Dict[str, Any],
) -> tuple:
    """
    Calcule (risk_level, risk_score_0_100, notes) depuis les signaux OSINT.
    Jamais bénin par défaut. UNKNOWN si aucune donnée.

    Returns: (level: str, score: int|None, notes: str)
    """
    if target_type == "hash":
        # Hash : basé exclusivement sur VT
        for item in scraper_results:
            result = item.get("result") or {}
            if result.get("status") != "success":
                continue
            data = result.get("data", {})
            hash_status = data.get("hash_status")
            vt_mal      = data.get("vt_malicious")
            risk_score  = data.get("risk_score")

            if hash_status == "unavailable":
                return ("UNKNOWN", None,
                    "VirusTotal indisponible lors de l'analyse — hash non évalué.")
            if hash_status == "unknown":
                return ("UNKNOWN", None,
                    "Hash non référencé dans VirusTotal. "
                    "Absence de détection ≠ fichier sûr.")
            if vt_mal is not None and vt_mal >= 1:
                risk_score = risk_score or 0
                level = ("CRITICAL" if risk_score >= 75 else
                         "HIGH"     if risk_score >= 50 else
                         "MEDIUM"   if risk_score >= 25 else "LOW")
                return (level, risk_score,
                    f"VT : {int(vt_mal)} moteur(s) malveillant(s) détectés.")
            # hash_status == "known" mais 0 détection — hash_found=True, vt_malicious=0
            # Ne jamais conclure à "sûr" — les bases antivirus ne sont pas exhaustives
            if hash_status == "known":
                return ("LOW", 0,
                    "Hash connu de VirusTotal, aucun moteur malveillant détecté. "
                    "Restez vigilant — les bases ne sont pas exhaustives.")
            # hash_status non reconnu — traiter comme UNKNOWN par sécurité
            return ("UNKNOWN", None,
                "Statut hash non reconnu — données insuffisantes pour conclure.")

        return ("UNKNOWN", None, "Aucune donnée VT disponible pour ce hash.")

    # Email / Username / Phone / autres → score du scraper dédié
    for item in scraper_results:
        result = item.get("result") or {}
        if result.get("status") != "success":
            continue
        data = result.get("data", {})

        # Username : distinguer scan échoué (risk_score=None) de scan réussi (risk_score=int)
        if target_type == "username":
            scan_status = data.get("scan_status")
            if scan_status in ("invalid_input", "unavailable"):
                return ("UNKNOWN", None,
                    f"Scan Sherlock indisponible ({data.get('sherlock_reason', scan_status)}) "
                    "— résultat non fiable. Source indisponible ≠ absence de menace.")
            if scan_status == "completed":
                accounts = data.get("accounts_found")
                score = data.get("risk_score")
                if accounts is None or score is None:
                    return ("UNKNOWN", None,
                        "Scan complété mais données insuffisantes.")
                # Scan réussi, même 0 compte → LOW est valide (scan effectif)
                level = (data.get("risk_level") or "low").upper()
                if level not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
                    level = "LOW"
                return (level, float(score),
                    f"{accounts} compte(s) confirmé(s) par Sherlock.")
            # scan_status inconnu → UNKNOWN par sécurité
            return ("UNKNOWN", None,
                "Statut du scan Sherlock non reconnu — données non fiables.")

        score = data.get("risk_score")
        level = (data.get("risk_level") or "").upper()
        if score is not None:
            if level not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
                level = ("CRITICAL" if score >= 75 else "HIGH" if score >= 50
                         else "MEDIUM" if score >= 25 else "LOW")
            return (level, score,
                f"Score calculé par le scraper dédié ({target_type}). "
                "Aucun modèle ML disponible pour ce type de cible.")

    return ("UNKNOWN", None,
        f"Aucune donnée OSINT disponible pour le type '{target_type}'.")


def _build_osint_only_indicators(
    target_type: str,
    scraper_results: List[Dict[str, Any]],
    osint_ctx: Dict[str, Any],
) -> Dict[str, Any]:
    """Construit les indicateurs pour le LLM depuis les scrapers OSINT-only."""
    indicators: Dict[str, Any] = {}

    for item in scraper_results:
        result = item.get("result") or {}
        if result.get("status") != "success":
            continue
        data = result.get("data", {})

        if target_type == "hash":
            indicators.update({
                "vt_malicious":   data.get("vt_malicious"),
                "vt_suspicious":  data.get("vt_suspicious"),
                "total_engines":  data.get("total_engines"),
                "hash_found":     data.get("hash_found"),
                "hash_status":    data.get("hash_status"),
                "file_name":      data.get("file_name"),
                "file_type":      data.get("file_type"),
                "file_size":      data.get("file_size"),
            })
        elif target_type == "email":
            indicators.update({
                "disposable":        data.get("validation", {}).get("disposable"),
                "suspicious":        data.get("reputation", {}).get("suspicious"),
                "blacklisted":       data.get("reputation", {}).get("blacklisted"),
                "breach_count":      data.get("data_breaches", {}).get("count"),
                "social_accounts":   data.get("social_accounts", {}).get("count"),
            })
        elif target_type == "username":
            indicators.update({
                # scan_status distingue completed / unavailable / invalid_input
                "scan_status":       data.get("scan_status"),
                "sherlock_success":  data.get("sherlock_success"),
                "sherlock_error":    data.get("sherlock_error"),
                "sherlock_reason":   data.get("sherlock_reason"),
                # accounts_found = None si scan échoué, int si scan réussi
                "accounts_found":    data.get("accounts_found"),
                "input_valid":       data.get("input_valid", True),
                "input_error":       data.get("input_error"),
            })
        else:
            # phone, autres
            indicators.update({k: v for k, v in data.items()
                               if k not in ("raw", "reports") and not isinstance(v, list)})

    # Complète avec osint_ctx si disponible
    for key in ("vt_malicious", "vt_suspicious", "abuse_score", "malware_family"):
        if key not in indicators and osint_ctx.get(key) is not None:
            indicators[key] = osint_ctx[key]

    return indicators


def run_ml_llm_pipeline(
    target: str,
    target_type: str,
    scraper_results: List[Dict[str, Any]],
    llm_provider=None,
) -> Dict[str, Any]:
    """
    Dispatcher principal : route vers le bon pipeline selon le type de cible.

    ─ target_type == "ip"     : Pipeline A0 — ip_best_model_tuned.joblib
    ─ target_type == "domain" : Pipeline Domain — domain_model.joblib (ExtraTrees, seuil=0.45)
    ─ target_type == "url"    : Pipeline URL — url_xgboost_final.joblib (XGBoost, seuil=0.525)
    ─ target_type in OSINT_ONLY_TYPES : OSINT + LLM uniquement — aucun modèle ML
    ─ Autres types non reconnus : OSINT only (fallback sûr)

    Types OSINT-only : hash, email, username, phone.
    Ces types n'ont PAS de modèle ML dédié. On ne les envoie JAMAIS vers
    XGBoost — cela produirait des scores artificiels sans sens.

    Le provider LLM est résolu une seule fois ici via create_llm_provider()
    si aucun provider explicite n'est passé, en lisant LLM_PROVIDER dans .env.
    """
    from backend.ai.llm_recommender import create_llm_provider

    # Résolution du provider une seule fois pour tous les sous-pipelines
    resolved_provider = llm_provider if llm_provider is not None else create_llm_provider()

    if target_type == "ip":
        return _run_ip_pipeline(target, scraper_results, resolved_provider)

    if target_type == "domain":
        return _run_domain_pipeline(target, scraper_results, resolved_provider)

    if target_type == "url":
        return _run_url_pipeline(target, scraper_results, resolved_provider)

    # Types sans modèle ML dédié → OSINT + LLM uniquement
    # Ne jamais envoyer vers XGBoost : les features seraient toutes None
    # et le modèle produirait un score sans aucune valeur prédictive.
    return _run_osint_only_pipeline(target, target_type, scraper_results, resolved_provider)
