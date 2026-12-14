"""
generate_dataset.py — Génération automatique du dataset OSINT pour le modèle ML

PRINCIPE :
  IOC réels (sources TI publiques)
    ↓  enrichissement via APIs (Shodan, VirusTotal, AbuseIPDB, WHOIS, OTX, URLhaus)
    ↓  mapping strict sur les 20 colonnes du schéma
    ↓  labellisation documentée
    ↓  export data/datasets/dataset_osint.csv

SOURCES MALVEILLANTES (label=1) :
  - ThreatFox (abuse.ch) : IPs et domaines connus malveillants
  - URLhaus (abuse.ch)   : URLs malveillantes réelles

SOURCES BÉNIGNES (label=0) :
  - Tranco              : top domaines légitimes (tranco-list.eu)
  - Safe list           : IPs et domaines de référence (8.8.8.8, google.com…)

SCHÉMA (20 colonnes, inchangeable) :
  target_type, target, ports_open, vulnerabilities, vt_malicious, vt_suspicious,
  abuse_score, abuse_reports, country, isp, domain_age_days, recently_created,
  registrar, malware_family, threat_type, confidence_level, tags, first_seen,
  label, source, collected_at

RÈGLES DE LABELLISATION :
  - ThreatFox IOC confirmé        → label = 1  (source = "threatfox")
  - URLhaus URL confirmée         → label = 1  (source = "urlhaus")
  - Tranco top domaine            → label = 0  (source = "tranco")
  - Safe list (IP/domaine connu)  → label = 0  (source = "safe_list")
  NOTE : OTX enrichit les features mais ne détermine pas seul le label.

GESTION DES VALEURS MANQUANTES :
  - "" (chaîne vide)  : champ non applicable pour ce type de cible
  - None / NULL       : API appelée mais n'a pas retourné l'information
  On ne met jamais 0 si l'API n'a pas répondu.

Usage :
  python generate_dataset.py
  python generate_dataset.py --max-ips 50 --max-domains 50 --max-urls 50 --tranco 100
  python generate_dataset.py --no-safe --no-tranco --no-urlhaus
"""

import asyncio
import csv
import os
import re
import socket
import argparse
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

OUTPUT_DIR     = "data/datasets"
DEFAULT_OUTPUT = os.path.join(OUTPUT_DIR, "dataset_osint.csv")
BLOCKED_FILE   = os.path.join(OUTPUT_DIR, "blocked_targets.csv")


def _load_blocked_targets() -> set:
    """
    Charge les cibles bloquées récemment (< 24h).
    Les cibles bloquées il y a plus de 24h sont retentées automatiquement.
    Retourne un set de tuples (target_type, target) à ignorer pour ce run.
    """
    if not os.path.exists(BLOCKED_FILE):
        return set()
    try:
        df_b = pd.read_csv(BLOCKED_FILE, dtype=str)
        if "blocked_at" not in df_b.columns:
            # Ancien format sans date → on considère tout comme récent (skip)
            blocked = set(zip(df_b["target_type"].str.strip(), df_b["target"].str.strip()))
            logger.info(f"Skip auto : {len(blocked)} cibles bloquées (date inconnue)")
            return blocked

        from datetime import timezone
        now = datetime.now(timezone.utc)
        df_b["blocked_at"] = pd.to_datetime(df_b["blocked_at"], errors="coerce", utc=True)

        recent  = df_b[df_b["blocked_at"] >= now - pd.Timedelta(hours=24)]
        expired = df_b[df_b["blocked_at"] <  now - pd.Timedelta(hours=24)]

        if not expired.empty:
            logger.info(f"Retry auto : {len(expired)} cibles bloquées depuis > 24h → retentées")
        if not recent.empty:
            logger.info(f"Skip auto  : {len(recent)} cibles bloquées < 24h → ignorées")

        blocked = set(zip(recent["target_type"].str.strip(), recent["target"].str.strip()))
        return blocked
    except Exception as e:
        logger.warning(f"Impossible de lire {BLOCKED_FILE} : {e}")
        return set()


def _mark_blocked(target_type: str, target: str, source: str = "timeout") -> None:
    """
    Ajoute ou met à jour une cible dans la liste des bloquées.
    Enregistre la date du blocage pour permettre le retry automatique après 24h.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Lire l'existant pour éviter les doublons
    rows_existing = []
    fieldnames = ["target_type", "target", "source", "label", "blocked_at"]
    if os.path.exists(BLOCKED_FILE):
        try:
            with open(BLOCKED_FILE, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Garder toutes sauf la cible actuelle (on va la réécrire avec la date à jour)
                    if not (row["target_type"] == target_type and row["target"] == target):
                        rows_existing.append(row)
        except Exception:
            pass

    from datetime import timezone
    rows_existing.append({
        "target_type": target_type,
        "target":      target,
        "source":      source,
        "label":       "?",
        "blocked_at":  datetime.now(timezone.utc).isoformat(),
    })

    with open(BLOCKED_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_existing)


# Chargé une fois au démarrage, partagé par toutes les fonctions
_BLOCKED: set = set()

# ---------------------------------------------------------------------------
# Compteur temps réel — mis à jour pendant la collecte
# ---------------------------------------------------------------------------

class _LiveCounter:
    """
    Compteur global mis à jour après chaque cible collectée.
    Permet de savoir combien de cibles ont été ajoutées sans attendre
    la fin du run, même si le pipeline est interrompu.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self._counts: Dict[str, int] = {}   # source -> count
        self._total: int = 0
        self._rejected: int = 0
        self._log_every: int = 10

    def add(self, source: str) -> None:
        self._counts[source] = self._counts.get(source, 0) + 1
        self._total += 1
        if self._total % self._log_every == 0:
            self._log()

    def reject(self) -> None:
        self._rejected += 1

    def _log(self) -> None:
        parts = "  ".join(f"{src}={n}" for src, n in sorted(self._counts.items()))
        logger.info(
            f"[Collecte en cours] {self._total} cibles collectées  |  {parts}"
            + (f"  |  rejetées={self._rejected}" if self._rejected else "")
        )

    def summary(self) -> str:
        parts = "  ".join(f"{src}={n}" for src, n in sorted(self._counts.items()))
        return (
            f"Total collecté : {self._total}  |  {parts}"
            + (f"  |  rejetées (validation)={self._rejected}" if self._rejected else "")
        )


_counter = _LiveCounter()

# Schéma strict — NE PAS MODIFIER sans accord
COLUMNS = [
    "target_type", "target", "ports_open", "vulnerabilities",
    "vt_malicious", "vt_suspicious", "abuse_score", "abuse_reports",
    "country", "isp", "domain_age_days", "recently_created", "registrar",
    "malware_family", "threat_type", "confidence_level", "tags",
    "first_seen", "label", "source", "collected_at",
    # --- Nouvelles colonnes NVD/CISA KEV ---
    "vulnerability_count", "critical_vulnerability_count",
    "high_vulnerability_count", "max_cvss", "average_cvss",
    "kev_count", "has_known_exploited_vulnerability",
]

_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

# Singleton CISA KEV — chargé une seule fois pour tout le pipeline
_kev_scraper = None

async def _get_kev_scraper():
    """Retourne le singleton CISA KEV, chargé une seule fois."""
    global _kev_scraper
    if _kev_scraper is None:
        from backend.scrapers.cisa_kev_scraper import CisaKevScraper
        _kev_scraper = CisaKevScraper()
        await _kev_scraper._load()
    return _kev_scraper


# =============================================================================
# Helpers
# =============================================================================

def _is_ip(value: str) -> bool:
    return bool(_IP_RE.match(value.strip()))


def _tags_to_str(tags: Any) -> str:
    """Convertit une liste de tags en chaîne pipe-separated."""
    if not tags:
        return ""
    if isinstance(tags, str):
        return tags
    return "|".join(str(t) for t in tags if t)


def _resolve_ip(domain: str) -> Optional[str]:
    """Résout l'IP d'un domaine (best-effort, synchrone)."""
    try:
        return socket.gethostbyname(domain)
    except Exception:
        return None


def _empty_row(target_type: str, target: str, label: int, source: str) -> Dict[str, Any]:
    """
    Crée une ligne avec toutes les features à None (information indisponible).
    Distingue clairement : '' = non applicable, None = pas de données.
    """
    # Champs non applicables selon le type de cible
    not_applicable_for_url    = {"ports_open", "vulnerabilities", "abuse_score",
                                  "abuse_reports", "domain_age_days", "recently_created", "registrar"}
    not_applicable_for_ip     = {"domain_age_days", "recently_created", "registrar"}
    not_applicable_for_domain = set()  # tout est potentiellement applicable

    if target_type == "url":
        na = not_applicable_for_url
    elif target_type == "ip":
        na = not_applicable_for_ip
    else:
        na = not_applicable_for_domain

    row: Dict[str, Any] = {"target_type": target_type, "target": target}
    for col in COLUMNS:
        if col in ("target_type", "target", "label", "source", "collected_at"):
            continue
        row[col] = "" if col in na else None  # None = données non disponibles

    row["label"]        = label
    row["source"]       = source
    row["collected_at"] = datetime.utcnow().isoformat()
    return row


def _apply_meta(row: Dict, meta: Dict, allow_ti_enrichment: bool = True) -> Dict:
    """
    Applique les champs de métadonnées TI (malware_family, threat_type, etc.)
    sur une ligne.
    - allow_ti_enrichment=True  : lignes malveillantes (label=1) → on enrichit
    - allow_ti_enrichment=False : lignes bénignes (label=0) → on n'écrit PAS les
      champs TI provenant de l'enrichissement (OTX, URLhaus). Le label ne change
      jamais.
    """
    if not allow_ti_enrichment:
        # Pour les lignes bénignes, on n'applique aucun champ TI
        return row

    for key in ("malware_family", "threat_type", "confidence_level", "first_seen"):
        if row.get(key) is None and meta.get(key):
            row[key] = meta[key]

    # tags : fusion uniquement si enrichissement TI autorisé
    base_tags_str = row.get("tags") or ""
    base_tags = [t for t in base_tags_str.split("|") if t] if isinstance(base_tags_str, str) else []
    meta_tags  = [t for t in (meta.get("tags") or []) if t and isinstance(t, str)]
    merged_tags = list(set(base_tags) | set(meta_tags))[:15]
    row["tags"] = _tags_to_str(merged_tags) if merged_tags else (None if row.get("tags") is None else "")

    return row


# =============================================================================
# Enrichisseurs par type de cible
# =============================================================================

async def enrich_ip(ip: str, meta: Dict, skip_vt: bool = False) -> Dict[str, Any]:
    """
    Enrichit une IP avec : Shodan -> VirusTotal -> AbuseIPDB -> OTX.
    OTX n'est appele que pour les cibles malveillantes (label=1).
    skip_vt=True : desactive VirusTotal (quota epuise).
    """
    label = meta.get("label", 1)
    is_malicious = (label == 1)

    row = _empty_row("ip", ip, label, meta.get("source", "unknown"))
    row = _apply_meta(row, meta, allow_ti_enrichment=is_malicious)

    # --- Shodan : ports_open, vulnerabilities, country, isp ---
    try:
        from backend.scrapers.shodan_scraper import ShodanScraper
        r = await ShodanScraper().process(ip)
        if r["status"] == "success":
            d = r["data"]
            row["ports_open"]      = "|".join(str(p) for p in d.get("ports_open") or []) or None
            row["vulnerabilities"] = "|".join(d.get("vulnerabilities") or []) or None
            row["country"]         = d.get("country") or None
            row["isp"]             = d.get("isp") or d.get("organization") or None
    except Exception as e:
        logger.warning(f"[Erreur API] Shodan [{ip}]: {type(e).__name__}: {e}")

    # --- VirusTotal : vt_malicious, vt_suspicious ---
    if not skip_vt:
        try:
            from backend.scrapers.virustotal_scraper import VirusTotalScraper
            r = await VirusTotalScraper().process(ip)
            if r["status"] == "success":
                d = r["data"]
                row["vt_malicious"]  = d.get("malicious")
                row["vt_suspicious"] = d.get("suspicious")
            else:
                logger.warning(f"[Erreur API] VT IP [{ip}]: {r.get('error', 'status=error')} -> None")
        except Exception as e:
            logger.warning(f"[Erreur API] VT IP [{ip}]: {type(e).__name__}: {e} -> None")

    # --- AbuseIPDB : abuse_score, abuse_reports, country (fallback), isp (fallback) ---
    try:
        from backend.scrapers.abuseipdb_scraper import AbuseIPDBScraper
        r = await AbuseIPDBScraper().process(ip)
        if r["status"] == "success":
            d = r["data"]
            row["abuse_score"]   = d.get("abuse_confidence_score")
            row["abuse_reports"] = d.get("total_reports")
            row["country"]       = row["country"] or d.get("country") or None
            row["isp"]           = row["isp"] or d.get("isp") or None
    except Exception as e:
        logger.warning(f"[Erreur API] AbuseIPDB [{ip}]: {type(e).__name__}: {e}")

    # --- NVD + CISA KEV : enrichissement vulnérabilités (si Shodan a retourné des CVEs) ---
    raw_vulns_str = row.get("vulnerabilities") or ""
    cve_list = [v.strip() for v in raw_vulns_str.split("|") if v.strip().upper().startswith("CVE-")]
    if cve_list:
        # CISA KEV : catalogue statique mis en cache — pas de rate limit, toujours actif
        try:
            kev = await _get_kev_scraper()
            kev_data = await kev.check_cves(cve_list)
            row["kev_count"]                         = kev_data.get("kev_count")
            row["has_known_exploited_vulnerability"] = kev_data.get("has_known_exploited_vulnerability")
        except Exception as e:
            logger.warning(f"CISA KEV [{ip}]: {type(e).__name__}")

        # NVD : uniquement si clé API présente (sans clé = 5 req/30s, trop lent en pipeline)
        # Sans clé → lancer enrich_nvd_post.py séparément après la collecte
        nvd_api_key = os.getenv("NVD_API_KEY")
        if nvd_api_key:
            try:
                from backend.scrapers.nvd_scraper import NvdScraper
                nvd_data = await NvdScraper().enrich_cves(cve_list[:15])
                row["vulnerability_count"]          = nvd_data.get("vulnerability_count")
                row["critical_vulnerability_count"] = nvd_data.get("critical_vulnerability_count")
                row["high_vulnerability_count"]     = nvd_data.get("high_vulnerability_count")
                row["max_cvss"]                     = nvd_data.get("max_cvss")
                row["average_cvss"]                 = nvd_data.get("average_cvss")
            except Exception as e:
                logger.warning(f"NVD [{ip}]: {type(e).__name__}")
        else:
            # Renseigner vulnerability_count depuis la liste Shodan (pas de CVSS)
            row["vulnerability_count"] = len(cve_list)
            # critical/high/max_cvss/average_cvss resteront None jusqu'au post-traitement NVD
    else:
        row["vulnerability_count"]          = None
        row["critical_vulnerability_count"] = None
        row["high_vulnerability_count"]     = None
        row["max_cvss"]                     = None
        row["average_cvss"]                 = None
        row["kev_count"]                    = None
        row["has_known_exploited_vulnerability"] = None

    # --- OTX : uniquement pour les cibles malveillantes (label=1) ---
    if is_malicious:
        try:
            from backend.scrapers.otx_scraper import OTXScraper
            otx = OTXScraper()
            if otx.api_key:
                otx_data = await otx.query_ip(ip)
                row = _apply_meta(row, otx_data, allow_ti_enrichment=True)
        except Exception as e:
            logger.warning(f"OTX IP [{ip}]: {type(e).__name__}")

    return row


async def enrich_domain(
    domain: str,
    meta: Dict,
    resolve_ip: bool = False,
    skip_vt: bool = False,
) -> Dict[str, Any]:
    """
    Enrichit un domaine avec : VirusTotal → WHOIS → URLhaus → OTX.
    URLhaus et OTX n'enrichissent les champs TI que pour label=1.
    skip_vt=True : désactive VT (utile pour Tranco quand le quota est épuisé).
    """
    if _is_ip(domain):
        logger.debug(f"enrich_domain reçoit une IP ({domain}) → redirection")
        return await enrich_ip(domain, meta)

    label = meta.get("label", 1)
    is_malicious = (label == 1)

    row = _empty_row("domain", domain, label, meta.get("source", "unknown"))
    row = _apply_meta(row, meta, allow_ti_enrichment=is_malicious)

    # --- VirusTotal : vt_malicious, vt_suspicious ---
    if not skip_vt:
        try:
            from backend.scrapers.virustotal_scraper import VirusTotalScraper
            r = await VirusTotalScraper().process_domain(domain)
            if r["status"] == "success":
                d = r["data"]
                row["vt_malicious"]  = d.get("malicious")
                row["vt_suspicious"] = d.get("suspicious")
            else:
                logger.warning(f"[Erreur API] VT domain [{domain}]: {r.get('error', 'status=error')} -> None")
        except Exception as e:
            logger.warning(f"[Erreur API] VT domain [{domain}]: {type(e).__name__}: {e} -> None")

    # --- WHOIS : domain_age_days, recently_created, registrar, country (toujours) ---
    try:
        from backend.scrapers.whois_scraper import WhoisScraper
        r = await WhoisScraper().process(domain)
        if r["status"] == "success":
            d = r["data"]
            row["domain_age_days"]  = d.get("domain_age_days")
            row["recently_created"] = d.get("recently_created")
            row["registrar"]        = d.get("registrar") or None
            row["country"]          = d.get("country") or None
        else:
            logger.warning(f"[Erreur API] Whois [{domain}]: {r.get('error', 'status=error')} -> None")
    except Exception as e:
        logger.warning(f"[Erreur API] Whois [{domain}]: {type(e).__name__}: {e} -> None")

    # --- URLhaus : enrichit les champs TI uniquement pour label=1 ---
    if is_malicious:
        try:
            from backend.scrapers.urlhaus_scraper import URLhausScraper
            uh = URLhausScraper()
            uh_data = await uh.query(domain)
            merged_meta = uh.merge_with_meta(
                {k: row.get(k) for k in ("malware_family", "threat_type", "confidence_level", "tags", "first_seen")},
                uh_data
            )
            row = _apply_meta(row, merged_meta, allow_ti_enrichment=True)
        except Exception as e:
            logger.warning(f"URLhaus domain [{domain}]: {type(e).__name__}")

    # --- OTX : enrichit les champs TI uniquement pour label=1 ---
    if is_malicious:
        try:
            from backend.scrapers.otx_scraper import OTXScraper
            otx = OTXScraper()
            if otx.api_key:
                otx_data = await otx.query_domain(domain)
                row = _apply_meta(row, otx_data, allow_ti_enrichment=True)
        except Exception as e:
            logger.warning(f"OTX domain [{domain}]: {type(e).__name__}")

    # --- Résolution IP + AbuseIPDB (optionnel) ---
    if resolve_ip:
        ip = _resolve_ip(domain)
        if ip:
            try:
                from backend.scrapers.abuseipdb_scraper import AbuseIPDBScraper
                r = await AbuseIPDBScraper().process(ip)
                if r["status"] == "success":
                    d = r["data"]
                    row["abuse_score"]   = d.get("abuse_confidence_score")
                    row["abuse_reports"] = d.get("total_reports")
                    row["isp"]           = row.get("isp") or d.get("isp") or None
            except Exception as e:
                logger.warning(f"AbuseIPDB domain-IP [{domain}/{ip}]: {type(e).__name__}")

    return row


async def enrich_url(url: str, meta: Dict) -> Dict[str, Any]:
    """
    Enrichit une URL avec : VirusTotal → URLhaus (label=1 seulement).
    Les champs non applicables (ports, whois, etc.) restent '' (non applicable).
    Les champs TI restent None pour label=0 (URLhaus non appelé).
    """
    label = meta.get("label", 1)
    is_malicious = (label == 1)

    row = _empty_row("url", url, label, meta.get("source", "urlhaus"))
    row = _apply_meta(row, meta, allow_ti_enrichment=is_malicious)

    # --- VirusTotal : vt_malicious, vt_suspicious via endpoint /urls/ ---
    try:
        from backend.scrapers.virustotal_scraper import VirusTotalScraper
        vt = VirusTotalScraper()
        r = await vt.process_url(url)
        if r["status"] == "success":
            d = r["data"]
            row["vt_malicious"]  = d.get("malicious")
            row["vt_suspicious"] = d.get("suspicious")
        else:
            logger.warning(f"[Erreur API] VT URL [{url[:60]}]: {r.get('error','status=error')} -> None")
    except Exception as e:
        logger.warning(f"[Erreur API] VT URL [{url[:60]}]: {type(e).__name__}: {e} -> None")

    # --- URLhaus : enrichit les champs TI uniquement pour label=1 ---
    if is_malicious:
        try:
            from backend.scrapers.urlhaus_scraper import URLhausScraper
            uh = URLhausScraper()
            uh_data = await uh.query(url)
            merged_meta = uh.merge_with_meta(
                {k: row.get(k) for k in ("malware_family", "threat_type", "confidence_level", "tags", "first_seen")},
                uh_data
            )
            row = _apply_meta(row, merged_meta, allow_ti_enrichment=True)
        except Exception as e:
            logger.warning(f"[Erreur API] URLhaus URL [{url[:60]}]: {type(e).__name__}: {e}")

    return row


# =============================================================================
# Source ThreatFox (label=1) : IPs + domaines malveillants confirmés
# =============================================================================

def _append_row_to_csv(row: Dict, output_path: str) -> None:
    """
    Sauvegarde immédiate d'une seule ligne dans le CSV raw.
    Append-only : ne relit pas le fichier entier, juste ajoute une ligne.
    Thread-safe via un simple open/write (mono-process asyncio).
    """
    if not isinstance(row, dict):
        return
    # Nettoyer les clés internes (_label_reason, etc.)
    clean = {k: v for k, v in row.items() if not k.startswith("_")}
    # S'assurer que toutes les colonnes sont présentes
    for col in COLUMNS:
        if col not in clean:
            clean[col] = None

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    raw_path = output_path.replace(".csv", "_raw.csv")
    file_exists = os.path.exists(raw_path)

    with open(raw_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: clean.get(k, "") for k in COLUMNS})


async def _run_in_batches(
    coros,
    batch_size: int = 5,
    label: str = "",
    log_every: int = 10,
    output_path: str = None,
) -> List[Any]:
    """
    Exécute une liste de coroutines en batches séquentiels.
    Seul point d'écriture progressive dans le raw CSV (si output_path fourni).
    Les coroutines internes ne doivent JAMAIS appeler _append_row_to_csv elles-mêmes.
    """
    results = []
    total = len(coros)
    for start in range(0, total, batch_size):
        batch = coros[start:start + batch_size]
        batch_results = await asyncio.gather(*batch, return_exceptions=True)
        for r in batch_results:
            if isinstance(r, Exception):
                logger.debug(f"  {label} cible ignorée : {type(r).__name__}")
                continue
            if isinstance(r, dict):
                if output_path:
                    _append_row_to_csv(r, output_path)
                _counter.add(r.get("source", label))
                results.append(r)
        done = min(start + batch_size, total)
        if done % log_every == 0 or done == total:
            logger.info(f"  {label} {done}/{total}")
    return results



    from backend.scrapers.threatfox_scraper import ThreatFoxScraper
    logger.info(f"ThreatFox : récupération (limit={limit})...")
    result = await ThreatFoxScraper().get_iocs(limit=limit)
    if result["status"] != "success":
        logger.warning(f"ThreatFox indisponible : {result.get('error')} — source ignorée")
        return {"ips": [], "domains": [], "unique_ips": 0, "unique_domains": 0}
    d = result["data"]
    logger.info(f"ThreatFox : {d['unique_ips']} IPs, {d['unique_domains']} domaines")
    return d


async def fetch_threatfox_iocs(limit: int) -> Dict:
    from backend.scrapers.threatfox_scraper import ThreatFoxScraper
    logger.info(f"ThreatFox : récupération (limit={limit})...")
    result = await ThreatFoxScraper().get_iocs(limit=limit)
    if result["status"] != "success":
        logger.warning(f"ThreatFox indisponible : {result.get('error')} — source ignorée")
        return {"ips": [], "domains": [], "unique_ips": 0, "unique_domains": 0}
    d = result["data"]
    logger.info(f"ThreatFox : {d['unique_ips']} IPs, {d['unique_domains']} domaines")
    return d


async def build_threatfox_rows(
    ioc_data: Dict,
    max_ips: int = 50,
    max_domains: int = 50,
    concurrency: int = 5,
    resolve_domain_ip: bool = False,
    skip_vt: bool = False,
    output_path: str = None,
) -> List[Dict]:
    ips     = ioc_data["ips"][:max_ips]
    domains = ioc_data["domains"][:max_domains]
    rows: List[Dict] = []

    async def _ip(m):
        if ("ip", m.get("ip","")) in _BLOCKED:
            logger.debug(f"TF skip IP (bloquée) : {m.get('ip')}")
            return None
        try:
            return await asyncio.wait_for(enrich_ip(m["ip"], m, skip_vt=skip_vt), timeout=60)
        except asyncio.TimeoutError:
            logger.warning(f"[Pipeline timeout] TF IP abandonnée après 60s : {m.get('ip')}")
            _mark_blocked("ip", m.get("ip",""), source="threatfox")
            return None
        except Exception as e:
            logger.error(f"[Erreur API] TF IP {m.get('ip')}: {e}")
            return None

    async def _dom(m):
        if ("domain", m.get("domain","")) in _BLOCKED:
            logger.debug(f"TF skip domain (bloquée) : {m.get('domain')}")
            return None
        try:
            return await asyncio.wait_for(
                enrich_domain(m["domain"], m, resolve_ip=resolve_domain_ip), timeout=75
            )
        except asyncio.TimeoutError:
            logger.warning(f"[Pipeline timeout] TF domain abandonnée après 75s : {m.get('domain')}")
            _mark_blocked("domain", m.get("domain",""), source="threatfox")
            return None
        except Exception as e:
            logger.error(f"[Erreur API] TF domain {m.get('domain')}: {e}")
            return None

    logger.info(f"ThreatFox enrichissement : {len(ips)} IPs + {len(domains)} domaines")
    ip_results = await _run_in_batches([_ip(m) for m in ips], batch_size=concurrency, label="TF IPs", output_path=output_path)
    for r in ip_results:
        if isinstance(r, dict):
            rows.append(r)

    dom_results = await _run_in_batches([_dom(m) for m in domains], batch_size=concurrency, label="TF domaines", output_path=output_path)
    for r in dom_results:
        if isinstance(r, dict):
            rows.append(r)

    logger.info(f"ThreatFox : {len(rows)} lignes générées")
    return rows


# =============================================================================
# Source URLhaus (label=1) : URLs malveillantes confirmées
# =============================================================================

async def fetch_urlhaus_recent_urls(limit: int) -> List[Dict]:
    from backend.scrapers.urlhaus_scraper import URLhausScraper
    logger.info(f"URLhaus : récupération URLs récentes (limit={limit})...")
    urls = await URLhausScraper().get_recent_urls(limit=limit)
    logger.info(f"URLhaus : {len(urls)} URLs récupérées")
    return urls


async def build_urlhaus_rows(
    url_list: List[Dict],
    max_urls: int = 50,
    concurrency: int = 5,
    output_path: str = None,
) -> List[Dict]:
    """
    Labellisation : URLhaus (abuse.ch) est une liste noire d'URLs malveillantes validée
    manuellement par la communauté. label = 1 est justifié.
    La meta provient directement de URLhaus (threat, tags, date_added).
    """
    sem  = asyncio.Semaphore(concurrency)
    rows: List[Dict] = []

    async def _url(u):
        async with sem:
            url_val = u.get("url", "")
            if not url_val:
                return None
            meta = {
                "malware_family": u.get("threat", ""),
                "threat_type":    u.get("threat", ""),
                "tags":           u.get("tags") or [],
                "first_seen":     u.get("date_added", ""),
                "confidence_level": 85,
                "label":  1,
                "source": "urlhaus",
                "_label_reason": "urlhaus_confirmed",
            }
            try:
                r = await asyncio.wait_for(enrich_url(url_val, meta), timeout=55)
                return r
            except asyncio.TimeoutError:
                logger.warning(f"[Pipeline timeout] URLhaus URL abandonnée après 55s : {url_val[:60]}")
                return None
            except Exception as e:
                logger.error(f"[Erreur API] URLhaus URL [{url_val[:60]}]: {e}")
                return None

    sample = url_list[:max_urls]
    logger.info(f"URLhaus enrichissement : {len(sample)} URLs")
    results = await _run_in_batches([_url(u) for u in sample], batch_size=concurrency, label="URLhaus URLs", output_path=output_path)
    for r in results:
        if isinstance(r, dict):
            rows.append(r)

    logger.info(f"URLhaus : {len(rows)} lignes générées")
    return rows


# =============================================================================
# Source Safe list (label=0) : IPs/domaines de référence bénins
# =============================================================================

# Ces cibles sont des services publics reconnus mondialement.
# Justification label=0 : aucune source TI connue ne les signale comme malveillants.
SAFE_IPS = [
    # DNS publics reconnus
    "8.8.8.8",          # Google DNS
    "1.1.1.1",          # Cloudflare DNS
    "9.9.9.9",          # Quad9 DNS
    "208.67.222.222",   # OpenDNS
    "4.2.2.2",          # Level3 DNS
    "8.8.4.4",          # Google DNS secondaire
    "1.0.0.1",          # Cloudflare DNS secondaire
    "149.112.112.112",  # Quad9 secondaire
    # Grandes infrastructures cloud/CDN
    "104.16.0.1",       # Cloudflare CDN range
    "151.101.1.140",    # Fastly CDN (stackoverflow.com)
    "199.232.0.0",      # Fastly range
    "13.107.42.14",     # Microsoft Azure
    "20.112.52.29",     # Microsoft Azure
    "34.117.59.81",     # Google Cloud
    "52.84.0.1",        # AWS CloudFront range
    "172.217.14.100",   # Google
    "31.13.65.36",      # Meta/Facebook
    "185.60.216.35",    # WhatsApp/Meta
    "157.240.0.1",      # Meta range
    "17.253.144.10",    # Apple CDN
]
SAFE_DOMAINS = [
    "google.com", "microsoft.com", "github.com",
    "cloudflare.com", "openai.com", "wikipedia.org",
    "amazon.com", "apple.com", "mozilla.org",
    "ubuntu.com", "debian.org", "python.org",
]


async def build_safe_rows(concurrency: int = 5, output_path: str = None) -> List[Dict]:
    sem  = asyncio.Semaphore(concurrency)
    rows: List[Dict] = []

    benign_meta = {
        "malware_family": None, "threat_type": None, "tags": [],
        "confidence_level": None, "first_seen": None,
        "label": 0, "source": "safe_list",
    }

    async def _ip(ip):
        async with sem:
            try:
                r = await asyncio.wait_for(enrich_ip(ip, dict(benign_meta)), timeout=60)
                return r
            except asyncio.TimeoutError:
                logger.warning(f"[Pipeline timeout] Safe IP abandonnée après 60s : {ip}")
                return None
            except Exception as e:
                logger.error(f"[Erreur API] Safe IP {ip}: {e}")
                return None

    async def _dom(d):
        async with sem:
            try:
                r = await asyncio.wait_for(enrich_domain(d, dict(benign_meta)), timeout=45)
                return r
            except asyncio.TimeoutError:
                logger.warning(f"[Pipeline timeout] Safe domain abandonnée après 45s : {d}")
                return None
            except Exception as e:
                logger.error(f"[Erreur API] Safe domain {d}: {e}")
                return None

    logger.info(f"Safe list : {len(SAFE_IPS)} IPs + {len(SAFE_DOMAINS)} domaines")
    results = await _run_in_batches([_ip(ip) for ip in SAFE_IPS], batch_size=concurrency, label="Safe IPs", output_path=output_path)
    rows.extend(r for r in results if isinstance(r, dict))
    results = await _run_in_batches([_dom(d) for d in SAFE_DOMAINS], batch_size=concurrency, label="Safe domains", output_path=output_path)
    rows.extend(r for r in results if isinstance(r, dict))

    logger.info(f"Safe list : {len(rows)} lignes générées")
    return rows


# =============================================================================
# Source Tranco (label=0) : top domaines populaires légitimes
# =============================================================================

async def fetch_tranco_domains(limit: int = 500) -> List[str]:
    from backend.scrapers.tranco_scraper import TrancoScraper
    return await TrancoScraper().get_domains(limit=limit)


async def build_tranco_rows(limit: int = 500, concurrency: int = 5, skip_vt_tranco: bool = False, output_path: str = None) -> List[Dict]:
    domains = await fetch_tranco_domains(limit=limit)
    meta = {
        "malware_family": None, "threat_type": None, "tags": [],
        "confidence_level": None, "first_seen": None,
        "label": 0, "source": "tranco",
    }
    sem  = asyncio.Semaphore(concurrency)
    rows: List[Dict] = []

    async def _dom(domain):
        async with sem:
            # Skip si bloquée lors d'une collecte précédente
            if ("domain", domain) in _BLOCKED:
                logger.debug(f"Tranco skip (bloquée précédemment) : {domain}")
                return None
            # Sans VT le domaine n'attend que WHOIS (~15s max) → timeout 40s
            # Avec VT : rate limit 16s + HTTP 20s → timeout 60s
            _timeout = 40 if skip_vt_tranco else 60
            try:
                r = await asyncio.wait_for(
                    enrich_domain(domain, dict(meta), resolve_ip=False, skip_vt=skip_vt_tranco),
                    timeout=_timeout
                )
                return r
            except asyncio.TimeoutError:
                logger.warning(f"[Pipeline timeout] Tranco domain abandonnée après {_timeout}s : {domain}")
                _mark_blocked("domain", domain, source="tranco")
                return None
            except Exception as e:
                logger.error(f"[Erreur API] Tranco domain {domain}: {type(e).__name__}: {e}")
                return None

    logger.info(f"Tranco enrichissement : {len(domains)} domaines...")
    results = await _run_in_batches([_dom(d) for d in domains], batch_size=concurrency, label="Tranco", log_every=25, output_path=output_path)
    for r in results:
        if isinstance(r, dict):
            rows.append(r)

    logger.info(f"Tranco : {len(rows)} lignes générées (label=0)")
    return rows


# =============================================================================
# Source Tranco URL (label=0) : URLs bénignes validées par VirusTotal
# =============================================================================

def _load_existing_targets(output_path: str) -> set:
    """
    Charge les (target_type, target) déjà présents dans dataset_osint.csv.
    Retourne un set de tuples pour vérification rapide d'existence.
    """
    if not os.path.exists(output_path):
        return set()
    try:
        df = pd.read_csv(output_path, usecols=["target_type", "target"], dtype=str)
        return set(zip(df["target_type"].str.strip(), df["target"].str.strip()))
    except Exception as e:
        logger.warning(f"Impossible de charger les cibles existantes : {e}")
        return set()


async def build_benign_url_rows(
    tranco_limit: int = 100,
    max_benign_urls: int = 100,
    concurrency: int = 3,
    output_path: str = None,
    dataset_path: str = None,
) -> List[Dict]:
    """
    Génère des URLs bénignes depuis les top domaines Tranco.

    Règles strictes :
    - Construit https://<domaine>/ depuis les top domaines Tranco
    - Vérifie que la cible n'existe pas déjà dans le dataset
    - Valide obligatoirement avec VirusTotal : vt_malicious=0 ET vt_suspicious=0
    - Si VT indisponible (None) → candidat rejeté, jamais label=0 sans validation
    - URLhaus n'est pas appelé (il ne connaît pas les URLs légitimes)
    - Champs TI = None (non applicables pour label=0)
    - source = "tranco_url"
    """
    # dataset_path : chemin pour charger les cibles existantes (filtrage)
    # output_path  : chemin pour l'écriture progressive (None = désactivée)
    _filter_path = dataset_path or output_path
    existing = _load_existing_targets(_filter_path) if _filter_path else set()
    domains  = await fetch_tranco_domains(limit=tranco_limit)

    # Construire les URLs candidates
    candidates = []
    for domain in domains:
        url = f"https://{domain}/"
        if ("url", url) not in existing:
            candidates.append(url)
        else:
            logger.debug(f"[benign_url] Déjà présent, ignoré : {url}")

    logger.info(f"[benign_url] {len(candidates)} candidats URLs (après déduplication)")

    sem  = asyncio.Semaphore(concurrency)
    rows: List[Dict] = []
    rejected_vt_positive = 0
    rejected_vt_unavailable = 0

    async def _url(url_val: str) -> Optional[Dict]:
        nonlocal rejected_vt_positive, rejected_vt_unavailable
        async with sem:
            meta = {
                "malware_family": None, "threat_type": None, "tags": [],
                "confidence_level": None, "first_seen": None,
                "label": 0, "source": "tranco_url",
            }
            try:
                row = await asyncio.wait_for(
                    enrich_url(url_val, meta),
                    timeout=55
                )
            except asyncio.TimeoutError:
                logger.warning(f"[Pipeline timeout] benign_url abandonnée après 55s : {url_val}")
                return None
            except Exception as e:
                logger.error(f"[Erreur API] benign_url {url_val}: {e}")
                return None

            if not isinstance(row, dict):
                return None

            vt_mal = row.get("vt_malicious")
            vt_sus = row.get("vt_suspicious")

            # VT indisponible → rejeter (pas de label=0 sans validation)
            if vt_mal is None or vt_sus is None:
                rejected_vt_unavailable += 1
                _counter.reject()
                logger.warning(f"[benign_url] REJETÉ (VT indisponible) : {url_val}")
                return None

            # VT positif → rejeter
            if vt_mal > 0 or vt_sus > 0:
                rejected_vt_positive += 1
                _counter.reject()
                logger.warning(
                    f"[benign_url] REJETÉ (VT positif vt_mal={vt_mal} vt_sus={vt_sus}) : {url_val}"
                )
                return None

            # VT = 0/0 → URL validée comme bénigne
            logger.info(f"[benign_url] Validé label=0 : {url_val}")
            return row

        # Note : _counter.add() est appelé dans _run_in_batches() quand la row est retournée

    sample = candidates[:max_benign_urls * 2]  # marge pour les rejets
    results = await _run_in_batches(
        [_url(u) for u in sample],
        batch_size=concurrency,
        label="benign_url",
        output_path=output_path,
    )
    for r in results:
        if isinstance(r, dict):
            rows.append(r)
        if len(rows) >= max_benign_urls:
            break

    logger.info(
        f"[benign_url] {len(rows)} URLs bénignes validées | "
        f"rejetées VT positif={rejected_vt_positive} | "
        f"rejetées VT indisponible={rejected_vt_unavailable}"
    )
    return rows


# =============================================================================
# Source Tranco IP (label=0) : IPs bénignes validées par VT + AbuseIPDB
# =============================================================================

async def build_benign_ip_rows(
    tranco_limit: int = 200,
    max_benign_ips: int = 100,
    concurrency: int = 3,
    output_path: str = None,
    dataset_path: str = None,
) -> List[Dict]:
    """
    Génère des IPs bénignes par résolution DNS des top domaines Tranco.

    Règles strictes :
    - Résout les IPs des top domaines Tranco via DNS (socket.gethostbyname)
    - Déduplique les IPs résolues
    - Exclut toute IP déjà présente dans le dataset (toutes sources confondues)
    - Valide obligatoirement : vt_malicious=0 ET vt_suspicious=0 ET abuse_score=0
    - Si VT ou AbuseIPDB indisponible → candidat rejeté
    - source = "tranco_ip"
    """
    # dataset_path : chemin pour charger les cibles existantes (filtrage)
    # output_path  : chemin pour l'écriture progressive (None = désactivée)
    _filter_path = dataset_path or output_path
    existing = _load_existing_targets(_filter_path) if _filter_path else set()
    domains  = await fetch_tranco_domains(limit=tranco_limit)

    # Résolution DNS dans un thread (bloquant)
    logger.info(f"[benign_ip] Résolution DNS de {len(domains)} domaines Tranco...")
    resolved: Dict[str, str] = {}  # ip -> domain source

    async def _resolve(domain: str) -> Optional[tuple]:
        try:
            ip = await asyncio.to_thread(socket.gethostbyname, domain)
            return (ip, domain)
        except Exception:
            return None

    resolve_results = await asyncio.gather(*[_resolve(d) for d in domains], return_exceptions=True)
    for r in resolve_results:
        if isinstance(r, tuple) and r:
            ip, domain = r
            if ip and ip not in resolved:
                resolved[ip] = domain

    # Filtrer les IPs déjà dans le dataset
    candidates = []
    for ip, domain in resolved.items():
        if ("ip", ip) not in existing:
            candidates.append((ip, domain))
        else:
            logger.debug(f"[benign_ip] IP déjà présente, ignorée : {ip} (depuis {domain})")

    logger.info(
        f"[benign_ip] {len(candidates)} IPs candidates (résolues={len(resolved)}, "
        f"après déduplication dataset)"
    )

    sem  = asyncio.Semaphore(concurrency)
    rows: List[Dict] = []
    rejected_vt_positive   = 0
    rejected_vt_unavail    = 0
    rejected_abuse_nonzero = 0
    rejected_abuse_unavail = 0

    async def _ip(ip: str, source_domain: str) -> Optional[Dict]:
        nonlocal rejected_vt_positive, rejected_vt_unavail
        nonlocal rejected_abuse_nonzero, rejected_abuse_unavail
        async with sem:
            meta = {
                "malware_family": None, "threat_type": None, "tags": [],
                "confidence_level": None, "first_seen": None,
                "label": 0, "source": "tranco_ip",
                "_source_domain": source_domain,
            }
            try:
                row = await asyncio.wait_for(
                    enrich_ip(ip, meta),
                    timeout=60
                )
            except asyncio.TimeoutError:
                logger.warning(f"[Pipeline timeout] benign_ip abandonnée après 60s : {ip}")
                return None
            except Exception as e:
                logger.error(f"[Erreur API] benign_ip {ip}: {e}")
                return None

            if not isinstance(row, dict):
                return None

            vt_mal   = row.get("vt_malicious")
            vt_sus   = row.get("vt_suspicious")
            abuse    = row.get("abuse_score")

            # VT indisponible → rejeter
            if vt_mal is None or vt_sus is None:
                rejected_vt_unavail += 1
                _counter.reject()
                logger.warning(f"[benign_ip] REJETÉ (VT indisponible) : {ip}")
                return None

            # VT positif → rejeter
            if vt_mal > 0 or vt_sus > 0:
                rejected_vt_positive += 1
                _counter.reject()
                logger.warning(
                    f"[benign_ip] REJETÉ (VT positif vt_mal={vt_mal} vt_sus={vt_sus}) : {ip}"
                )
                return None

            # AbuseIPDB indisponible → rejeter
            if abuse is None:
                rejected_abuse_unavail += 1
                _counter.reject()
                logger.warning(f"[benign_ip] REJETÉ (AbuseIPDB indisponible) : {ip}")
                return None

            # abuse_score != 0 → rejeter
            if abuse != 0:
                rejected_abuse_nonzero += 1
                _counter.reject()
                logger.warning(
                    f"[benign_ip] REJETÉ (abuse_score={abuse}) : {ip}"
                )
                return None

            # Toutes validations passées → IP bénigne confirmée
            logger.info(
                f"[benign_ip] Validé label=0 : {ip} "
                f"(résolu depuis {source_domain})"
            )
            return row

    sample = candidates[:max_benign_ips * 2]
    results = await _run_in_batches(
        [_ip(ip, dom) for ip, dom in sample],
        batch_size=concurrency,
        label="benign_ip",
        output_path=output_path,
    )
    for r in results:
        if isinstance(r, dict):
            rows.append(r)
        if len(rows) >= max_benign_ips:
            break

    logger.info(
        f"[benign_ip] {len(rows)} IPs bénignes validées | "
        f"rejetées VT positif={rejected_vt_positive} | "
        f"rejetées VT indisponible={rejected_vt_unavail} | "
        f"rejetées abuse!=0={rejected_abuse_nonzero} | "
        f"rejetées abuse indisponible={rejected_abuse_unavail}"
    )
    return rows


# =============================================================================
# Export + validation
# =============================================================================

def _parse_confidence(value: Any, target: str = "") -> Optional[int]:
    """
    Parse confidence_level de façon stricte.
    Retourne un entier 0-100 ou None (jamais de valeur inventée).
    - None / "" / NaN      → None
    - entier 0-100         → int
    - hors plage           → None + warning
    - texte non numérique  → None + warning
    - date, booléen, etc.  → None + warning
    """
    # Gérer None et NaN pandas
    if value is None:
        return None
    try:
        import math
        if isinstance(value, float) and math.isnan(value):
            return None
    except Exception:
        pass
    if str(value).strip() in ("", "nan", "None"):
        return None
    try:
        confidence = int(float(str(value).strip()))
        if 0 <= confidence <= 100:
            return confidence
        logger.warning(
            f"confidence_level hors plage ({confidence}) pour {target!r} → None"
        )
        return None
    except (ValueError, TypeError):
        pass
    logger.warning(
        f"confidence_level invalide ({value!r}) pour {target!r} → None"
    )
    return None



def _validate_and_fix_row(row: pd.Series) -> pd.Series:
    """
    Valide et corrige une ligne avant export.
    Détecte les décalages résiduels et logge les anomalies.
    """
    row = row.copy()

    # confidence_level : doit être numérique 0-100, sinon None (jamais de valeur inventée)
    row["confidence_level"] = _parse_confidence(
        row.get("confidence_level"), row.get("target", "")
    )

    # label : doit être 0 ou 1
    lbl = row.get("label")
    try:
        lbl_int = int(float(str(lbl)))
        if lbl_int not in (0, 1):
            logger.warning(f"label invalide ({lbl}) pour {row.get('target')} → forcé à 1")
            lbl_int = 1
        row["label"] = lbl_int
    except (ValueError, TypeError):
        logger.warning(f"label non valide ('{lbl}') pour {row.get('target')} → forcé à 1")
        row["label"] = 1

    # first_seen : ne doit pas contenir un entier seul ou une valeur non-date
    fs = str(row.get("first_seen") or "")
    if fs.strip().isdigit():
        logger.warning(f"first_seen numérique pur ('{fs}') pour {row.get('target')} → vidé")
        row["first_seen"] = None

    # malware_family : ne doit pas être un nombre pur ou une date
    mf = str(row.get("malware_family") or "")
    if mf.strip().isdigit() or (len(mf) > 4 and mf[:4].isdigit() and "-" in mf):
        logger.warning(f"malware_family suspect ('{mf}') pour {row.get('target')} → vidé")
        row["malware_family"] = None

    return row


def export_and_validate(rows: List[Dict], output_path: str) -> pd.DataFrame:
    """
    Pipeline d'export en deux couches :

    1. dataset_osint_raw.csv  — historique append-only (toutes les observations)
       Chaque run ajoute de nouvelles lignes sans jamais en supprimer.
       Permet de voir l'évolution d'une cible dans le temps.

    2. dataset_osint.csv (output_path) — vue courante ML
       1 ligne par (target_type, target), keep="last" (observation la plus récente).
       C'est ce fichier qui sert de base au split train/val/test.
    """
    # --- Filtrer les non-dicts (exceptions qui auraient échappé aux gather) ---
    clean_rows = []
    for row in rows:
        if not isinstance(row, dict):
            logger.debug(f"export_and_validate : ignoré (type={type(row).__name__})")
            continue
        clean_rows.append({k: v for k, v in row.items() if not k.startswith("_")})

    df_new = pd.DataFrame(clean_rows)
    for col in COLUMNS:
        if col not in df_new.columns:
            df_new[col] = None
    df_new = df_new[COLUMNS]

    # --- Nettoyer les champs TI des nouvelles lignes label=0 ---
    benign_mask_new = df_new["label"].isin([0, "0"])
    ti_cols = ["malware_family", "threat_type", "confidence_level", "tags", "first_seen"]
    if benign_mask_new.any():
        df_new.loc[benign_mask_new, ti_cols] = None

    # =========================================================
    # COUCHE 1 : fichier raw (append-only, historique complet)
    # =========================================================
    raw_path = output_path.replace(".csv", "_raw.csv")
    if os.path.exists(raw_path):
        try:
            df_raw_existing = pd.read_csv(raw_path, dtype=str)
            for col in COLUMNS:
                if col not in df_raw_existing.columns:
                    df_raw_existing[col] = None
            df_raw_existing = df_raw_existing[COLUMNS]
        except Exception as e:
            logger.warning(f"Lecture raw impossible : {e} — réinitialisation")
            df_raw_existing = pd.DataFrame(columns=COLUMNS)
    else:
        # Premier run : migrer le dataset_osint.csv existant comme base raw
        if os.path.exists(output_path):
            try:
                df_raw_existing = pd.read_csv(output_path, dtype=str)
                for col in COLUMNS:
                    if col not in df_raw_existing.columns:
                        df_raw_existing[col] = None
                df_raw_existing = df_raw_existing[COLUMNS]
                logger.info(f"Migration : {len(df_raw_existing)} lignes existantes -> {raw_path}")
            except Exception:
                df_raw_existing = pd.DataFrame(columns=COLUMNS)
        else:
            df_raw_existing = pd.DataFrame(columns=COLUMNS)

    # Append des nouvelles lignes dans le raw (sans déduplication)
    df_raw = pd.concat([df_raw_existing, df_new], ignore_index=True)
    df_raw = df_raw[df_raw["target"].notna() & (df_raw["target"].astype(str).str.strip() != "")]
    df_raw = df_raw[df_raw["label"].isin(["0", "1", 0, 1])]

    # --- Détection des collisions de labels ---
    # Une collision = même (target_type, target) avec des labels différents
    # entre l'historique existant et les nouvelles données.
    if not df_raw_existing.empty and not df_new.empty:
        existing_labels = (
            df_raw_existing[df_raw_existing["label"].isin(["0","1",0,1])]
            .drop_duplicates(subset=["target_type","target"], keep="last")
            [["target_type","target","label"]]
        )
        new_labels = (
            df_new[df_new["label"].isin(["0","1",0,1])]
            .drop_duplicates(subset=["target_type","target"], keep="last")
            [["target_type","target","label"]]
        )
        merged_check = existing_labels.merge(
            new_labels,
            on=["target_type","target"],
            suffixes=("_hist","_new")
        )
        collisions = merged_check[
            merged_check["label_hist"].astype(str) != merged_check["label_new"].astype(str)
        ]
        if not collisions.empty:
            logger.warning(
                f"COLLISION DE LABELS DÉTECTÉE ({len(collisions)} cible(s)) — "
                f"le label historique est conservé :"
            )
            for _, row_c in collisions.iterrows():
                logger.warning(
                    f"  [{row_c['target_type']}] {row_c['target']} : "
                    f"label_hist={row_c['label_hist']} "
                    f"label_new={row_c['label_new']} → conserve {row_c['label_hist']}"
                )
            # Retirer les nouvelles lignes en collision du df_new injecté
            collision_keys = set(zip(collisions["target_type"], collisions["target"]))
            mask_collision = df_new.apply(
                lambda r: (r["target_type"], r["target"]) in collision_keys, axis=1
            )
            if mask_collision.any():
                df_new = df_new[~mask_collision].copy()
                # Reconstruire df_raw sans les lignes en collision des nouvelles données
                df_raw = pd.concat([df_raw_existing, df_new], ignore_index=True)
                df_raw = df_raw[df_raw["target"].notna() & (df_raw["target"].astype(str).str.strip() != "")]
                df_raw = df_raw[df_raw["label"].isin(["0", "1", 0, 1])]

    # Nettoyer TI sur toutes les lignes label=0 du raw
    benign_mask_raw = df_raw["label"].isin([0, "0"])
    if benign_mask_raw.any():
        df_raw.loc[benign_mask_raw, ti_cols] = None

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_raw.to_csv(raw_path, index=False, encoding="utf-8")
    logger.info(f"Raw historique : {raw_path} ({len(df_raw)} observations total)")

    # =========================================================
    # COUCHE 2 : vue courante ML (1 ligne par cible, keep="last")
    # =========================================================
    # Trier par collected_at pour que keep="last" = observation la plus récente
    df_raw_sorted = df_raw.copy()
    df_raw_sorted["collected_at"] = pd.to_datetime(
        df_raw_sorted["collected_at"], errors="coerce"
    )
    df_raw_sorted = df_raw_sorted.sort_values("collected_at", na_position="first")
    df_current = df_raw_sorted.drop_duplicates(
        subset=["target_type", "target"], keep="last"
    ).copy()
    df_current["collected_at"] = df_current["collected_at"].astype(str)

    # Validation et correction ligne par ligne
    df_current = df_current.apply(_validate_and_fix_row, axis=1)

    df_current.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(f"Vue courante ML : {output_path} ({len(df_current)} cibles uniques)")

    # Compteur "nouvelles cibles" = cibles absentes de la vue courante AVANT ce run.
    # On compare df_new vs df_raw_existing dédupliqué (= état avant ce run),
    # PAS vs le raw complet qui contient tout l'historique.
    existing_current_keys = set(
        zip(
            df_raw_existing["target_type"].astype(str).str.strip(),
            df_raw_existing["target"].astype(str).str.strip(),
        )
    ) if not df_raw_existing.empty else set()
    # On déduplique pour avoir l'état "vue courante avant ce run"
    if not df_raw_existing.empty:
        _df_prev = df_raw_existing.drop_duplicates(
            subset=["target_type", "target"], keep="last"
        )
        existing_current_keys = set(
            zip(
                _df_prev["target_type"].astype(str).str.strip(),
                _df_prev["target"].astype(str).str.strip(),
            )
        )

    new_keys = set(
        zip(
            df_new["target_type"].astype(str).str.strip(),
            df_new["target"].astype(str).str.strip(),
        )
    ) - existing_current_keys
    logger.info(
        f"Nouvelles cibles ajoutées : {len(new_keys)} "
        f"(par rapport à la vue courante avant ce run)"
    )

    return df_current


def print_stats(df: pd.DataFrame) -> None:
    total     = len(df)
    malicious = len(df[df["label"] == 1])
    benign    = len(df[df["label"] == 0])

    print("\n" + "=" * 55)
    print("STATISTIQUES DU DATASET")
    print("=" * 55)
    print(f"  Total          : {total}")
    print(f"  Malveillants   : {malicious} (label=1)")
    print(f"  Benins         : {benign} (label=0)")
    print(f"\n  Repartition par source :")
    for source, count in df["source"].value_counts().items():
        lbl = df[df["source"] == source]["label"].mode()
        lbl_val = lbl.iloc[0] if not lbl.empty else "?"
        print(f"    {source:<20} {count:>5} entrees  (label={lbl_val})")

    print(f"\n  Repartition par target_type :")
    for tt, count in df["target_type"].value_counts().items():
        print(f"    {tt:<20} {count:>5} entrees")

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print(f"\n  Valeurs manquantes (None = API non disponible) :")
        for col, cnt in missing.items():
            print(f"    {col:<25} {cnt:>5} lignes")

    # --- Validation confidence_level ---
    conf_notnull = df[df["confidence_level"].notna()]
    invalid_conf = conf_notnull[
        pd.to_numeric(conf_notnull["confidence_level"], errors="coerce").isna()
    ]
    print(f"\n  Validation confidence_level :")
    print(f"    Valeurs invalides (non numerique) : {len(invalid_conf)}")
    if len(invalid_conf) > 0:
        print(invalid_conf[["target", "confidence_level"]].head(5).to_string())

    numeric_conf = pd.to_numeric(df["confidence_level"], errors="coerce")
    invalid_range = df[
        numeric_conf.notna() & ((numeric_conf < 0) | (numeric_conf > 100))
    ]
    print(f"    Valeurs hors [0,100]              : {len(invalid_range)}")
    none_conf = df["confidence_level"].isna().sum()
    print(f"    Valeurs None (info indisponible)  : {none_conf} / {len(df)}")
    print("=" * 55 + "\n")


# =============================================================================
# Pipeline principal
# =============================================================================

async def generate(
    # ThreatFox
    tf_limit: int        = 1000,
    max_ips: int         = 50,
    max_domains: int     = 50,
    # URLhaus
    max_urls: int        = 50,
    include_urlhaus: bool = True,
    # Safe list
    include_safe: bool   = True,
    # Tranco
    tranco_limit: int    = 50,
    include_tranco: bool = True,
    # Bénins supplémentaires
    benign_urls: int     = 0,   # URLs bénignes depuis Tranco (0 = désactivé)
    benign_ips: int      = 0,   # IPs bénignes depuis résolution Tranco (0 = désactivé)
    # Divers
    concurrency: int     = 5,
    output: str          = DEFAULT_OUTPUT,
    resolve_domain_ip: bool = False,
    skip_vt: bool        = False,
    skip_vt_tranco: bool = False,
) -> str:
    logger.info("=== Génération du dataset OSINT ===")
    if skip_vt:
        logger.warning("VirusTotal désactivé (--no-vt)")
    elif skip_vt_tranco:
        logger.warning("VirusTotal désactivé pour Tranco (--no-vt-tranco)")
    if benign_urls > 0:
        logger.info(f"URLs bénignes demandées : max {benign_urls} (validation VT obligatoire)")
    if benign_ips > 0:
        logger.info(f"IPs bénignes demandées  : max {benign_ips} (validation VT+AbuseIPDB obligatoire)")
    logger.info(f"Sauvegarde progressive activée → {output.replace('.csv', '_raw.csv')}")

    global _BLOCKED
    _BLOCKED = _load_blocked_targets()
    _counter.reset()

    all_rows: List[Dict] = []

    # --- ThreatFox (label=1) ---
    ioc_data = await fetch_threatfox_iocs(limit=tf_limit)
    tf_rows  = await build_threatfox_rows(
        ioc_data, max_ips, max_domains, concurrency, resolve_domain_ip,
        skip_vt=skip_vt, output_path=None
    )
    all_rows.extend(tf_rows)
    logger.info(f"ThreatFox : {len(tf_rows)} entrées")

    # --- URLhaus (label=1) ---
    if include_urlhaus and max_urls > 0:
        url_list     = await fetch_urlhaus_recent_urls(limit=max_urls * 2)
        urlhaus_rows = await build_urlhaus_rows(url_list, max_urls, concurrency, output_path=None)
        all_rows.extend(urlhaus_rows)
        logger.info(f"URLhaus : {len(urlhaus_rows)} entrées")

    # --- Safe list (label=0) ---
    if include_safe:
        safe_rows = await build_safe_rows(concurrency, output_path=None)
        all_rows.extend(safe_rows)
        logger.info(f"Safe list : {len(safe_rows)} entrées")

    # --- Tranco domaines (label=0) ---
    if include_tranco and tranco_limit > 0:
        tranco_rows = await build_tranco_rows(tranco_limit, concurrency, skip_vt_tranco=skip_vt_tranco, output_path=None)
        all_rows.extend(tranco_rows)
        logger.info(f"Tranco : {len(tranco_rows)} entrées")

    # --- URLs bénignes Tranco (label=0, validation VT obligatoire) ---
    if benign_urls > 0:
        if skip_vt:
            logger.warning("--benign-urls ignoré : --no-vt actif, VT obligatoire pour valider les bénignes")
        else:
            # tranco_limit doit être assez grand pour dépasser les URLs déjà collectées.
            # On charge (benign_urls * 6) domaines minimum pour avoir suffisamment de
            # candidats nets après déduplication avec le dataset existant.
            # Si --tranco est passé, on prend le max pour respecter le paramètre utilisateur.
            _bu_tranco = max(tranco_limit * 2, benign_urls * 6, 600)
            bu_rows = await build_benign_url_rows(
                tranco_limit=_bu_tranco,
                max_benign_urls=benign_urls,
                concurrency=concurrency,
                output_path=None,
                dataset_path=output,
            )
            all_rows.extend(bu_rows)
            logger.info(f"URLs bénignes validées : {len(bu_rows)} entrées")

    # --- IPs bénignes Tranco (label=0, validation VT+AbuseIPDB obligatoire) ---
    if benign_ips > 0:
        if skip_vt:
            logger.warning("--benign-ips ignoré : --no-vt actif, VT obligatoire pour valider les bénignes")
        else:
            bi_rows = await build_benign_ip_rows(
                tranco_limit=max(tranco_limit * 3, benign_ips * 3),
                max_benign_ips=benign_ips,
                concurrency=concurrency,
                output_path=None,
                dataset_path=output,
            )
            all_rows.extend(bi_rows)
            logger.info(f"IPs bénignes validées : {len(bi_rows)} entrées")

    if not all_rows:
        logger.error("Aucune donnée collectée — vérifiez les APIs et la connectivité")
        return output

    logger.info(f"[Collecte terminée] {_counter.summary()}")
    df = export_and_validate(all_rows, output)
    print_stats(df)
    return output


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Générateur de dataset OSINT pour modèle ML",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ThreatFox
    parser.add_argument("--tf-limit",     type=int, default=1000,
                        help="Nombre d'IOC ThreatFox à récupérer")
    parser.add_argument("--max-ips",      type=int, default=50,
                        help="IPs ThreatFox à enrichir")
    parser.add_argument("--max-domains",  type=int, default=50,
                        help="Domaines ThreatFox à enrichir")

    # URLhaus
    parser.add_argument("--max-urls",     type=int, default=50,
                        help="URLs URLhaus à enrichir (0 = désactivé)")
    parser.add_argument("--no-urlhaus",   action="store_true",
                        help="Désactiver URLhaus comme source primaire")

    # Bénins
    parser.add_argument("--no-safe",      action="store_true",
                        help="Désactiver la safe list")
    parser.add_argument("--tranco",       type=int, default=50,
                        help="Domaines Tranco à enrichir (0 = désactivé)")
    parser.add_argument("--no-tranco",    action="store_true",
                        help="Désactiver Tranco")

    # Divers
    parser.add_argument("--concurrency",  type=int, default=5,
                        help="Requêtes parallèles max")
    parser.add_argument("--output",       type=str, default=DEFAULT_OUTPUT,
                        help="Chemin du fichier CSV de sortie")
    parser.add_argument("--resolve-ip",   action="store_true",
                        help="Résoudre l'IP des domaines ThreatFox pour AbuseIPDB")
    parser.add_argument("--no-vt",        action="store_true",
                        help="Désactiver VirusTotal (utile si quota épuisé)")
    parser.add_argument("--no-vt-tranco", action="store_true",
                        help="Désactiver VirusTotal uniquement pour Tranco")

    # Bénins supplémentaires (validation VT obligatoire)
    parser.add_argument("--benign-urls",  type=int, default=0,
                        help="URLs bénignes à valider depuis Tranco (0 = désactivé)")
    parser.add_argument("--benign-ips",   type=int, default=0,
                        help="IPs bénignes à valider depuis résolution Tranco (0 = désactivé)")

    args = parser.parse_args()

    asyncio.run(generate(
        tf_limit          = args.tf_limit,
        max_ips           = args.max_ips,
        max_domains       = args.max_domains,
        max_urls          = 0 if args.no_urlhaus else args.max_urls,
        include_urlhaus   = not args.no_urlhaus,
        include_safe      = not args.no_safe,
        tranco_limit      = 0 if args.no_tranco else args.tranco,
        include_tranco    = not args.no_tranco,
        benign_urls       = args.benign_urls,
        benign_ips        = args.benign_ips,
        concurrency       = args.concurrency,
        output            = args.output,
        resolve_domain_ip = args.resolve_ip,
        skip_vt           = args.no_vt,
        skip_vt_tranco    = args.no_vt or args.no_vt_tranco,
    ))
