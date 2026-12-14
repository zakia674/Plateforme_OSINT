"""
LLM Recommendation Engine — backend/ai/llm_recommender.py

Génère des explications et recommandations de sécurité à partir
des résultats du risk engine (risk_score / risk_level + indicateurs OSINT).

Règles fondamentales :
- Le LLM n'est JAMAIS autorisé à modifier le risk_score ou le risk_level.
- None signifie "information indisponible", jamais "valeur zéro" ou "absence de menace".
- En cas de réponse LLM invalide, une erreur contrôlée est retournée sans planter.
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

VALID_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH", "CRITICAL", "UNKNOWN"}
VALID_PRIORITIES  = {"URGENT", "HIGH", "MEDIUM", "LOW"}
PROMPT_PATH       = Path(__file__).parent / "prompts" / "security_recommendation.txt"


# ---------------------------------------------------------------------------
# Abstraction LLMProvider
# ---------------------------------------------------------------------------

class LLMProvider(ABC):
    """Interface abstraite pour tout fournisseur LLM."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Appelle le LLM et retourne la réponse brute (string).
        Doit retourner un JSON valide selon le schéma défini dans le prompt système.
        """
        ...


# ---------------------------------------------------------------------------
# Implémentation Mock (test / développement sans API réelle)
# ---------------------------------------------------------------------------

class MockLLMProvider(LLMProvider):
    """
    Fournisseur factice pour les tests.
    Génère une réponse structurée en 7 phases basée sur les données d'entrée,
    sans appel réseau. Compatible avec le nouveau schéma ML + SHAP.
    """

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            start = user_prompt.index("{")
            data  = json.loads(user_prompt[start:])
        except (ValueError, json.JSONDecodeError):
            data = {}

        risk_score = data.get("risk_score", 0.0)
        risk_level = data.get("risk_level", "LOW")
        risk_label = data.get("risk_label", 0)
        target     = data.get("target", "unknown")
        t_type     = data.get("target_type", "ip")
        indicators = data.get("indicators", {})
        ml_ctx     = data.get("ml_context", {})

        findings         = _build_mock_findings(indicators)
        recommendations  = _build_mock_recommendations(indicators, risk_level)
        limitations      = _build_mock_limitations(indicators)
        shap_drivers     = _build_mock_shap_drivers(ml_ctx)

        TYPE_FR = {"ip": "adresse IP", "domain": "domaine", "url": "URL", "email": "adresse e-mail", "username": "nom d'utilisateur", "phone": "numéro de téléphone", "hash": "fichier (hash)"}
        LEVEL_FR = {"CRITICAL": "CRITIQUE", "HIGH": "ÉLEVÉ", "MEDIUM": "MODÉRÉ", "LOW": "FAIBLE"}
        type_fr  = TYPE_FR.get(t_type, t_type)
        level_fr = LEVEL_FR.get(risk_level, risk_level)

        # Divergence ML A0 ↔ OSINT
        divergence      = ml_ctx.get("divergence", False)
        divergence_note = ml_ctx.get("divergence_note", "")
        osint_level     = ml_ctx.get("osint_level", risk_level)
        osint_level_fr  = LEVEL_FR.get(osint_level, osint_level)

        # Détecter types OSINT-only (pas de modèle ML)
        is_osint_only = ml_ctx.get("model", "").startswith("N/A") or not ml_ctx.get("feature_names")

        if is_osint_only:
            # Résumé sans mention de score ML
            if risk_level == "UNKNOWN":
                summary = (
                    f"La cible {target} ({type_fr}) n'a pas pu être évaluée faute de données OSINT suffisantes. "
                    f"Aucun modèle ML n'existe pour ce type de cible. "
                    f"{_mock_summary_detail(indicators, risk_level)}"
                )
            else:
                summary = (
                    f"La cible {target} ({type_fr}) a été évaluée {level_fr} "
                    f"sur la base des sources OSINT disponibles (aucun modèle ML pour ce type). "
                    f"{_mock_summary_detail(indicators, risk_level)}"
                )
        elif divergence:
            summary = (
                f"DIVERGENCE ML↔OSINT détectée pour {target} ({type_fr}). "
                f"Le modèle A0 (infrastructure comportementale) évalue le risque à {level_fr} "
                f"(score : {risk_score:.4f}), basé uniquement sur l'empreinte réseau. "
                f"Cependant, les sources OSINT indépendantes signalent un niveau {osint_level_fr}. "
                f"{_mock_summary_detail(indicators, osint_level)} "
                f"Recommandation : s'appuyer sur les preuves OSINT pour confirmer la menace — "
                f"le score ML faible s'explique par un profil infrastructure légitime."
            )
        else:
            summary = (
                f"La cible {target} ({type_fr}) a été évaluée comme {level_fr} "
                f"(score A0 : {risk_score:.4f}). "
                f"{_mock_summary_detail(indicators, risk_level)}"
            )

        response = {
            "summary":    summary,
            "user_explanation": _build_user_explanation(
                target, t_type, risk_score, risk_level, indicators, ml_ctx, divergence,
                osint_level, divergence_note,
            ),
            "risk_level": risk_level,
            "risk_score": risk_score,
            "risk_label": risk_label,
            "ml_explanation": {
                "model":        ml_ctx.get("model", "XGBoost"),
                "probability":  None if is_osint_only else risk_score,
                "top_drivers":  [] if is_osint_only else shap_drivers,
                "ml_available": not is_osint_only,
            },
            "analysis_phases": {
                "identifier":  _mock_identifier(target, t_type, indicators),
                "investiguer": _mock_investiguer(indicators, ml_ctx),
                "evaluer":     _mock_evaluer(risk_score, risk_level, ml_ctx),
                "prioriser":   _mock_prioriser(risk_level, indicators),
                "recommander": recommendations,
                "remedier":    _mock_remedier(indicators, risk_level),
                "verifier":    _mock_verifier(risk_level, indicators),
            },
            "key_findings":    findings,
            "limitations":     limitations,
        }
        return json.dumps(response, ensure_ascii=False, indent=2)


def _build_user_explanation(
    target: str,
    t_type: str,
    risk_score: float,
    risk_level: str,
    indicators: dict,
    ml_ctx: dict,
    divergence: bool,
    osint_level: str,
    divergence_note: str,
) -> str:
    """
    Génère une explication en langage simple pour un utilisateur non-technicien.
    Sélectionne les 2-3 signaux OSINT les plus importants.
    Distingue explicitement le score ML du niveau OSINT en cas de divergence.
    N'invente aucune donnée. Ne modifie pas risk_score / risk_level / risk_label.
    """
    TYPE_FR = {
        "ip": "adresse IP", "domain": "nom de domaine",
        "url": "adresse web (URL)", "email": "adresse e-mail",
        "username": "nom d'utilisateur", "phone": "numéro de téléphone",
        "hash": "fichier (hash)",
    }
    # Déterminant selon le genre du type
    TYPE_DET = {
        "ip": "Cette", "domain": "Ce", "url": "Cette",
        "email": "Cette", "username": "Ce", "phone": "Ce",
        "hash": "Ce",
    }
    LEVEL_SIMPLE = {
        "CRITICAL": "critique",
        "HIGH":     "élevé",
        "MEDIUM":   "modéré",
        "LOW":      "faible",
        "UNKNOWN":  "indéterminé",
    }
    type_fr   = TYPE_FR.get(t_type, t_type)
    det       = TYPE_DET.get(t_type, "Cette")
    level_txt = LEVEL_SIMPLE.get(risk_level, risk_level.lower())

    vt_mal   = indicators.get("vt_malicious")
    abuse_sc = indicators.get("abuse_score")
    otx_p    = indicators.get("otx_pulse_count")
    vuln_c   = indicators.get("vulnerability_count")
    mal_fam  = indicators.get("malware_family")
    kev      = indicators.get("has_known_exploited_vulnerability")
    age      = indicators.get("domain_age_days")
    recently = indicators.get("recently_created")

    # ── Cas spécial username : formulation selon état du scan ────────────────
    if t_type == "username":
        scan_status    = indicators.get("scan_status")
        accounts_found = indicators.get("accounts_found")
        sherlock_ok    = indicators.get("sherlock_success", False)
        input_valid    = indicators.get("input_valid", True)
        reason         = indicators.get("sherlock_reason", "")
        input_error    = indicators.get("input_error", "")

        if not input_valid:
            return (
                f"Le nom d'utilisateur fourni est invalide et n'a pas pu être analysé. "
                f"{input_error} "
                "Aucune donnée OSINT n'a été collectée. "
                "Aucun modèle ML n'est disponible pour ce type de cible."
            )
        if scan_status == "unavailable" or not sherlock_ok:
            r = f" ({reason})" if reason else ""
            return (
                f"Le nom d'utilisateur n'a pas pu être évalué de manière fiable. "
                f"L'outil de recherche OSINT (Sherlock) n'a pas fourni de résultat exploitable{r}. "
                "Aucun compte ne peut donc être considéré comme confirmé ou infirmé. "
                "Source indisponible ≠ absence de menace — "
                "les données disponibles sont insuffisantes pour conclure."
            )
        if scan_status == "completed" and accounts_found is not None:
            if accounts_found == 0:
                return (
                    f"La recherche Sherlock pour ce nom d'utilisateur s'est terminée sans résultat. "
                    "Aucun compte n'a été confirmé sur les plateformes analysées. "
                    "Cela ne constitue pas une preuve d'absence de présence en ligne — "
                    "Sherlock ne couvre pas toutes les plateformes existantes. "
                    "Aucun modèle ML n'est disponible pour ce type de cible."
                )
            return (
                f"La recherche Sherlock a confirmé {accounts_found} compte(s) "
                f"pour ce nom d'utilisateur. "
                "Une présence multi-plateforme peut indiquer une surface d'attaque étendue "
                "(phishing, usurpation d'identité, fuites de données croisées). "
                "Aucun modèle ML n'est disponible pour ce type de cible — "
                "l'évaluation repose exclusivement sur les données OSINT collectées."
            )
        # fallback
        return (
            "Les données OSINT pour ce nom d'utilisateur sont insuffisantes pour conclure. "
            "Aucun modèle ML n'est disponible pour ce type de cible."
        )

    # ── Cas spécial hash : formulation réaliste SOC ───────────────────────────
    if t_type == "hash":
        hash_status = indicators.get("hash_status")
        total_eng   = indicators.get("total_engines")
        vt_sus      = indicators.get("vt_suspicious", 0) or 0

        # Ordre de priorité strict : hash_status est la source de vérité
        # 1. Indisponible (API hors ligne, quota, timeout)
        if hash_status == "unavailable" or (hash_status is None and vt_mal is None):
            return (
                "Le fichier correspondant à cette empreinte n'a pas pu être évalué "
                "— VirusTotal était indisponible lors de l'analyse. "
                "L'absence de résultat ne signifie pas que le fichier est sûr. "
                "Aucun modèle ML n'est disponible pour les hashes : "
                "relancer l'analyse ou soumettre le fichier manuellement sur VirusTotal."
            )
        # 2. Hash inconnu de VT (jamais soumis ou hors base)
        if hash_status == "unknown":
            return (
                "L'empreinte de ce fichier n'est pas référencée dans la base de données VirusTotal. "
                "Absence de détection ≠ fichier sûr — il peut simplement ne pas avoir été soumis. "
                "Aucun modèle ML n'est disponible pour les hashes : "
                "si ce fichier provient d'une source non fiable, soumettre l'échantillon sur VirusTotal "
                "ou l'analyser dans un environnement sandbox isolé."
            )
        # 3. Hash connu de VT (hash_status == "known" — total > 0 dans parse_hash)
        if vt_mal is not None and vt_mal >= 1:
            total_str = f" sur {int(total_eng)}" if total_eng else ""
            vt_str = (
                f"{int(vt_mal)} moteur{'s' if vt_mal > 1 else ''} antivirus{total_str} "
                f"{'ont' if vt_mal > 1 else 'a'} identifié ce fichier comme malveillant"
            )
            if vt_sus and vt_sus >= 1:
                vt_str += f" ({int(vt_sus)} supplémentaire{'s' if vt_sus > 1 else ''} suspect{'s' if vt_sus > 1 else ''})"
            malware_str = f" Famille identifiée : « {mal_fam} »." if mal_fam else ""
            HASH_INTRO = {
                "CRITICAL": "présente un risque critique",
                "HIGH":     "présente un risque élevé",
                "MEDIUM":   "présente un risque modéré",
                "LOW":      "ne présente pas de détection active",
            }
            intro = HASH_INTRO.get(risk_level, "présente un risque à évaluer")
            return (
                f"Le fichier correspondant à cette empreinte {intro}. "
                f"{vt_str}.{malware_str} "
                "Aucun modèle ML n'est disponible pour les hashes : "
                "l'évaluation repose exclusivement sur les renseignements de sécurité externes. "
                + (
                    "Mettre le fichier en quarantaine, bloquer son exécution et escalader au SOC."
                    if risk_level in ("HIGH", "CRITICAL") else
                    "Surveiller les systèmes ayant exécuté ce fichier. "
                    "Aucun moteur ne le signale comme malveillant mais les bases ne sont pas exhaustives."
                )
            )
        # 4. Hash connu VT avec 0 détection — n'affirmer "connu" que si hash_status le confirme
        if hash_status == "known":
            total_str = f"{int(total_eng)} moteurs consultés" if total_eng else "moteurs consultés"
            return (
                f"Le fichier correspondant à cette empreinte est connu de VirusTotal ({total_str}) "
                "et aucun moteur ne le signale comme malveillant. "
                "Cela ne garantit pas que le fichier est sûr — les bases antivirus ne sont pas exhaustives. "
                "Aucun modèle ML n'est disponible pour les hashes. "
                "Surveillance standard suffisante sauf contexte suspect."
            )
        # Fallback sécurisé — statut hash non reconnu
        return (
            "Le statut de ce fichier dans VirusTotal n'a pas pu être déterminé. "
            "Par précaution, traiter ce fichier comme potentiellement dangereux "
            "jusqu'à confirmation par une analyse complémentaire."
        )

    # ── Phrase 1 : niveau de risque global ───────────────────────────────────
    INTRO_LEVEL = {
        "CRITICAL": "un risque important",
        "HIGH":     "un risque important",
        "MEDIUM":   "un risque modéré",
        "LOW":      "un risque faible",
        "UNKNOWN":  "un niveau de risque indéterminé",
    }
    sentence1 = (
        f"{det} {type_fr} présente {INTRO_LEVEL.get(risk_level, 'un niveau de risque à évaluer')}."
    )

    # ── Sélection des 2-3 signaux OSINT les plus forts ────────────────────────
    signals = []

    if kev is True:
        signals.append((100,
            "une faille de sécurité activement exploitée (catalogue CISA) a été identifiée "
            "sur cette infrastructure"
        ))
    if vt_mal is not None and vt_mal >= 1:
        signals.append((vt_mal * 2,
            f"{int(vt_mal)} moteur{'s' if vt_mal > 1 else ''} antivirus de VirusTotal "
            f"{'ont' if vt_mal > 1 else 'a'} signalé cette {'adresse' if t_type == 'ip' else 'cible'} "
            f"comme malveillante"
        ))
    if mal_fam:
        signals.append((80,
            f"un programme malveillant de type « {mal_fam} » lui a été associé"
        ))
    if otx_p is not None and otx_p >= 1:
        signals.append((otx_p,
            f"{int(otx_p)} rapport{'s' if otx_p > 1 else ''} de menaces partagés "
            f"entre équipes de sécurité (OTX) la référencent"
        ))
    if vuln_c is not None and vuln_c >= 1:
        signals.append((min(vuln_c, 60),
            f"{int(vuln_c)} vulnérabilité{'s CVE ont été associées' if vuln_c > 1 else ' CVE a été associée'} "
            f"à cette infrastructure"
        ))
    if abuse_sc is not None and abuse_sc >= 25:
        signals.append((abuse_sc * 0.8,
            f"AbuseIPDB lui attribue un score d'abus de {int(abuse_sc)}/100"
        ))
    if recently is True and age is not None:
        signals.append((50,
            f"ce domaine vient d'être créé il y a {int(age)} jour{'s' if age > 1 else ''}, "
            "ce qui est fréquent dans les attaques de phishing (faux sites)"
        ))

    # Trier par poids décroissant et garder les 3 premiers
    top_signals = [txt for _, txt in sorted(signals, key=lambda x: -x[0])[:3]]

    if top_signals:
        # Chaque signal est un fragment de phrase qui peut se lire seul.
        # On les assemble avec des points-virgules, premier avec majuscule.
        first = top_signals[0][0].upper() + top_signals[0][1:]
        rest  = top_signals[1:]
        if not rest:
            sentence2 = first + "."
        else:
            sentence2 = first + " ; " + " ; ".join(rest) + "."
    elif vt_mal is None and abuse_sc is None and otx_p is None:
        sentence2 = (
            "Certaines données de sécurité n'étaient pas disponibles lors de l'analyse "
            "— cela ne signifie pas que la cible est sans danger."
        )
    else:
        sentence2 = (
            "Les sources consultées n'ont pas détecté de signal fort, "
            "mais le niveau de risque reflète l'évaluation globale du modèle."
        )

    # ── Phrase 3 : ML vs OSINT (distinction explicite si divergence) ─────────
    ml_score_pct = round(risk_score * 100, 2) if risk_score <= 1.0 else round(risk_score, 2)
    osint_txt    = LEVEL_SIMPLE.get(osint_level, "") if osint_level else ""

    # Détecter les types OSINT-only (aucun modèle ML disponible)
    ml_model_name = ml_ctx.get("model", "")
    is_osint_only = (
        ml_model_name.startswith("N/A") or
        ml_ctx.get("risk_probability") is None and not ml_ctx.get("feature_names")
    )

    if is_osint_only:
        # Aucun modèle ML pour ce type de cible — ne jamais mentionner de score ML
        if risk_level in ("UNKNOWN", None) or risk_level == "UNKNOWN":
            sentence3 = (
                "Aucun modèle ML n'est disponible pour ce type de cible. "
                "Les données OSINT collectées ne permettent pas d'établir un niveau de risque fiable — "
                "relancer l'analyse ou consulter d'autres sources."
            )
        elif risk_level in ("HIGH", "CRITICAL"):
            sentence3 = (
                "Aucun modèle ML n'est disponible pour ce type de cible. "
                "Ce niveau de risque est basé exclusivement sur les sources OSINT consultées — "
                "une vérification manuelle est recommandée avant toute action."
            )
        else:
            sentence3 = (
                "Aucun modèle ML n'est disponible pour ce type de cible. "
                "L'évaluation repose uniquement sur les données OSINT disponibles. "
                "L'absence de signal ne signifie pas que la cible est sans danger."
            )
    elif divergence and osint_level and osint_level != risk_level:
        sentence3 = (
            f"Le modèle ML évalue le risque à un niveau {level_txt} "
            f"(score {ml_score_pct}/100, basé sur le profil réseau), "
            f"tandis que les sources de sécurité externes indiquent un niveau {osint_txt} — "
            f"il est conseillé de tenir compte des deux évaluations."
        )
    elif risk_level in ("HIGH", "CRITICAL"):
        sentence3 = (
            f"Le modèle ML estime le risque à un niveau {level_txt} "
            f"(score {ml_score_pct}/100) et les sources externes confirment cette évaluation — "
            f"une attention immédiate est recommandée."
        )
    elif risk_level == "MEDIUM":
        sentence3 = (
            f"Le modèle ML estime le risque à un niveau {level_txt} "
            f"(score {ml_score_pct}/100). "
            "Une surveillance renforcée est conseillée avant toute interaction avec cette cible."
        )
    else:
        sentence3 = (
            f"Le modèle ML estime le risque à un niveau {level_txt} "
            f"(score {ml_score_pct}/100). "
            "Aucune action urgente n'est requise, mais une surveillance de routine reste recommandée."
        )

    return f"{sentence1} {sentence2} {sentence3}"


def _build_mock_shap_drivers(ml_ctx: dict) -> list:
    shap_list = ml_ctx.get("top_shap_contributions", [])
    FEAT_FR = {
        "vt_malicious": "moteurs VT malveillants",
        "vt_suspicious": "moteurs VT suspects",
        "domain_age_days": "âge du domaine (jours)",
        "ports_open_count": "ports ouverts",
        "abuse_score": "score AbuseIPDB",
        "abuse_reports": "signalements AbuseIPDB",
    }
    drivers = []
    for c in shap_list[:3]:
        feat = c.get("feature", "inconnu")
        feat_fr = FEAT_FR.get(feat, feat)
        val  = c.get("value")
        sv   = c.get("shap_value", 0.0)
        direction = "augmenté" if sv > 0 else "diminué"
        val_str = str(val) if val is not None else "NON DISPONIBLE"
        drivers.append({
            "feature": feat,
            "value": val,
            "shap_value": sv,
            "interpretation": (
                f"La variable '{feat_fr}' avec la valeur {val_str} a "
                f"{direction} le score de risque de {abs(sv):.4f}."
            ),
        })
    if not drivers:
        drivers.append({
            "feature": "vt_malicious",
            "value": None,
            "shap_value": 0.0,
            "interpretation": "Aucune contribution SHAP disponible pour cette prédiction.",
        })
    return drivers


def _mock_identifier(target: str, t_type: str, indicators: dict) -> str:
    country = indicators.get("country") or "pays inconnu"
    isp     = indicators.get("isp") or "hébergeur inconnu"
    registrar = indicators.get("registrar")
    if t_type == "ip":
        return (
            f"La cible {target} est une adresse IP hébergée en {country} "
            f"(organisation : {isp})."
        )
    elif t_type == "domain":
        reg_str = f", enregistré via {registrar}" if registrar else ""
        return (
            f"La cible {target} est un nom de domaine{reg_str}, "
            f"associé à une infrastructure hébergée en {country}."
        )
    else:
        return (
            f"La cible {target} est une URL hébergée en {country} "
            f"(hébergeur : {isp})."
        )


def _mock_investiguer(indicators: dict, ml_ctx: dict) -> str:
    parts = []
    vt_mal = indicators.get("vt_malicious")
    vt_sus = indicators.get("vt_suspicious")
    abuse  = indicators.get("abuse_score")
    abuse_reports = indicators.get("abuse_reports")
    age    = indicators.get("domain_age_days")
    ports  = indicators.get("ports_open_count")
    otx_pulses = indicators.get("otx_pulse_count")
    otx_score  = indicators.get("otx_risk_score")
    mal_family = indicators.get("malware_family")
    threat_type = indicators.get("threat_type")

    if vt_mal is not None:
        parts.append(
            f"VirusTotal signale {int(vt_mal)} moteur(s) malveillant(s)"
            + (f" et {int(vt_sus)} suspect(s)" if vt_sus else "")
            + "."
        )

    if abuse is not None:
        r_str = f" ({int(abuse_reports or 0)} signalement(s))" if abuse_reports is not None else ""
        parts.append(f"AbuseIPDB attribue un score de confiance de {abuse}/100{r_str}.")

    if otx_pulses is not None:
        otx_str = f"AlienVault OTX recense {int(otx_pulses)} pulse(s)"
        if otx_score is not None:
            otx_str += f" (score OTX : {otx_score}/100)"
        if mal_family:
            otx_str += f", famille malware : {mal_family}"
        if threat_type:
            otx_str += f", type : {threat_type}"
        parts.append(otx_str + ".")
    elif mal_family:
        parts.append(f"Famille malware identifiée : {mal_family} ({threat_type or 'N/A'}).")

    if age is not None:
        recently = indicators.get("recently_created")
        if recently:
            parts.append(f"Le domaine a été créé il y a seulement {int(age)} jours — signal de phishing/typosquatting.")
        else:
            parts.append(f"Le domaine est enregistré depuis {int(age)} jours.")

    if ports is not None:
        parts.append(f"{int(ports)} port(s) ouvert(s) détecté(s) sur cette cible.")

    divergence_note = ml_ctx.get("divergence_note")
    if divergence_note:
        parts.append(divergence_note)

    return " ".join(parts) if parts else "Données OSINT insuffisantes pour une investigation détaillée."


def _mock_evaluer(risk_score: float, risk_level: str, ml_ctx: dict) -> str:
    missing = ml_ctx.get("missing_features", [])
    confidence = "élevée" if len(missing) <= 1 else "modérée" if len(missing) <= 3 else "limitée"
    FEAT_FR = {
        "vt_malicious": "moteurs VT malveillants", "vt_suspicious": "moteurs VT suspects",
        "domain_age_days": "âge du domaine", "ports_open_count": "ports ouverts",
        "abuse_score": "score AbuseIPDB", "abuse_reports": "signalements AbuseIPDB",
    }
    missing_fr = [FEAT_FR.get(f, f) for f in missing]
    if missing_fr:
        return (
            f"Confiance de l'analyse : {confidence} — "
            f"{len(missing)} indicateur(s) indisponible(s) : {', '.join(missing_fr)}. "
            f"Le modèle a géré ces absences nativement, mais leur présence aurait affiné l'évaluation."
        )
    return (
        f"Confiance de l'analyse : {confidence} — tous les indicateurs clés étaient disponibles. "
        f"L'évaluation est considérée comme complète."
    )


def _mock_prioriser(risk_level: str, indicators: dict) -> str:
    kev = indicators.get("has_known_exploited_vulnerability")
    if risk_level == "CRITICAL" or kev:
        return (
            "Escalade immédiate requise vers l'équipe sécurité — tout système ayant communiqué "
            "avec cette cible doit être considéré comme potentiellement compromis. "
            "Les données clients, accès internes et flux financiers sont les actifs prioritairement exposés."
        )
    elif risk_level == "HIGH":
        return (
            "Escalade sous 24 heures — examiner les équipements connectés à Internet "
            "et les postes ayant accès aux systèmes critiques de la PME."
        )
    elif risk_level == "MEDIUM":
        return (
            "Traitement dans la semaine — aucune interruption de service requise, "
            "mais surveiller les systèmes exposés en priorité."
        )
    else:
        return (
            "Priorité faible — aucun actif de la PME n'est exposé à un risque immédiat."
        )


def _mock_remedier(indicators: dict, risk_level: str) -> list:
    steps = []
    vt    = indicators.get("vt_malicious") or 0
    kev   = indicators.get("has_known_exploited_vulnerability")
    abuse = indicators.get("abuse_score") or 0
    n = 1

    if kev:
        steps.append({
            "step": f"{n}. Récupérer l'identifiant CVE dans le catalogue CISA KEV et appliquer le correctif du vendeur ou isoler le système affecté.",
            "tool_or_method": "Catalogue CISA KEV — https://www.cisa.gov/known-exploited-vulnerabilities-catalog",
        })
        n += 1
    if vt >= 5 or abuse >= 75:
        steps.append({
            "step": f"{n}. Ajouter la règle de blocage sur le pare-feu périmétrique (DROP/REJECT) et configurer le DNS blackhole pour le domaine associé.",
            "tool_or_method": "iptables / nftables / DNS RPZ (Response Policy Zone)",
        })
        n += 1
    if risk_level in ("HIGH", "CRITICAL"):
        steps.append({
            "step": f"{n}. Extraire les connexions vers cette cible sur les 30 derniers jours depuis les logs réseau et EDR.",
            "tool_or_method": "SIEM / EDR (ex : Wazuh, Splunk, Elastic Security)",
        })
        n += 1
    steps.append({
        "step": f"{n}. Documenter les conclusions et mettre à jour la base de threat intelligence interne.",
        "tool_or_method": "Plateforme TI interne ou système de ticketing",
    })
    return steps


def _mock_verifier(risk_level: str, indicators: dict) -> str:
    vt = indicators.get("vt_malicious") or 0
    if risk_level in ("CRITICAL", "HIGH") or vt >= 5:
        return (
            "Sous 48h : confirmer l'absence de trafic vers cette cible dans les logs pare-feu "
            "et vérifier que la règle de blocage est active (test de connectivité depuis un équipement interne). "
            "Re-interroger VirusTotal et AbuseIPDB à J+7 pour mesurer l'évolution du score."
        )
    elif risk_level == "MEDIUM":
        return (
            "À J+7 : vérifier l'absence de nouvelles connexions vers cette cible dans les logs réseau. "
            "Si aucune activité suspecte n'est détectée, reclasser en LOW et conserver en liste de surveillance."
        )
    else:
        return (
            "Réévaluer à J+30 si de nouvelles détections apparaissent dans VT, AbuseIPDB ou les sources internes."
        )


def _mock_summary_detail(indicators: dict, risk_level: str) -> str:
    parts = []
    vt = indicators.get("vt_malicious")
    abuse = indicators.get("abuse_score")
    kev = indicators.get("has_known_exploited_vulnerability")
    cvss = indicators.get("max_cvss")
    recently = indicators.get("recently_created")
    otx_pulses = indicators.get("otx_pulse_count")
    otx_score  = indicators.get("otx_risk_score")
    mal_family = indicators.get("malware_family")

    if kev is True:
        parts.append("Une vulnérabilité exploitée connue (CISA KEV) a été confirmée.")
    if cvss is not None and cvss >= 9.0:
        parts.append(f"Un score CVSS critique de {cvss} a été observé.")
    if vt is not None and vt >= 5:
        parts.append(f"{int(vt)} moteurs antivirus ont signalé cette cible comme malveillante.")
    elif vt is not None and vt >= 1:
        parts.append(f"{int(vt)} moteur(s) antivirus ont signalé cette cible.")
    if abuse is not None and abuse >= 50:
        parts.append(f"Le score de confiance AbuseIPDB de {abuse}/100 indique une activité d'abus significative.")
    elif abuse is not None and abuse >= 25:
        parts.append(f"AbuseIPDB signale un score de {abuse}/100.")
    if otx_pulses is not None and otx_pulses >= 3:
        parts.append(f"AlienVault OTX : {int(otx_pulses)} pulse(s) de threat intelligence détectés (score OTX : {otx_score or 'N/A'}/100).")
    if mal_family:
        parts.append(f"Famille malware identifiée : {mal_family}.")
    if recently is True:
        parts.append("Le domaine a été créé récemment, ce qui est un indicateur courant de phishing.")
    if not parts:
        parts.append("Aucun signal de menace critique n'a été détecté dans les données disponibles.")
    return " ".join(parts)


def _build_mock_findings(indicators: dict) -> list[str]:
    findings = []
    mappings = [
        ("vt_malicious",    lambda v: f"VirusTotal : {int(v)} moteur(s) ont détecté cette cible comme malveillante"),
        ("vt_suspicious",   lambda v: f"VirusTotal : {int(v)} moteur(s) suspects"),
        ("abuse_score",     lambda v: f"Score de confiance AbuseIPDB : {v}/100"),
        ("abuse_reports",   lambda v: f"Nombre total de signalements AbuseIPDB : {int(v)}"),
        ("otx_pulse_count", lambda v: f"AlienVault OTX : {int(v)} pulse(s) de threat intelligence"),
        ("otx_risk_score",  lambda v: f"Score de risque OTX : {v}/100"),
        ("malware_family",  lambda v: f"Famille malware identifiée : {v}"),
        ("threat_type",     lambda v: f"Type de menace OTX : {v}"),
        ("ports_open",      lambda v: f"Ports ouverts détectés : {v}"),
        ("vulnerability_count", lambda v: f"Nombre total de vulnérabilités CVE : {int(v)}"),
        ("max_cvss",        lambda v: f"Score CVSS maximum : {v}"),
        ("kev_count",       lambda v: f"Entrées CISA KEV : {int(v)}"),
        ("has_known_exploited_vulnerability", lambda v: "Vulnérabilité exploitée connue confirmée (CISA KEV)" if v else None),
        ("recently_created", lambda v: "Domaine récemment enregistré (< 30 jours)" if v else None),
        ("is_tor",          lambda v: "Nœud TOR détecté" if v else None),
    ]
    for key, fmt in mappings:
        val = indicators.get(key)
        if val is not None:
            result = fmt(val)
            if result:
                findings.append(result)
    if not findings:
        findings.append("Aucun indicateur de menace spécifique n'était disponible pour l'analyse.")
    return findings


def _build_mock_recommendations(indicators: dict, risk_level: str) -> list[dict]:
    recs = []

    kev   = indicators.get("has_known_exploited_vulnerability")
    cvss  = indicators.get("max_cvss")
    ports = indicators.get("ports_open_count")
    if ports is None:
        raw_ports = indicators.get("ports_open")
        if isinstance(raw_ports, list):
            ports = float(len(raw_ports))
        elif isinstance(raw_ports, (int, float)):
            ports = float(raw_ports)
    vt    = indicators.get("vt_malicious")
    abuse = indicators.get("abuse_score")
    recent = indicators.get("recently_created")

    if kev is True:
        recs.append({
            "action": "Corriger immédiatement ou isoler le système affecté par la vulnérabilité exploitée référencée dans le catalogue CISA KEV.",
            "priority": "URGENT",
            "reason": "has_known_exploited_vulnerability est vrai — l'exploitation active de cette vulnérabilité a été confirmée par la CISA.",
        })

    if cvss is not None and cvss >= 9.0:
        priority = "URGENT" if kev else "HIGH"
        recs.append({
            "action": "Appliquer le correctif du vendeur pour la vulnérabilité critique identifiée, ou isoler le système affecté.",
            "priority": priority,
            "reason": f"Score CVSS de {cvss} — vulnérabilité critique pouvant permettre une compromission totale (cf. phase investiguer).",
        })

    if vt is not None and vt >= 5:
        recs.append({
            "action": "Décider le blocage de cette cible sur le périmètre réseau de la PME.",
            "priority": "HIGH",
            "reason": "Consensus multi-moteurs VirusTotal confirmant une activité malveillante (cf. phase investiguer).",
        })
    elif vt is not None and 1 <= vt < 5:
        recs.append({
            "action": "Lancer une investigation interne sur les communications avec cette cible.",
            "priority": "MEDIUM",
            "reason": "Signalement VirusTotal partiel — insuffisant pour un blocage immédiat, justifie une vérification (cf. phase investiguer).",
        })

    if abuse is not None and abuse >= 75:
        if not any(r["action"].startswith("Décider le blocage") for r in recs):
            recs.append({
                "action": "Décider le blocage de cette cible sur le périmètre réseau de la PME.",
                "priority": "HIGH",
                "reason": "Historique d'abus significatif confirmé par AbuseIPDB (cf. phase investiguer).",
            })
    elif abuse is not None and 25 <= abuse < 75:
        recs.append({
            "action": "Ajouter cette cible à la liste de surveillance active de la PME.",
            "priority": "MEDIUM",
            "reason": "Historique d'abus modéré sur AbuseIPDB — surveillance sans blocage immédiat (cf. phase investiguer).",
        })

    if ports is not None and ports >= 5:
        recs.append({
            "action": "Mandater un audit des services exposés sur cet hôte.",
            "priority": "MEDIUM",
            "reason": "Surface d'attaque étendue détectée (cf. phase investiguer).",
        })

    if recent is True:
        recs.append({
            "action": "Mettre en place un filtrage DNS/web renforcé pour ce domaine et valider sa légitimité.",
            "priority": "MEDIUM",
            "reason": "Domaine récemment enregistré — vecteur courant de phishing (cf. phase investiguer).",
        })

    if not recs and risk_level in ("LOW", "MEDIUM"):
        recs.append({
            "action": "Maintenir cette cible en surveillance via les flux de threat intelligence.",
            "priority": "LOW",
            "reason": "Aucun indicateur critique détecté — surveillance préventive recommandée.",
        })

    # Limiter à 3 actions maximum
    return recs[:3]


def _build_mock_limitations(indicators: dict) -> list[str]:
    limitations = []
    important_keys = {
        "vt_malicious":    "Nombre de moteurs VirusTotal malveillants",
        "abuse_score":     "Score de confiance AbuseIPDB",
        "vulnerability_count": "Nombre total de vulnérabilités CVE",
        "max_cvss":        "Score CVSS maximum",
        "has_known_exploited_vulnerability": "Statut vulnérabilité exploitée (CISA KEV)",
        "ports_open":      "Nombre de ports ouverts",
    }
    for key, label in important_keys.items():
        if indicators.get(key) is None:
            limitations.append(
                f"{label} n'était pas disponible. Cela peut affecter la complétude de l'analyse de risque."
            )
    if not limitations:
        limitations.append("Tous les indicateurs clés étaient disponibles. L'analyse est considérée comme complète.")
    return limitations


# ---------------------------------------------------------------------------
# Implémentation OpenAI (remplaçable facilement)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Implémentation Ollama (LLM local, gratuit, sans clé API)
# ---------------------------------------------------------------------------

class OllamaLLMProvider(LLMProvider):
    """
    Fournisseur LLM utilisant Ollama en local via son API REST native.
    Aucune dépendance externe spécifique : utilise urllib (stdlib Python).
    Ollama doit être lancé localement : https://ollama.com

    Configuration via .env :
        OLLAMA_BASE_URL=http://localhost:11434   (défaut, sans /v1)
        OLLAMA_MODEL=llama3.2                    (défaut)
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
    ):
        import urllib.error
        import urllib.request

        self._model    = model    or os.environ.get("OLLAMA_MODEL",    "llama3.2")
        # Normaliser la base_url : on accepte avec ou sans /v1, on garde la racine
        raw_url        = base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self._base_url = raw_url.rstrip("/").removesuffix("/v1").rstrip("/")
        # Endpoint de l'API chat
        self._chat_url = f"{self._base_url}/api/chat"

        # Prompt allégé spécifique Ollama (évite le timeout sur CPU)
        _ollama_prompt_path = Path(__file__).parent / "prompts" / "security_recommendation_ollama.txt"
        self._system_prompt_override = (
            _ollama_prompt_path.read_text(encoding="utf-8")
            if _ollama_prompt_path.exists() else None
        )
        # Utiliser le user_prompt court pour réduire le contexte total
        self._use_short_prompt = True

        # Vérification rapide que le serveur Ollama est accessible
        health_url = self._base_url + "/"
        try:
            urllib.request.urlopen(health_url, timeout=3)  # noqa: S310
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Ollama n'est pas accessible à l'adresse '{self._base_url}'. "
                f"Assurez-vous qu'Ollama est démarré (commande : ollama serve). "
                f"Erreur : {exc}"
            ) from exc

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        import urllib.request

        # Utiliser le prompt allégé Ollama (évite le timeout CPU)
        effective_system = self._system_prompt_override or system_prompt

        # Tronquer le user_prompt : garder uniquement les données essentielles
        MAX_PROMPT_CHARS = 2000
        if len(user_prompt) > MAX_PROMPT_CHARS:
            user_prompt = (
                user_prompt[:MAX_PROMPT_CHARS]
                + "\n\n[données tronquées]\n\nRéponds maintenant en JSON valide selon le schéma."
            )

        payload = json.dumps({
            "model": self._model,
            "messages": [
                {"role": "system", "content": effective_system},
                {"role": "user",   "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 2500,
                "num_ctx": 4096,
            },
        }).encode("utf-8")

        req = urllib.request.Request(  # noqa: S310
            self._chat_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))

        return body["message"]["content"]


# ---------------------------------------------------------------------------
# Implémentation OpenAI (optionnel, payant)
# ---------------------------------------------------------------------------

class OpenAILLMProvider(LLMProvider):
    """
    Fournisseur LLM utilisant l'API OpenAI.
    Nécessite : pip install openai
    Clé API via variable d'environnement : OPENAI_API_KEY (dans .env)
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Le package 'openai' est requis. Installez-le avec : pip install openai"
            ) from e

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY manquant. Ajoutez-le dans votre fichier .env."
            )
        self._client = OpenAI(api_key=api_key)
        self._model  = model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Implémentation Groq (gratuit, rapide, modèles open-source)
# ---------------------------------------------------------------------------

class GroqLLMProvider(LLMProvider):
    """
    Fournisseur LLM utilisant l'API Groq (gratuit, tier free disponible).
    Compatible OpenAI SDK. Latence ~2-3s.
    Clé API via : GROQ_API_KEY (dans .env)
    Modèle via  : GROQ_MODEL (défaut : llama3-8b-8192)

    Compte gratuit : https://console.groq.com
    """

    def __init__(self, model: str | None = None):
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Le package 'openai' est requis pour GroqLLMProvider. "
                "Installez-le avec : pip install openai"
            ) from e

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY manquant. Ajoutez-le dans votre fichier .env."
            )

        self._model  = model or os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
        self._client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Chargement du prompt système
# ---------------------------------------------------------------------------

def _load_system_prompt() -> str:
    """Charge le prompt système depuis le fichier .txt."""
    if not PROMPT_PATH.exists():
        raise FileNotFoundError(
            f"Fichier de prompt introuvable : {PROMPT_PATH}"
        )
    return PROMPT_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Construction du user prompt
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Factory — sélection du provider via LLM_PROVIDER dans .env
# ---------------------------------------------------------------------------

def create_llm_provider() -> LLMProvider:
    """
    Crée le provider LLM selon la variable d'environnement LLM_PROVIDER.

    Valeurs acceptées :
        mock   → MockLLMProvider   (défaut si absent)
        ollama → OllamaLLMProvider (local, gratuit, aucune clé API)
        openai → OpenAILLMProvider (payant, nécessite OPENAI_API_KEY)

    Comportement en cas d'erreur de configuration :
        - openai sans OPENAI_API_KEY → ValueError explicite
        - ollama sans serveur démarré → ConnectionError explicite
        - valeur inconnue → ValueError explicite
    Aucun fallback silencieux : l'erreur est toujours remontée clairement.
    """
    provider_name = os.environ.get("LLM_PROVIDER", "mock").strip().lower()

    if provider_name == "mock" or provider_name == "":
        logger.info("[LLMFactory] Provider sélectionné : MockLLMProvider")
        return MockLLMProvider()

    if provider_name == "ollama":
        logger.info("[LLMFactory] Provider sélectionné : OllamaLLMProvider")
        return OllamaLLMProvider()

    if provider_name == "openai":
        logger.info("[LLMFactory] Provider sélectionné : OpenAILLMProvider")
        return OpenAILLMProvider()

    if provider_name == "groq":
        logger.info("[LLMFactory] Provider sélectionné : GroqLLMProvider")
        return GroqLLMProvider()

    raise ValueError(
        f"LLM_PROVIDER='{provider_name}' non reconnu. "
        f"Valeurs acceptées : mock, ollama, groq, openai"
    )


def _build_user_prompt(data: dict[str, Any]) -> str:
    """
    Construit le prompt utilisateur à partir des données d'analyse.
    Inclut les prédictions ML, les contributions SHAP et les indicateurs OSINT.
    Les valeurs None sont explicitement signalées comme "NOT AVAILABLE".
    """
    target     = data.get("target",      "unknown")
    t_type     = data.get("target_type", "unknown")
    risk_score = data.get("risk_score",  0.0)
    risk_level = data.get("risk_level",  "LOW")
    risk_label = data.get("risk_label",  0)
    indicators = data.get("indicators",  {})
    ml_context = data.get("ml_context",  {})

    def fmt(val: Any) -> str:
        return "NOT AVAILABLE (treat with caution)" if val is None else str(val)

    lines = [
        "Analyze the following OSINT threat assessment and generate a structured 7-phase security analysis.",
        "",
        "═══════════════════════════════════════════",
        "ML PREDICTION (DO NOT MODIFY THESE VALUES)",
        "═══════════════════════════════════════════",
        f"TARGET:       {target}",
        f"TARGET TYPE:  {t_type}",
        f"RISK SCORE:   {risk_score}  ← DO NOT MODIFY",
        f"RISK LEVEL:   {risk_level}  ← DO NOT MODIFY",
        f"RISK LABEL:   {risk_label}  (0=benign, 1=malicious)  ← DO NOT MODIFY",
        f"ML MODEL:     {ml_context.get('model', 'XGBoost')}",
        "",
    ]

    # Contributions SHAP locales
    shap_contribs = ml_context.get("top_shap_contributions", [])
    if shap_contribs:
        lines += [
            "═══════════════════════════════════════════",
            "SHAP LOCAL EXPLANATIONS (top contributing features for THIS prediction)",
            "═══════════════════════════════════════════",
        ]
        for c in shap_contribs:
            val_str = fmt(c.get("value"))
            shap_str = f"{c.get('shap_value', 0):+.4f}"
            direction = c.get("direction", "")
            lines.append(
                f"  {c.get('feature', '?'):<25} value={val_str:<15} "
                f"SHAP={shap_str}  {direction}"
            )
        lines.append("")

    # Features manquantes
    missing = ml_context.get("missing_features", [])
    if missing:
        lines += [
            f"MISSING FEATURES (NaN → NOT AVAILABLE in model): {', '.join(missing)}",
            "",
        ]

    # Indicateurs OSINT
    lines += [
        "═══════════════════════════════════════════",
        "OSINT INDICATORS",
        "═══════════════════════════════════════════",
    ]

    indicator_labels = {
        "vt_malicious":                   "VirusTotal malicious engines",
        "vt_suspicious":                  "VirusTotal suspicious engines",
        "abuse_score":                    "AbuseIPDB confidence score (/100)",
        "abuse_reports":                  "AbuseIPDB total reports",
        "ports_open_count":               "Open ports (count)",
        "ports_open":                     "Open ports (raw list)",
        "domain_age_days":                "Domain age (days)",
        "recently_created":               "Recently registered (<30 days)",
        "registrar":                      "Domain registrar",
        "country":                        "Country",
        "isp":                            "ISP / Organization",
        "vulnerability_count":            "Total vulnerabilities",
        "max_cvss":                       "Maximum CVSS score",
        "has_known_exploited_vulnerability": "Known exploited vuln (CISA KEV)",
        "malware_family":                 "Malware family (TI source)",
        "threat_type":                    "Threat type (TI source)",
    }

    for key, label in indicator_labels.items():
        val = indicators.get(key)
        lines.append(f"  {label:<45} {fmt(val)}")

    lines += [
        "",
        "═══════════════════════════════════════════",
        "REMINDERS",
        "═══════════════════════════════════════════",
        "- Return ONLY a valid JSON object. No text outside the JSON.",
        f"- risk_score in output MUST be exactly: {risk_score}",
        f"- risk_level in output MUST be exactly: {risk_level}",
        f"- risk_label in output MUST be exactly: {risk_label}",
        "- Do NOT invent any CVE, vulnerability, malware family, or threat actor.",
        "- None / NOT AVAILABLE = information unavailable, NOT absence of threat.",
        "- Use SHAP contributions to explain the ML prediction — do not override it.",
    ]

    return "\n".join(lines)


def _build_user_prompt_short(data: dict[str, Any]) -> str:
    """
    Version allégée du user prompt pour les providers locaux lents (Ollama/CPU).
    Supprime la section 'Full input data JSON' redondante et les indicateurs NOT AVAILABLE.
    """
    target     = data.get("target",      "unknown")
    t_type     = data.get("target_type", "unknown")
    risk_score = round(float(data.get("risk_score", 0.0)), 4)
    risk_level = data.get("risk_level",  "LOW")
    risk_label = int(data.get("risk_label", 0))
    indicators = data.get("indicators",  {})
    ml_context = data.get("ml_context",  {})

    lines = [
        f"TARGET: {target} | TYPE: {t_type}",
        f"FINAL RISK LEVEL: {risk_level} (THIS is the decision — use it everywhere)",
        f"RISK_SCORE: {risk_score} | LABEL: {risk_label}",
        "",
    ]

    # Divergence ML vs OSINT
    divergence     = ml_context.get("divergence", False)
    ml_level       = ml_context.get("ml_level") or ml_context.get("model", "")
    osint_level    = ml_context.get("osint_level", "")
    div_note       = ml_context.get("divergence_note", "")
    ml_features_note = ml_context.get("ml_features_note", "")

    if divergence and osint_level:
        lines += [
            f"DIVERGENCE DETECTED: ML model says {ml_level} | OSINT sources say {osint_level}",
            f"REASON: {div_note}" if div_note else "",
            f"ML NOTE: {ml_features_note}" if ml_features_note else "",
            "",
        ]
    elif osint_level:
        lines.append(f"ML and OSINT agree: {osint_level}")
        lines.append("")

    lines.append("OSINT INDICATORS (only available values):")

    indicator_labels = {
        "vt_malicious":    "VT malicious engines",
        "vt_suspicious":   "VT suspicious engines",
        "abuse_score":     "AbuseIPDB score /100",
        "abuse_reports":   "AbuseIPDB reports",
        "ports_open_count":"Open ports",
        "domain_age_days": "Domain age (days)",
        "recently_created":"Recently created",
        "country":         "Country",
        "isp":             "ISP/Organization",
        "vulnerability_count": "Vulnerabilities",
        "max_cvss":        "Max CVSS",
        "has_known_exploited_vulnerability": "KEV exploited",
        "malware_family":  "Malware family",
        "threat_type":     "Threat type",
    }
    for key, label in indicator_labels.items():
        val = indicators.get(key)
        if val is not None:
            lines.append(f"  {label}: {val}")

    # SHAP si disponible
    shap_contribs = ml_context.get("top_shap_contributions", [])
    if shap_contribs:
        lines.append("\nTop SHAP contributions:")
        for c in shap_contribs[:5]:
            lines.append(f"  {c.get('feature','?')}: {c.get('shap_value',0):+.3f} ({c.get('direction','')})")

    lines += [
        "",
        f"OUTPUT RULES: risk_score={risk_score} (decimal), risk_level={risk_level}, risk_label={risk_label} (integer). Copy exactly.",
        "Respond ONLY with valid JSON.",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Validation de la réponse LLM
# ---------------------------------------------------------------------------

class LLMResponseValidationError(Exception):
    """Levée si la réponse LLM ne satisfait pas le schéma attendu."""
    pass


def _validate_response(response: dict, original_data: dict[str, Any]) -> None:
    """
    Valide la réponse structurée du LLM.
    Lève LLMResponseValidationError si la réponse est non conforme.

    Schéma attendu (nouveau format 7-phases) :
      - summary, risk_level, risk_score, key_findings  → obligatoires à la racine
      - analysis_phases.recommander                    → liste de recommandations
        (rétrocompatibilité : accepte aussi "recommendations" à la racine)
    """
    required_root = ["summary", "risk_level", "risk_score", "key_findings"]
    for field in required_root:
        if field not in response:
            raise LLMResponseValidationError(f"Champ requis manquant : '{field}'")

    # Validation user_explanation — optionnel mais validé s'il est présent
    # (tolérance : ne pas faire échouer les réponses anciennes qui n'ont pas ce champ)
    user_expl = response.get("user_explanation")
    if user_expl is not None:
        if not isinstance(user_expl, str):
            raise LLMResponseValidationError(
                "'user_explanation' doit être une chaîne de caractères."
            )
        if len(user_expl.strip()) == 0:
            raise LLMResponseValidationError(
                "'user_explanation' ne peut pas être une chaîne vide."
            )
        if len(user_expl) > 2000:
            raise LLMResponseValidationError(
                f"'user_explanation' trop long ({len(user_expl)} chars). Maximum : 2000."
            )

    # Vérification de l'intégrité du risk_score (inviolable)
    original_score = original_data.get("risk_score")
    if original_score is not None:
        # Ollama peut retourner risk_score comme string — normaliser en float
        try:
            response["risk_score"] = float(response["risk_score"])
        except (TypeError, ValueError):
            raise LLMResponseValidationError(
                f"risk_score non numérique dans la réponse LLM : '{response['risk_score']}'"
            )
        if abs(response["risk_score"] - original_score) > 1e-4:
            raise LLMResponseValidationError(
                f"risk_score modifié par le LLM : attendu {original_score}, reçu {response['risk_score']}"
            )

    # Vérification de l'intégrité du risk_level (inviolable)
    original_level = original_data.get("risk_level", "").upper()
    if response["risk_level"].upper() != original_level:
        raise LLMResponseValidationError(
            f"risk_level modifié par le LLM : attendu '{original_level}', reçu '{response['risk_level']}'"
        )

    # Vérification de l'intégrité du risk_label si présent (inviolable)
    if "risk_label" in response and "risk_label" in original_data:
        # Normaliser en int (Ollama peut retourner un string)
        try:
            response["risk_label"] = int(response["risk_label"])
        except (TypeError, ValueError):
            pass  # si non convertible, on laisse la comparaison échouer naturellement
        if response["risk_label"] != original_data["risk_label"]:
            raise LLMResponseValidationError(
                f"risk_label modifié par le LLM : attendu {original_data['risk_label']}, "
                f"reçu {response['risk_label']}"
            )

    # Résoudre les recommandations : analysis_phases.recommander (prioritaire)
    # ou fallback sur recommendations[] à la racine (rétrocompatibilité)
    phases = response.get("analysis_phases", {})
    recs_from_phases = phases.get("recommander") if isinstance(phases, dict) else None
    recs_from_root   = response.get("recommendations")

    if recs_from_phases is not None:
        recs = recs_from_phases
    elif recs_from_root is not None:
        recs = recs_from_root
    else:
        # Aucune recommandation si risk_level LOW ou UNKNOWN — accepté
        if original_data.get("risk_level", "").upper() in ("LOW", "UNKNOWN"):
            recs = []
        else:
            raise LLMResponseValidationError(
                "Recommandations manquantes : ni 'analysis_phases.recommander' "
                "ni 'recommendations' trouvés dans la réponse LLM."
            )

    if not isinstance(recs, list):
        raise LLMResponseValidationError("Les recommandations doivent être une liste.")

    for i, rec in enumerate(recs):
        if not isinstance(rec, dict):
            continue
        for subfield in ("action", "priority"):
            if subfield not in rec:
                raise LLMResponseValidationError(
                    f"Recommandation [{i}] : champ '{subfield}' manquant."
                )
        priority = rec.get("priority", "").upper()
        # Accepter CRITICAL comme alias de URGENT (llama3.2:1b utilise parfois CRITICAL)
        if priority == "CRITICAL":
            rec["priority"] = "URGENT"
            priority = "URGENT"
        if priority and priority not in VALID_PRIORITIES:
            raise LLMResponseValidationError(
                f"Recommandation [{i}] : priorité invalide '{priority}'. "
                f"Valeurs acceptées : {VALID_PRIORITIES}"
            )

    # key_findings doit être une liste non vide
    if not isinstance(response["key_findings"], list) or len(response["key_findings"]) == 0:
        raise LLMResponseValidationError("'key_findings' doit être une liste non vide.")


# ---------------------------------------------------------------------------
# Moteur principal
# ---------------------------------------------------------------------------

class LLMRecommendationEngine:
    """
    Moteur de recommandations de sécurité basé sur LLM.

    Usage :
        engine = LLMRecommendationEngine(provider=MockLLMProvider())
        result = engine.generate_recommendation(threat_data)
    """

    def __init__(self, provider: LLMProvider | None = None):
        """
        provider : instance de LLMProvider.
                   Si None, utilise MockLLMProvider par défaut.
        """
        self._provider      = provider or MockLLMProvider()
        self._system_prompt = _load_system_prompt()

    def generate_recommendation(self, data: dict[str, Any]) -> dict[str, Any]:
        """
        Génère une recommandation de sécurité structurée.

        Args:
            data: Dictionnaire contenant target, target_type, risk_score,
                  risk_level et indicators. Les valeurs None sont acceptées.

        Returns:
            Dictionnaire JSON structuré conforme au schéma de sortie.
            En cas d'erreur, retourne un rapport d'erreur contrôlé.
        """
        # Validation minimale de l'entrée
        if "risk_score" not in data or "risk_level" not in data:
            return self._error_response(
                data,
                "Données d'entrée invalides : 'risk_score' et 'risk_level' sont requis.",
            )

        risk_level = str(data.get("risk_level", "")).upper()
        if risk_level not in VALID_RISK_LEVELS:
            return self._error_response(
                data,
                f"risk_level '{data.get('risk_level')}' non reconnu. Valeurs valides : {VALID_RISK_LEVELS}",
            )

        user_prompt = (
            _build_user_prompt_short(data)
            if getattr(self._provider, "_use_short_prompt", False)
            else _build_user_prompt(data)
        )

        # Appel LLM
        try:
            raw_response = self._provider.generate(self._system_prompt, user_prompt)
        except Exception as exc:
            logger.error("Erreur lors de l'appel LLM : %s", exc, exc_info=True)
            return self._error_response(data, f"Erreur LLM : {exc}")

        # Parsing JSON — nettoyer le markdown si Ollama entoure sa réponse de ```json ... ```
        try:
            raw_clean = raw_response.strip()
            if raw_clean.startswith("```"):
                parts = raw_clean.split("```")
                raw_clean = parts[1] if len(parts) >= 2 else raw_clean
                raw_clean = raw_clean.lstrip("json").strip()

            # Tentative 1 : parsing direct
            try:
                parsed = json.loads(raw_clean)
            except json.JSONDecodeError:
                # Tentative 2 : réparer JSON tronqué
                # Trouver la dernière virgule ou accolade/crochet valide et fermer proprement
                repaired = raw_clean.rstrip().rstrip(",")
                # Compter les structures ouvertes non fermées
                depth_brace   = repaired.count("{") - repaired.count("}")
                depth_bracket = repaired.count("[") - repaired.count("]")
                # Fermer dans l'ordre inverse : d'abord les crochets puis les accolades
                repaired += "]" * max(0, depth_bracket) + "}" * max(0, depth_brace)
                parsed = json.loads(repaired)

        except json.JSONDecodeError as exc:
            logger.error("Réponse LLM non JSON : %s", raw_response[:200])
            return self._error_response(data, f"Réponse LLM invalide (JSON malformé) : {exc}")

        # Validation du schéma
        try:
            _validate_response(parsed, data)
        except LLMResponseValidationError as exc:
            logger.warning("Validation échouée : %s", exc)
            return self._error_response(data, f"Validation de la réponse LLM échouée : {exc}")

        # Normalisation des priorités en majuscules + alias CRITICAL→URGENT
        _priority_alias = {"CRITICAL": "URGENT"}
        for rec in parsed.get("recommendations", []):
            p = rec.get("priority", "").upper()
            rec["priority"] = _priority_alias.get(p, p)
        phases = parsed.get("analysis_phases", {})
        if isinstance(phases, dict):
            for rec in phases.get("recommander", []):
                if isinstance(rec, dict):
                    p = rec.get("priority", "").upper()
                    rec["priority"] = _priority_alias.get(p, p)
        parsed["risk_level"] = parsed["risk_level"].upper()

        logger.info(
            "Recommandation générée pour %s (%s) — risk_level=%s risk_score=%s",
            data.get("target"), data.get("target_type"),
            parsed["risk_level"], parsed["risk_score"],
        )

        return parsed

    @staticmethod
    def _error_response(data: dict[str, Any], message: str) -> dict[str, Any]:
        """
        Retourne une réponse d'erreur contrôlée qui préserve
        les valeurs originales de risk_score et risk_level.
        """
        logger.error("LLM Recommendation Engine error: %s", message)
        return {
            "error":           True,
            "error_message":   message,
            "summary":         "Une erreur s'est produite lors de la génération de la recommandation.",
            "risk_level":      str(data.get("risk_level", "UNKNOWN")).upper(),
            "risk_score":      data.get("risk_score", 0.0),
            "key_findings":    [],
            "recommendations": [],
            "limitations":     [
                f"Analyse automatique indisponible : {message}",
                "Les données originales de risque sont préservées et non modifiées.",
            ],
        }
