"""
backend/ai/ip_model.py
======================
Module d'inférence du modèle ML spécialisé IP.

Ce modèle est INDEPENDANT du pipeline OSINT principal (ml_bridge.py).
Il utilise uniquement des features comportementales locales — sans VT, AbuseIPDB,
OTX ni Shodan — pour éviter tout leakage entre le score ML et les scores OSINT.

Modèle : XGBoost Config-A, seuil=0.50
Fichier : data/models/ip_best_model_tuned.joblib

Features utilisées :
  ip_version          : int (4 ou 6)
  has_reverse_dns     : int 0|1 (lookup PTR)
  reverse_dns_pattern : str (9 catégories)
  asn_type            : str (5 catégories)
  is_cloud_provider   : int 0|1

Résultats holdout finaux :
  AUC-ROC          : 0.857
  Recall malveillant: 0.912
  Recall bénin      : 0.517
  Balanced Accuracy : 0.715
  Limite documentée : les IP bénignes inconnues (asn_type=unknown, no_rdns)
                      sont structurellement similaires aux C2 Feodo avec ces features.

Scores VT/AbuseIPDB/OTX : utilisés séparément par la plateforme pour contextualiser
le score ML — ne doivent PAS entrer dans ce modèle.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ── Chemin du modèle ──────────────────────────────────────────────────────
_MODEL_DIR  = Path(__file__).resolve().parent.parent.parent / "data" / "models"
_MODEL_PATH = _MODEL_DIR / "ip_best_model_tuned.joblib"

# Cache module-level pour éviter de recharger le modèle à chaque appel
_model_cache: Optional[Dict] = None

# ── Constantes de classification ──────────────────────────────────────────
CLOUD_ASNS = {
    16509, 14618,        # AWS
    15169, 396982,       # Google / GCP
    8075, 3598, 8068,    # Microsoft / Azure
    13335, 209242,       # Cloudflare
    20940, 16625,        # Akamai
    54113,               # Fastly
    16276,               # OVH
    24940,               # Hetzner
    14061,               # DigitalOcean
    63949,               # Linode
    20473,               # Vultr
}

PTR_PATTERNS = [
    (re.compile(r"amazonaws|\.aws\.|ec2-", re.I),               "cloud_aws"),
    (re.compile(r"googleusercontent|\.gcp\.|compute\.internal", re.I), "cloud_gcp"),
    (re.compile(r"\.azure\.|microsoft\.com|\.msn\.com", re.I),  "cloud_azure"),
    (re.compile(r"cloudflare", re.I),                           "cloud_cf"),
    (re.compile(r"akamai|akam\.net|akamaiedge", re.I),          "cloud_akamai"),
    (re.compile(r"fastly", re.I),                               "cloud_fastly"),
    (re.compile(r"ovh\.|hetzner|digitalocean|linode|vultr", re.I), "hosting"),
    (re.compile(r"static|fixed|dedicated|\.server\.|vps", re.I), "hosting"),
    (re.compile(r"dsl|cable|adsl|ftth|fiber|broadband|residential|\.home\.|cpe|dynamic", re.I), "isp_residential"),
    (re.compile(r"edu\.|university|univ\.|\.ac\.", re.I),       "edu"),
    (re.compile(r"\b\d{1,3}[.\-]\d{1,3}[.\-]\d{1,3}[.\-]\d{1,3}\b"), "generic_ip_in_ptr"),
]

ASN_TYPE_RULES = [
    (re.compile(r"amazon|aws|google|microsoft|azure|cloudflare|akamai|fastly|"
                r"digitalocean|linode|vultr|hetzner|ovh|scaleway|gandi", re.I), "cloud_hosting"),
    (re.compile(r"university|univ\b|college|school\b|edu\b|research|cnrs|inria|cern", re.I), "edu"),
    (re.compile(r"government|gouv\.|gov\b", re.I), "gov"),
    (re.compile(r"telecom|telekom|t-mobile|at&t|verizon|comcast|orange\b|sfr\b|"
                r"bouygues|vodafone|deutsche telekom|ntt\b|kddi|telia|swisscom|"
                r"proximus|bt group|charter|cox\b|rogers|bell\b", re.I), "isp_tier1"),
    (re.compile(r"\bisp\b|internet service|broadband|cable\b|fiber\b", re.I), "isp"),
]


def _load_model() -> Optional[Dict]:
    """Charge le modèle depuis le fichier joblib (avec cache module-level)."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    try:
        import joblib
        if not _MODEL_PATH.exists():
            logger.error("[IP Model] Fichier modèle introuvable : %s", _MODEL_PATH)
            return None
        _model_cache = joblib.load(_MODEL_PATH)
        logger.info("[IP Model] Modèle chargé : %s  seuil=%.2f",
                    _MODEL_PATH, _model_cache.get("threshold", 0.5))
        return _model_cache
    except Exception as exc:
        logger.error("[IP Model] Erreur chargement : %s", exc)
        return None


def _get_ip_version(ip: str) -> int:
    """Retourne 4 ou 6."""
    try:
        return ipaddress.ip_address(ip).version
    except ValueError:
        return 4


def _get_rdns(ip: str, timeout: float = 2.0) -> Optional[str]:
    """Lookup PTR. Retourne le hostname ou None."""
    try:
        socket.setdefaulttimeout(timeout)
        return socket.gethostbyaddr(ip)[0]
    except Exception:
        return None


def _classify_ptr(ptr: Optional[str]) -> str:
    if not ptr:
        return "none"
    for pat, lbl in PTR_PATTERNS:
        if pat.search(ptr):
            return lbl
    return "generic"


def _classify_asn_type(asn_desc: Optional[str], asn_num: Optional[int]) -> str:
    if asn_num and int(asn_num) in CLOUD_ASNS:
        return "cloud_hosting"
    for pat, lbl in ASN_TYPE_RULES:
        if pat.search(asn_desc or ""):
            return lbl
    return "unknown"


def extract_ip_features(ip: str) -> Dict[str, Any]:
    """
    Extrait les 5 features comportementales pour une IP.
    Effectue un lookup PTR (timeout 2s) et un lookup GeoLite2 si disponible.

    Returns dict avec les 5 features + métadonnées (asn, country, ptr).
    """
    import pandas as pd

    ip_version = _get_ip_version(ip)
    ptr        = _get_rdns(ip)
    has_rdns   = int(ptr is not None)
    rdns_pat   = _classify_ptr(ptr)

    # GeoLite2 — optionnel, retourne None documenté si le fichier est absent ou si
    # l'IP n'est pas dans la base (ex : IP privée, IP réservée, entrée manquante).
    asn = None; asn_desc = None; country = None
    mmdb_asn     = _MODEL_DIR.parent / "raw" / "maxmind" / "GeoLite2-ASN.mmdb"
    mmdb_country = _MODEL_DIR.parent / "raw" / "maxmind" / "GeoLite2-Country.mmdb"

    if mmdb_asn.exists():
        try:
            import geoip2.database
            import geoip2.errors
            with geoip2.database.Reader(str(mmdb_asn)) as r:
                res      = r.asn(ip)
                asn      = res.autonomous_system_number
                asn_desc = res.autonomous_system_organization
        except ImportError:
            logger.debug("[IP Model] geoip2 non installé — asn=None pour %s", ip)
        except Exception as exc:
            # AddressNotFoundError, InvalidDatabaseError, etc.
            # Fallback documenté : asn=None → is_cloud_provider=0, asn_type='unknown'
            logger.debug("[IP Model] GeoIP2 ASN lookup échoué pour %s : %s", ip, exc)

    if mmdb_country.exists():
        try:
            import geoip2.database
            with geoip2.database.Reader(str(mmdb_country)) as r:
                country = r.country(ip).country.iso_code
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("[IP Model] GeoIP2 Country lookup échoué pour %s : %s", ip, exc)

    asn_type   = _classify_asn_type(asn_desc, asn)
    is_cloud   = int(bool(asn and int(asn) in CLOUD_ASNS))

    return {
        # Features ML (les 5 utilisées par le modèle)
        "ip_version"          : ip_version,
        "has_reverse_dns"     : has_rdns,
        "reverse_dns_pattern" : rdns_pat,
        "asn_type"            : asn_type,
        "is_cloud_provider"   : is_cloud,
        # Métadonnées contextuelles (non utilisées par le modèle)
        "ptr"                 : ptr,
        "asn"                 : asn,
        "asn_description"     : asn_desc,
        "country"             : country,
    }


def predict_ip(ip: str, features: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Prédit le risque d'une IP avec le modèle ML spécialisé.

    Args:
        ip       : adresse IPv4 sous forme de chaîne
        features : dict de features pré-calculées (optionnel).
                   Si None, les features sont calculées automatiquement.

    Returns dict :
        ip_ml_score      : float [0, 1] — probabilité malveillante
        ip_ml_label      : int 0|1
        ip_ml_level      : str "LOW"|"MEDIUM"|"HIGH"|"CRITICAL"
        ip_ml_threshold  : float (seuil utilisé)
        features_used    : dict des 5 features
        ptr              : str|None (PTR résolu)
        asn              : int|None
        asn_description  : str|None
        country          : str|None
        model_available  : bool
        error            : bool
        error_message    : str|None
    """
    import pandas as pd

    model_obj = _load_model()
    if model_obj is None:
        return {
            "ip_ml_score"     : None,
            "ip_ml_label"     : None,
            "ip_ml_level"     : None,
            "ip_ml_threshold" : 0.50,
            "features_used"   : {},
            "model_available" : False,
            "error"           : True,
            "error_message"   : "Modèle IP non disponible.",
        }

    pipeline  = model_obj["pipeline"]
    threshold = model_obj.get("threshold", 0.50)

    # Calcul des features si non fournies
    if features is None:
        try:
            features = extract_ip_features(ip)
        except Exception as exc:
            logger.error("[IP Model] extract_ip_features(%s) : %s", ip, exc)
            return {
                "ip_ml_score"    : None,
                "ip_ml_label"    : None,
                "ip_ml_level"    : None,
                "ip_ml_threshold": threshold,
                "features_used"  : {},
                "model_available": True,
                "error"          : True,
                "error_message"  : f"Extraction features impossible : {exc}",
            }

    ML_FEATURES = ["ip_version","has_reverse_dns","reverse_dns_pattern",
                   "asn_type","is_cloud_provider"]

    try:
        X = pd.DataFrame([{k: features.get(k) for k in ML_FEATURES}])
        proba     = float(pipeline.predict_proba(X)[0, 1])
        label     = int(proba >= threshold)
        level     = (
            "CRITICAL" if proba >= 0.75 else
            "HIGH"     if proba >= 0.50 else
            "MEDIUM"   if proba >= 0.25 else
            "LOW"
        )

        logger.info("[IP Model] ip=%s  proba=%.4f  label=%d  level=%s",
                    ip, proba, label, level)

        return {
            "ip_ml_score"     : proba,
            "ip_ml_label"     : label,
            "ip_ml_level"     : level,
            "ip_ml_threshold" : threshold,
            "features_used"   : {k: features.get(k) for k in ML_FEATURES},
            "ptr"             : features.get("ptr"),
            "asn"             : features.get("asn"),
            "asn_description" : features.get("asn_description"),
            "country"         : features.get("country"),
            "model_available" : True,
            "error"           : False,
            "error_message"   : None,
        }

    except Exception as exc:
        logger.error("[IP Model] predict_ip(%s) : %s", ip, exc, exc_info=True)
        return {
            "ip_ml_score"     : None,
            "ip_ml_label"     : None,
            "ip_ml_level"     : None,
            "ip_ml_threshold" : threshold,
            "features_used"   : {k: features.get(k) for k in ML_FEATURES},
            "model_available" : True,
            "error"           : True,
            "error_message"   : str(exc),
        }


def is_available() -> bool:
    """Vérifie si le modèle IP est disponible."""
    return _MODEL_PATH.exists()
