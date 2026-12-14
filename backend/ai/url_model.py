"""
backend/ai/url_model.py
=======================
Module d'inférence du modèle ML spécialisé URL.

Ce modèle est INDÉPENDANT du pipeline OSINT principal (ml_bridge.py).
Il utilise uniquement des features lexicales calculées depuis la chaîne
de l'URL — sans VT, AbuseIPDB, OTX ni Whois — pour éviter tout leakage.

Modèle      : XGBoost (url_xgboost_final.joblib)
Preprocessor: OneHotEncoder(handle_unknown="ignore") (url_ohe_final.joblib)
Seuil       : 0.525 (déterminé par OOF sur le Train, verrouillé)
Features    : 834 total
  - 19 features numériques lexicales
  - 815 TLD one-hot (handle_unknown="ignore")

Features numériques (19) :
  len_url, len_hostname, len_path, len_query,
  num_dots, num_hyphens, num_digits, ratio_digits,
  entropy_url, entropy_hostname,
  num_subdomains, path_depth, num_params, max_digit_seq,
  has_at, has_ip_in_url, num_special_chars, suspicious_kw_count,
  has_https

Résultats holdout finaux (seuil=0.525) :
  AUC-ROC         : 0.9868
  AP              : 0.9866
  F1              : 0.9402
  Recall phishing : 0.9477
  Recall légitime : 0.9318
  Balanced Accuracy: 0.9397

Note : has_https représente ~60% de l'importance dans ce modèle.
Cette feature est corrélée à la classe légitime dans le dataset Edgephish.
En production, les URLs de phishing utilisent de plus en plus HTTPS —
cette limite est documentée.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse, parse_qs

logger = logging.getLogger(__name__)

# ── Chemins ───────────────────────────────────────────────────────────────────
_MODEL_DIR         = Path(__file__).resolve().parent.parent.parent / "data" / "models" / "url"
_MODEL_PATH        = _MODEL_DIR / "url_xgboost_final.joblib"
_OHE_PATH          = _MODEL_DIR / "url_ohe_final.joblib"

# Seuil verrouillé (déterminé par OOF sur 271 778 URLs du Train)
URL_THRESHOLD: float = 0.525

# ── Features numériques (ordre exact du training) ─────────────────────────────
URL_ML_NUMERIC = [
    "len_url", "len_hostname", "len_path", "len_query",
    "num_dots", "num_hyphens", "num_digits", "ratio_digits",
    "entropy_url", "entropy_hostname",
    "num_subdomains", "path_depth", "num_params", "max_digit_seq",
    "has_at", "has_ip_in_url", "num_special_chars", "suspicious_kw_count",
    "has_https",
]

# Mots-clés suspects — liste fermée identique à domain_model.py
_SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "secure", "security", "update", "verify",
    "verification", "account", "banking", "bank", "paypal", "apple", "google",
    "microsoft", "amazon", "support", "helpdesk", "alert", "confirm", "password",
    "recover", "reset", "unlock", "suspend", "validate", "wallet", "crypto",
    "payment", "invoice", "billing", "free", "offer", "prize", "winner",
    "click", "download", "install", "setup", "redirect", "track", "bit",
]

# Regex IPv4 dans hostname
_RE_IP_HOST   = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$"
)
_RE_DIGIT_SEQ = re.compile(r"\d+")
_NORMAL_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789:/.\\-_?=&#@%+~!"
)

# ── Cache module-level ────────────────────────────────────────────────────────
_model_cache: Optional[Dict] = None


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    freq: Dict[str, int] = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return round(-sum((v / n) * math.log2(v / n) for v in freq.values()), 6)


def _load_model() -> Optional[Dict]:
    """Charge le modèle + OHE (cache module-level)."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    try:
        import joblib
        if not _MODEL_PATH.exists():
            logger.error("[URL Model] Modèle introuvable : %s", _MODEL_PATH)
            return None
        if not _OHE_PATH.exists():
            logger.error("[URL Model] OHE introuvable : %s", _OHE_PATH)
            return None
        model = joblib.load(_MODEL_PATH)
        ohe   = joblib.load(_OHE_PATH)
        _model_cache = {"model": model, "ohe": ohe}
        logger.info("[URL Model] Chargé : %s  seuil=%.3f", _MODEL_PATH, URL_THRESHOLD)
        return _model_cache
    except Exception as exc:
        logger.error("[URL Model] Erreur chargement : %s", exc)
        return None


def is_available() -> bool:
    return _MODEL_PATH.exists() and _OHE_PATH.exists()


def _get_tld(hostname: str) -> str:
    parts = hostname.split(".")
    return parts[-1] if len(parts) >= 2 else "__none__"


def extract_url_features(url: str) -> Dict[str, Any]:
    """
    Extrait les 19 features numériques + le TLD depuis une URL brute.
    Calcul purement lexical — aucun appel réseau, aucune source externe.
    """
    try:
        parsed   = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        path     = parsed.path  or ""
        query    = parsed.query or ""
        scheme   = parsed.scheme or ""
    except Exception:
        return {k: 0 for k in URL_ML_NUMERIC} | {"tld_raw": "__none__"}

    len_url      = len(url)
    len_hostname = len(hostname)
    len_path     = len(path)
    len_query    = len(query)
    num_dots     = url.count(".")
    num_hyphens  = url.count("-")
    num_digits   = sum(c.isdigit() for c in url)
    ratio_digits = round(num_digits / max(len_url, 1), 6)

    ent_url  = _entropy(url)
    ent_host = _entropy(hostname)

    parts          = hostname.split(".")
    is_ip          = bool(_RE_IP_HOST.match(hostname))
    num_subdomains = max(0, len(parts) - 2) if len(parts) >= 2 and not is_ip else 0

    path_depth = len([p for p in path.split("/") if p])
    num_params = len(parse_qs(query))

    seqs         = _RE_DIGIT_SEQ.findall(url)
    max_digit_seq = max((len(s) for s in seqs), default=0)

    has_at        = int("@" in url)
    has_ip_in_url = int(is_ip)
    num_special   = sum(1 for c in url if c not in _NORMAL_CHARS)
    kw_count      = sum(1 for kw in _SUSPICIOUS_KEYWORDS if kw in url.lower())
    has_https     = int(scheme == "https")

    tld_raw = parts[-1] if len(parts) >= 2 else "__none__"

    return {
        "len_url"            : len_url,
        "len_hostname"       : len_hostname,
        "len_path"           : len_path,
        "len_query"          : len_query,
        "num_dots"           : num_dots,
        "num_hyphens"        : num_hyphens,
        "num_digits"         : num_digits,
        "ratio_digits"       : ratio_digits,
        "entropy_url"        : ent_url,
        "entropy_hostname"   : ent_host,
        "num_subdomains"     : num_subdomains,
        "path_depth"         : path_depth,
        "num_params"         : num_params,
        "max_digit_seq"      : max_digit_seq,
        "has_at"             : has_at,
        "has_ip_in_url"      : has_ip_in_url,
        "num_special_chars"  : num_special,
        "suspicious_kw_count": kw_count,
        "has_https"          : has_https,
        "tld_raw"            : tld_raw,
    }


def predict_url(url: str, features: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Prédit le risque d'une URL avec le modèle ML spécialisé.

    Args:
        url      : chaîne URL (ex: "https://login-secure-account.net/paypal")
        features : dict de features pré-calculées (optionnel)

    Returns dict :
        url_ml_score      : float [0, 1] — probabilité phishing
        url_ml_label      : int 0|1
        url_ml_level      : str "LOW"|"MEDIUM"|"HIGH"|"CRITICAL"
        url_ml_threshold  : float (0.525, verrouillé)
        features_used     : dict des 19 features numériques
        tld_used          : str
        model_available   : bool
        error             : bool
        error_message     : str|None
    """
    import numpy as np
    import pandas as pd

    model_obj = _load_model()
    if model_obj is None:
        return {
            "url_ml_score"    : None,
            "url_ml_label"    : None,
            "url_ml_level"    : None,
            "url_ml_threshold": URL_THRESHOLD,
            "features_used"   : {},
            "tld_used"        : None,
            "model_available" : False,
            "error"           : True,
            "error_message"   : "Modèle URL non disponible.",
        }

    model = model_obj["model"]
    ohe   = model_obj["ohe"]

    if features is None:
        try:
            features = extract_url_features(url)
        except Exception as exc:
            logger.error("[URL Model] extract_url_features(%s) : %s", url, exc)
            return {
                "url_ml_score"    : None,
                "url_ml_label"    : None,
                "url_ml_level"    : None,
                "url_ml_threshold": URL_THRESHOLD,
                "features_used"   : {},
                "tld_used"        : None,
                "model_available" : True,
                "error"           : True,
                "error_message"   : f"Extraction features impossible : {exc}",
            }

    tld_raw = features.get("tld_raw", "__none__")

    try:
        # 19 features numériques
        X_num = np.array([[features.get(k, 0) for k in URL_ML_NUMERIC]], dtype=float)

        # TLD one-hot — handle_unknown="ignore" : TLD inconnu → vecteur nul
        tld_enc = ohe.transform([[tld_raw]])

        X = np.hstack([X_num, tld_enc])

        # Vérification dimensions (834 attendues)
        expected = 19 + len(ohe.categories_[0])
        if X.shape[1] != expected:
            raise ValueError(
                f"Dimensions incorrectes : {X.shape[1]} (attendu {expected})"
            )

        proba = float(model.predict_proba(X)[0, 1])
        label = int(proba >= URL_THRESHOLD)
        level = (
            "CRITICAL" if proba >= 0.75 else
            "HIGH"     if proba >= 0.50 else
            "MEDIUM"   if proba >= 0.25 else
            "LOW"
        )

        logger.info(
            "[URL Model] url=%s  proba=%.4f  label=%d  level=%s",
            url[:80], proba, label, level,
        )

        return {
            "url_ml_score"    : proba,
            "url_ml_label"    : label,
            "url_ml_level"    : level,
            "url_ml_threshold": URL_THRESHOLD,
            "features_used"   : {k: features.get(k) for k in URL_ML_NUMERIC},
            "tld_used"        : tld_raw,
            "model_available" : True,
            "error"           : False,
            "error_message"   : None,
        }

    except Exception as exc:
        logger.error("[URL Model] predict_url(%s) : %s", url[:80], exc, exc_info=True)
        return {
            "url_ml_score"    : None,
            "url_ml_label"    : None,
            "url_ml_level"    : None,
            "url_ml_threshold": URL_THRESHOLD,
            "features_used"   : {k: features.get(k) for k in URL_ML_NUMERIC},
            "tld_used"        : tld_raw,
            "model_available" : True,
            "error"           : True,
            "error_message"   : str(exc),
        }
