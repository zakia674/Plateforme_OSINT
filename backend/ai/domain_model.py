"""
backend/ai/domain_model.py
==========================
Module d'inférence du modèle ML spécialisé Domain.

Ce modèle est INDÉPENDANT du pipeline OSINT principal (ml_bridge.py).
Il utilise uniquement des features lexicales calculées depuis la chaîne
du domaine — sans VT, AbuseIPDB, OTX ni Whois — pour éviter tout leakage.

Modèle     : ExtraTrees (domain_model.joblib)
Preprocessor: OneHotEncoder(handle_unknown="ignore") (domain_preprocessor.joblib)
Seuil      : 0.45 (définitivement verrouillé)
Features   : 65 total
  - 13 features numériques lexicales
  - 52 features TLD one-hot (handle_unknown="ignore")

Features numériques :
  len_total, len_hostname, num_dots, num_subdomains, num_hyphens,
  num_digits, entropy_total, entropy_hostname, max_digit_sequence,
  max_subdomain_length, suspicious_keyword_count, has_suspicious_keyword,
  longest_random_like_seq

Résultats holdout finaux (seuil=0.45) :
  AUC-ROC         : 0.9237
  F1              : 0.8569
  Recall malveillant: 0.8381
  Balanced Accuracy : 0.8526
  False Negatives : 730 / 4510

Scores VT/AbuseIPDB/OTX/Whois : utilisés séparément par la plateforme pour
contextualiser le score ML — ne doivent PAS entrer dans ce modèle.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ── Chemins ───────────────────────────────────────────────────────────────
_MODEL_DIR        = Path(__file__).resolve().parent.parent.parent / "data" / "models"
_MODEL_PATH       = _MODEL_DIR / "domain" / "domain_model.joblib"
_PREPROCESSOR_PATH = _MODEL_DIR / "domain" / "domain_preprocessor.joblib"

# Seuil définitivement verrouillé — ne pas modifier
DOMAIN_THRESHOLD: float = 0.45

# ── Features numériques (ordre exact du training) ────────────────────────
DOMAIN_ML_NUMERIC = [
    "len_total",
    "len_hostname",
    "num_dots",
    "num_subdomains",
    "num_hyphens",
    "num_digits",
    "entropy_total",
    "entropy_hostname",
    "max_digit_sequence",
    "max_subdomain_length",
    "suspicious_keyword_count",
    "has_suspicious_keyword",
    "longest_random_like_seq",
]

# Liste de mots-clés suspects (identique à domain_feature_engineering.py)
_SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "secure", "security", "update", "verify",
    "verification", "account", "banking", "bank", "paypal", "apple", "google",
    "microsoft", "amazon", "support", "helpdesk", "alert", "confirm", "password",
    "recover", "reset", "unlock", "suspend", "validate", "wallet", "crypto",
    "payment", "invoice", "billing", "free", "offer", "prize", "winner",
    "click", "download", "install", "setup", "redirect", "track", "bit",
]

# ── Cache module-level ────────────────────────────────────────────────────
_model_cache: Optional[Dict] = None


def _load_model() -> Optional[Dict]:
    """Charge le modèle + preprocessor (cache module-level)."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    try:
        import joblib
        if not _MODEL_PATH.exists():
            logger.error("[Domain Model] Modèle introuvable : %s", _MODEL_PATH)
            return None
        if not _PREPROCESSOR_PATH.exists():
            logger.error("[Domain Model] Preprocessor introuvable : %s", _PREPROCESSOR_PATH)
            return None
        model       = joblib.load(_MODEL_PATH)
        preprocessor = joblib.load(_PREPROCESSOR_PATH)
        _model_cache = {"model": model, "preprocessor": preprocessor}
        logger.info("[Domain Model] Chargé : %s  seuil=%.2f", _MODEL_PATH, DOMAIN_THRESHOLD)
        return _model_cache
    except Exception as exc:
        logger.error("[Domain Model] Erreur chargement : %s", exc)
        return None


def is_available() -> bool:
    """Retourne True si les deux fichiers joblib existent."""
    return _MODEL_PATH.exists() and _PREPROCESSOR_PATH.exists()


# ── Extraction des features lexicales ────────────────────────────────────

def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq: Dict[str, int] = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return round(-sum((v / n) * math.log2(v / n) for v in freq.values()), 4)


def _max_consecutive_run(s: str, char_type: str) -> int:
    pattern = r'\d+' if char_type == 'digit' else r'[a-zA-Z]+'
    runs = re.findall(pattern, s)
    return max((len(r) for r in runs), default=0)


def _looks_random(s: str, min_len: int = 6) -> int:
    """Retourne 1 si une séquence alpha ressemble à une chaîne aléatoire (heuristique)."""
    for run in re.findall(r'[a-zA-Z]+', s.lower()):
        if len(run) >= min_len and _shannon_entropy(run) >= 3.0:
            vowels = sum(c in 'aeiou' for c in run)
            ratio  = vowels / len(run)
            if ratio < 0.2 or ratio > 0.8:
                return 1
    return 0


def extract_domain_features(domain: str) -> Dict[str, Any]:
    """
    Extrait les 13 features numériques + le TLD pour une chaîne domaine.
    Calcul purement lexical — aucun appel réseau, aucune source externe.

    Args:
        domain: chaîne domaine (ex: "example.com", "sub.evil-domain.xyz")

    Returns:
        dict contenant les 13 features numériques + "tld_encoded" (str)
    """
    t      = str(domain).lower().strip()
    parts  = t.split(".")
    tld    = parts[-1] if len(parts) > 1 else ""
    hostname = parts[-2] if len(parts) >= 2 else t
    num_subdomains = max(0, len(parts) - 2)

    keyword_hits = sum(1 for kw in _SUSPICIOUS_KEYWORDS if kw in t)

    features = {
        # 13 features numériques
        "len_total":                len(t),
        "len_hostname":             len(hostname),
        "num_dots":                 t.count("."),
        "num_subdomains":           num_subdomains,
        "num_hyphens":              t.count("-"),
        "num_digits":               sum(c.isdigit() for c in t),
        "entropy_total":            _shannon_entropy(t),
        "entropy_hostname":         _shannon_entropy(hostname),
        "max_digit_sequence":       _max_consecutive_run(t, "digit"),
        "max_subdomain_length":     max((len(p) for p in parts[:-1]), default=0),
        "suspicious_keyword_count": keyword_hits,
        "has_suspicious_keyword":   int(keyword_hits > 0),
        "longest_random_like_seq":  _looks_random(t),
        # Feature catégorielle
        "tld_encoded":              tld,
    }
    return features


def predict_domain(domain: str, features: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Prédit le risque d'un domaine avec le modèle ML spécialisé.

    Args:
        domain  : chaîne domaine (ex: "example.com")
        features: dict de features pré-calculées (optionnel).
                  Si None, les features sont calculées automatiquement.

    Returns dict :
        domain_ml_score      : float [0, 1] — probabilité malveillante
        domain_ml_label      : int 0|1
        domain_ml_level      : str "LOW"|"MEDIUM"|"HIGH"|"CRITICAL"
        domain_ml_threshold  : float (0.45, verrouillé)
        features_used        : dict des 13 features numériques + tld_encoded
        model_available      : bool
        error                : bool
        error_message        : str|None
    """
    import pandas as pd

    model_obj = _load_model()
    if model_obj is None:
        return {
            "domain_ml_score"    : None,
            "domain_ml_label"    : None,
            "domain_ml_level"    : None,
            "domain_ml_threshold": DOMAIN_THRESHOLD,
            "features_used"      : {},
            "model_available"    : False,
            "error"              : True,
            "error_message"      : "Modèle Domain non disponible.",
        }

    model        = model_obj["model"]
    preprocessor = model_obj["preprocessor"]

    # Calcul des features si non fournies
    if features is None:
        try:
            features = extract_domain_features(domain)
        except Exception as exc:
            logger.error("[Domain Model] extract_domain_features(%s) : %s", domain, exc)
            return {
                "domain_ml_score"    : None,
                "domain_ml_label"    : None,
                "domain_ml_level"    : None,
                "domain_ml_threshold": DOMAIN_THRESHOLD,
                "features_used"      : {},
                "model_available"    : True,
                "error"              : True,
                "error_message"      : f"Extraction features impossible : {exc}",
            }

    # Construction du DataFrame dans l'ordre exact
    row = {k: features.get(k) for k in DOMAIN_ML_NUMERIC + ["tld_encoded"]}

    try:
        X_df    = pd.DataFrame([row])
        X_arr   = preprocessor.transform(X_df)

        # Vérification du nombre de features (65 attendues)
        if X_arr.shape[1] != 65:
            raise ValueError(
                f"Nombre de features incorrect après preprocessing : "
                f"{X_arr.shape[1]} (attendu 65)"
            )

        proba = float(model.predict_proba(X_arr)[0, 1])
        label = int(proba >= DOMAIN_THRESHOLD)
        level = (
            "CRITICAL" if proba >= 0.75 else
            "HIGH"     if proba >= 0.50 else
            "MEDIUM"   if proba >= 0.25 else
            "LOW"
        )

        logger.info(
            "[Domain Model] domain=%s  proba=%.4f  label=%d  level=%s",
            domain, proba, label, level
        )

        return {
            "domain_ml_score"    : proba,
            "domain_ml_label"    : label,
            "domain_ml_level"    : level,
            "domain_ml_threshold": DOMAIN_THRESHOLD,
            "features_used"      : {k: features.get(k) for k in DOMAIN_ML_NUMERIC},
            "tld_used"           : features.get("tld_encoded"),
            "model_available"    : True,
            "error"              : False,
            "error_message"      : None,
        }

    except Exception as exc:
        logger.error("[Domain Model] predict_domain(%s) : %s", domain, exc, exc_info=True)
        return {
            "domain_ml_score"    : None,
            "domain_ml_label"    : None,
            "domain_ml_level"    : None,
            "domain_ml_threshold": DOMAIN_THRESHOLD,
            "features_used"      : row,
            "model_available"    : True,
            "error"              : True,
            "error_message"      : str(exc),
        }
