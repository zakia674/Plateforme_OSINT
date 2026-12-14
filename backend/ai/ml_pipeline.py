"""
backend/ai/ml_pipeline.py — Pont XGBoost + SHAP → LLM

Flux :
  features OSINT → XGBoost → risk_probability + risk_label
                → SHAP TreeExplainer → contributions locales
                → risk_level mapper
                → threat_data dict pour LLMRecommendationEngine

Règles fondamentales :
- risk_probability, risk_label, risk_level sont PRODUITS par XGBoost uniquement.
- Le LLM ne peut jamais les modifier.
- SHAP fournit des explications LOCALES (par cible), pas l'importance globale.
- None signifie "information indisponible" — jamais transformé en 0.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chemins modèles
# ---------------------------------------------------------------------------

_MODELS_DIR   = Path(__file__).resolve().parents[2] / "data" / "models"
_XGB_PATH     = _MODELS_DIR / "xgb_model_final.joblib"
_IMPUTER_PATH = _MODELS_DIR / "rf_imputer_final.joblib"   # imputer médiane RF

# Features exactes utilisées par XGBoost — dans l'ordre exact du training
FEATURE_NAMES: List[str] = [
    "vt_malicious",
    "vt_suspicious",
    "domain_age_days",
    "ports_open_count",
    "abuse_score",
    "abuse_reports",
]

# Mapping probabilité → risk_level
RISK_THRESHOLDS = [
    (0.75, "CRITICAL"),
    (0.50, "HIGH"),
    (0.25, "MEDIUM"),
    (0.00, "LOW"),
]

# ---------------------------------------------------------------------------
# Chargement lazzy des modèles
# ---------------------------------------------------------------------------

_xgb_model    = None
_shap_explainer = None


def _load_xgb():
    global _xgb_model
    if _xgb_model is None:
        import joblib
        if not _XGB_PATH.exists():
            raise FileNotFoundError(f"Modèle XGBoost introuvable : {_XGB_PATH}")
        _xgb_model = joblib.load(_XGB_PATH)
        logger.info("Modèle XGBoost chargé : %s", _XGB_PATH)
    return _xgb_model


def _load_shap_explainer():
    global _shap_explainer
    if _shap_explainer is None:
        try:
            import shap
        except ImportError:
            raise ImportError("SHAP non installé. Lancez : pip install shap")
        model = _load_xgb()
        _shap_explainer = shap.TreeExplainer(model)
        logger.info("SHAP TreeExplainer initialisé")
    return _shap_explainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(val: Any) -> Optional[float]:
    """Convertit en float ou retourne None si NaN/None/invalide."""
    if val is None:
        return None
    try:
        v = float(val)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _parse_ports_open(ports_val: Any) -> Optional[float]:
    """
    Convertit ports_open (string pipe-separated ou int) en count.
    None si indisponible.
    """
    v = _safe_float(ports_val)
    if v is not None:
        return v  # déjà un count
    if ports_val is None or str(ports_val).strip() in ("", "nan", "None"):
        return None
    parts = [p for p in str(ports_val).split("|") if p.strip()]
    return float(len(parts)) if parts else None


def _features_to_array(features: Dict[str, Any]) -> np.ndarray:
    """
    Construit le vecteur numpy dans l'ordre exact de FEATURE_NAMES.
    NaN pour les valeurs manquantes (XGBoost les gère nativement).
    """
    row = []
    for name in FEATURE_NAMES:
        if name == "ports_open_count":
            val = _parse_ports_open(features.get("ports_open_count") or features.get("ports_open"))
        else:
            val = _safe_float(features.get(name))
        row.append(val if val is not None else float("nan"))
    return np.array([row], dtype=float)


def probability_to_risk_level(probability: float) -> str:
    """Convertit une probabilité XGBoost en risk_level catégoriel."""
    for threshold, level in RISK_THRESHOLDS:
        if probability >= threshold:
            return level
    return "LOW"


# ---------------------------------------------------------------------------
# SHAP — explications locales
# ---------------------------------------------------------------------------

def compute_shap_contributions(
    X: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Calcule les contributions SHAP locales pour une instance.
    Retourne une liste triée par |contribution| décroissante.

    Returns:
        [{"feature": str, "value": float|None, "shap_value": float,
          "direction": "↑ increase_risk" | "↓ decrease_risk"}, ...]
    """
    explainer = _load_shap_explainer()

    # TreeExplainer retourne shape (1, n_features) pour une instance
    shap_values = explainer.shap_values(X)

    # XGBoost binaire : shap_values peut être un tableau ou liste de tableaux
    if isinstance(shap_values, list):
        # Certaines versions retournent [shap_class0, shap_class1]
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]

    contributions = []
    for i, feat_name in enumerate(FEATURE_NAMES):
        raw_val = X[0, i]
        feature_val = None if np.isnan(raw_val) else float(raw_val)
        shap_val = float(sv[i])
        contributions.append({
            "feature":   feat_name,
            "value":     feature_val,
            "shap_value": round(shap_val, 6),
            "direction": "↑ increase_risk" if shap_val > 0 else "↓ decrease_risk",
        })

    # Trier par |contribution| décroissante
    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    return contributions


# ---------------------------------------------------------------------------
# Prédiction principale
# ---------------------------------------------------------------------------

def predict(
    features: Dict[str, Any],
    compute_shap: bool = True,
) -> Dict[str, Any]:
    """
    Prédit le risque d'une cible à partir de ses features OSINT.

    Args:
        features: dict avec les clés de FEATURE_NAMES (valeurs None acceptées).
        compute_shap: si True, calcule les contributions SHAP locales.

    Returns:
        {
          "risk_probability": float,   # ∈ [0, 1]
          "risk_label": int,           # 0 ou 1
          "risk_level": str,           # LOW/MEDIUM/HIGH/CRITICAL
          "shap_contributions": [...], # ou [] si compute_shap=False
          "features_used": dict,       # features envoyées au modèle
          "missing_features": [str],   # features avec valeur None
        }
    """
    model = _load_xgb()
    X = _features_to_array(features)

    # Prédiction XGBoost
    prob = float(model.predict_proba(X)[0, 1])
    label = int(model.predict(X)[0])
    level = probability_to_risk_level(prob)

    # Features envoyées et manquantes
    features_used = {}
    missing = []
    for i, name in enumerate(FEATURE_NAMES):
        val = X[0, i]
        if np.isnan(val):
            features_used[name] = None
            missing.append(name)
        else:
            features_used[name] = round(float(val), 4)

    # SHAP
    shap_contribs = []
    if compute_shap:
        try:
            shap_contribs = compute_shap_contributions(X)
        except Exception as e:
            logger.warning("SHAP computation failed : %s", e)

    return {
        "risk_probability":  round(prob, 6),
        "risk_label":        label,
        "risk_level":        level,
        "shap_contributions": shap_contribs,
        "features_used":     features_used,
        "missing_features":  missing,
    }


# ---------------------------------------------------------------------------
# Construction du threat_data pour LLMRecommendationEngine
# ---------------------------------------------------------------------------

def build_threat_data(
    target: str,
    target_type: str,
    osint_raw: Dict[str, Any],
    prediction: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Construit le dictionnaire attendu par LLMRecommendationEngine.

    Args:
        target:      valeur de la cible (IP, domaine, URL)
        target_type: "ip" | "domain" | "url"
        osint_raw:   données OSINT brutes (peuvent contenir des clés hors features ML)
        prediction:  résultat de predict()

    Returns:
        dict compatible avec LLMRecommendationEngine.generate_recommendation()
    """
    # Indicateurs OSINT complets (pas seulement les 6 features ML)
    indicators = {
        # Features ML
        "vt_malicious":    prediction["features_used"].get("vt_malicious"),
        "vt_suspicious":   prediction["features_used"].get("vt_suspicious"),
        "domain_age_days": prediction["features_used"].get("domain_age_days"),
        "ports_open_count": prediction["features_used"].get("ports_open_count"),
        "abuse_score":     prediction["features_used"].get("abuse_score"),
        "abuse_reports":   prediction["features_used"].get("abuse_reports"),
        # Données OSINT supplémentaires (contexte pour le LLM, non features ML)
        "ports_open":         _safe_float(osint_raw.get("ports_open"))
                              or osint_raw.get("ports_open"),
        "abuse_reports":      _safe_float(osint_raw.get("abuse_reports")),
        "recently_created":   osint_raw.get("recently_created"),
        "registrar":          osint_raw.get("registrar"),
        "country":            osint_raw.get("country"),
        "isp":                osint_raw.get("isp"),
        "vulnerability_count": _safe_float(osint_raw.get("vulnerability_count")),
        "max_cvss":           _safe_float(osint_raw.get("max_cvss")),
        "has_known_exploited_vulnerability": osint_raw.get("has_known_exploited_vulnerability"),
        "malware_family":     osint_raw.get("malware_family"),
        "threat_type":        osint_raw.get("threat_type"),
    }

    # Top 3 contributions SHAP pour le LLM
    top_shap = prediction["shap_contributions"][:3]

    return {
        "target":       target,
        "target_type":  target_type,
        # Valeurs ML inviolables
        "risk_score":   prediction["risk_probability"],
        "risk_level":   prediction["risk_level"],
        "risk_label":   prediction["risk_label"],
        # Contexte ML pour le LLM
        "ml_context": {
            "model":            "XGBoost",
            "risk_probability": prediction["risk_probability"],
            "risk_label":       prediction["risk_label"],
            "feature_names":    FEATURE_NAMES,
            "missing_features": prediction["missing_features"],
            "top_shap_contributions": [
                {
                    "feature":    c["feature"],
                    "value":      c["value"],
                    "shap_value": c["shap_value"],
                    "direction":  c["direction"],
                }
                for c in top_shap
            ],
        },
        "indicators": indicators,
    }
