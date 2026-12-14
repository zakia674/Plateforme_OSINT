"""
backend/api/routes/ml_integrity.py

Endpoint de vérification de l'intégrité du pipeline ML.

Pipelines actifs :
  ─ IPs     : ip_best_model_tuned.joblib (XGBoost A0, seuil=0.50,
               5 features comportementales — sans VT ni AbuseIPDB)
  ─ Domains : domain_model.joblib (ExtraTrees, seuil=0.45,
               65 features lexicales — sans VT ni AbuseIPDB)
  ─ Non-IP/Domain : xgb_model_final.joblib (XGBoost OSINT, 6 features)
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import List

from fastapi import APIRouter

router = APIRouter(tags=["ml"])

# Features du modèle A0 (IPs — comportementales)
IP_MODEL_A0_FEATURES = [
    "ip_version",
    "has_reverse_dns",
    "reverse_dns_pattern",
    "asn_type",
    "is_cloud_provider",
]

# Features numériques du modèle Domain (lexicales)
DOMAIN_MODEL_NUMERIC_FEATURES = [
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

# Features de l'ancien XGBoost OSINT (backup — autres types)
OSINT_XGB_FEATURES = [
    "vt_malicious",
    "vt_suspicious",
    "domain_age_days",
    "ports_open_count",
    "abuse_score",
    "abuse_reports",
]

MODEL_FILES = {
    # ── Modèles actifs ─────────────────────────────────────────────────────
    "ip_a0_active"           : "data/models/ip_best_model_tuned.joblib",
    "domain_extratrees_active": "data/models/domain/domain_model.joblib",
    "domain_preprocessor"    : "data/models/domain/domain_preprocessor.joblib",
    # ── Backup : ancien XGBoost OSINT ─────────────────────────────────────
    "xgb_osint_backup"       : "data/models/xgb_model_final.joblib",
    "lgbm_backup"            : "data/models/lgbm_model_final.joblib",
    "rf_imputer_backup"      : "data/models/rf_imputer_final.joblib",
}


@router.get("/ml/integrity")
def check_ml_integrity():
    """
    Vérifie l'intégrité du pipeline ML.

    Retourne :
      - integrity           : "ok" ou "degraded"
      - active_pipeline     : description des pipelines actifs
      - models              : état de chaque fichier .joblib
      - ip_model_features   : features du modèle A0 (IPs)
      - domain_model_info   : infos modèle Domain (features numériques + seuil)
      - osint_xgb_features  : features XGBoost OSINT (backup)
      - ip_model_ok         : True si ip_best_model_tuned.joblib disponible
      - domain_model_ok     : True si domain_model.joblib + preprocessor disponibles
    """
    models_status = []
    ip_model_ok     = False
    domain_model_ok = False

    for name, path_str in MODEL_FILES.items():
        path   = Path(path_str)
        exists = path.exists()

        if name == "ip_a0_active" and exists:
            ip_model_ok = True
        if name == "domain_extratrees_active" and exists:
            domain_model_ok = True

        mtime = None
        if exists:
            try:
                mtime = datetime.utcfromtimestamp(path.stat().st_mtime).isoformat()
            except Exception:
                pass

        models_status.append({
            "name"     : name,
            "file"     : path_str,
            "exists"   : exists,
            "active"   : name in ("ip_a0_active", "domain_extratrees_active",
                                   "domain_preprocessor"),
            "loaded_at": mtime,
        })

    # Vérifier aussi que le preprocessor Domain est là
    preproc_path = Path("data/models/domain/domain_preprocessor.joblib")
    if not preproc_path.exists():
        domain_model_ok = False

    # Tenter chargement du modèle IP A0
    ip_model_error = None
    try:
        from backend.ai.ip_model import is_available, _load_model
        if is_available():
            _load_model()
        else:
            ip_model_ok    = False
            ip_model_error = "Fichier ip_best_model_tuned.joblib introuvable"
    except Exception as exc:
        ip_model_ok    = False
        ip_model_error = str(exc)

    # Tenter chargement du modèle Domain
    domain_model_error = None
    try:
        from backend.ai.domain_model import is_available as domain_available, _load_model as domain_load
        if domain_available():
            domain_load()
        else:
            domain_model_ok    = False
            domain_model_error = "Fichiers domain_model.joblib / domain_preprocessor.joblib introuvables"
    except Exception as exc:
        domain_model_ok    = False
        domain_model_error = str(exc)

    overall_ok = ip_model_ok and domain_model_ok

    return {
        "integrity"        : "ok" if overall_ok else "degraded",
        "active_pipeline"  : {
            "ip"    : "ip_a0_v1 — ip_best_model_tuned.joblib (XGBoost A0, threshold=0.50)",
            "domain": "domain_extratrees_v1 — domain_model.joblib (ExtraTrees, threshold=0.45, 65 features lexicales)",
            "other" : "osint_xgb_v1 — xgb_model_final.joblib (6 features OSINT, backup)",
        },
        "ip_model_ok"           : ip_model_ok,
        "ip_model_error"        : ip_model_error,
        "domain_model_ok"       : domain_model_ok,
        "domain_model_error"    : domain_model_error,
        "models"                : models_status,
        "ip_model_features"     : IP_MODEL_A0_FEATURES,
        "domain_model_info"     : {
            "numeric_features" : DOMAIN_MODEL_NUMERIC_FEATURES,
            "tld_onehot"       : 52,
            "total_features"   : 65,
            "threshold"        : 0.45,
            "handle_unknown"   : "ignore",
            "model_type"       : "ExtraTrees",
        },
        "osint_xgb_features"    : OSINT_XGB_FEATURES,
        "checked_at"            : datetime.utcnow().isoformat(),
    }
