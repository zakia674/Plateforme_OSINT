"""
Tests du pipeline ML + LLM.
...
"""

import json
import sys
import io
import os
from pathlib import Path

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.ai.llm_recommender import (
    LLMRecommendationEngine, MockLLMProvider,
    LLMResponseValidationError, _validate_response
)
from backend.ai.ml_pipeline import (
    FEATURE_NAMES, predict, build_threat_data,
    probability_to_risk_level, _features_to_array
)

import numpy as np

passed = 0
failed = 0


def ok(msg: str):
    global passed
    passed += 1
    print(f"  PASS  {msg}")


def fail(msg: str, exc: Exception = None):
    global failed
    failed += 1
    detail = f" — {exc}" if exc else ""
    print(f"  FAIL  {msg}{detail}")


# ---------------------------------------------------------------------------
# Données de test
# ---------------------------------------------------------------------------

FEATURES_HIGH_RISK = {
    "vt_malicious":    12.0,
    "vt_suspicious":   3.0,
    "domain_age_days": 45.0,
    "ports_open_count": 8.0,
    "abuse_score":     85.0,
    "abuse_reports":   120.0,
}

FEATURES_LOW_RISK = {
    "vt_malicious":    0.0,
    "vt_suspicious":   0.0,
    "domain_age_days": 3650.0,
    "ports_open_count": 2.0,
    "abuse_score":     0.0,
    "abuse_reports":   0.0,
}

FEATURES_WITH_NANS = {
    "vt_malicious":    None,
    "vt_suspicious":   None,
    "domain_age_days": 15.0,
    "ports_open_count": None,
    "abuse_score":     None,
    "abuse_reports":   None,
}

OSINT_RAW_SAMPLE = {
    "country": "US",
    "isp": "Amazon AWS",
    "registrar": "NameCheap",
    "recently_created": True,
    "malware_family": None,
    "threat_type": None,
}


# ---------------------------------------------------------------------------
# Tests ML Pipeline
# ---------------------------------------------------------------------------

print("\n=== TESTS ML PIPELINE (XGBoost + SHAP) ===\n")

# Test 1 : predict() retourne les champs requis
try:
    result = predict(FEATURES_HIGH_RISK, compute_shap=True)
    assert "risk_probability" in result
    assert "risk_label" in result
    assert "risk_level" in result
    assert "shap_contributions" in result
    assert "features_used" in result
    assert "missing_features" in result
    assert isinstance(result["risk_probability"], float)
    assert 0.0 <= result["risk_probability"] <= 1.0
    assert result["risk_label"] in (0, 1)
    assert result["risk_level"] in ("LOW","MEDIUM","HIGH","CRITICAL")
    ok("predict() retourne tous les champs requis")
except Exception as e:
    fail("predict() retourne tous les champs requis", e)

# Test 2 : predict() gère les None correctement (pas de crash)
try:
    result_nan = predict(FEATURES_WITH_NANS, compute_shap=True)
    assert result_nan["missing_features"] == [
        f for f in FEATURE_NAMES
        if FEATURES_WITH_NANS.get(f) is None
    ]
    ok("predict() gère les None sans crash et liste les features manquantes")
except Exception as e:
    fail("predict() gère les None", e)

# Test 3 : SHAP contributions triées par |shap_value| décroissant
try:
    result = predict(FEATURES_HIGH_RISK, compute_shap=True)
    shap_list = result["shap_contributions"]
    assert len(shap_list) == len(FEATURE_NAMES)
    abs_vals = [abs(c["shap_value"]) for c in shap_list]
    assert abs_vals == sorted(abs_vals, reverse=True), \
        "SHAP non triées par |valeur| décroissante"
    ok("SHAP contributions triées par |shap_value| décroissant")
except Exception as e:
    fail("SHAP contributions triées", e)

# Test 4 : probability_to_risk_level mapping
try:
    assert probability_to_risk_level(0.90) == "CRITICAL"
    assert probability_to_risk_level(0.60) == "HIGH"
    assert probability_to_risk_level(0.35) == "MEDIUM"
    assert probability_to_risk_level(0.10) == "LOW"
    ok("probability_to_risk_level mapping correct")
except Exception as e:
    fail("probability_to_risk_level mapping", e)

# Test 5 : build_threat_data structure
try:
    result = predict(FEATURES_HIGH_RISK)
    td = build_threat_data("192.168.1.1", "ip", OSINT_RAW_SAMPLE, result)
    assert td["risk_score"] == result["risk_probability"]
    assert td["risk_level"] == result["risk_level"]
    assert td["risk_label"] == result["risk_label"]
    assert "ml_context" in td
    assert td["ml_context"]["model"] == "XGBoost"
    assert "top_shap_contributions" in td["ml_context"]
    ok("build_threat_data structure correcte")
except Exception as e:
    fail("build_threat_data structure", e)


# ---------------------------------------------------------------------------
# Tests LLM — Intégrité des valeurs ML (critiques)
# ---------------------------------------------------------------------------

print("\n=== TESTS INTÉGRITÉ ML → LLM (CRITIQUES) ===\n")

engine = LLMRecommendationEngine(provider=MockLLMProvider())


def make_threat_data(features: dict, target: str = "test-target",
                     t_type: str = "ip") -> dict:
    pred = predict(features)
    return build_threat_data(target, t_type, OSINT_RAW_SAMPLE, pred)


# Test 6 : Le LLM ne modifie pas risk_score
try:
    td = make_threat_data(FEATURES_HIGH_RISK)
    original_score = td["risk_score"]
    result = engine.generate_recommendation(td)
    assert not result.get("error"), f"Erreur LLM : {result.get('error_message')}"
    assert result["risk_score"] == original_score, \
        f"risk_score modifié ! {original_score} → {result['risk_score']}"
    ok(f"risk_score inchangé par le LLM ({original_score:.6f})")
except Exception as e:
    fail("risk_score inchangé par le LLM", e)

# Test 7 : Le LLM ne modifie pas risk_level
try:
    td = make_threat_data(FEATURES_HIGH_RISK)
    original_level = td["risk_level"]
    result = engine.generate_recommendation(td)
    assert not result.get("error")
    assert result["risk_level"] == original_level, \
        f"risk_level modifié ! {original_level} → {result['risk_level']}"
    ok(f"risk_level inchangé par le LLM ({original_level})")
except Exception as e:
    fail("risk_level inchangé par le LLM", e)

# Test 8 : Le LLM ne modifie pas risk_label
try:
    td = make_threat_data(FEATURES_HIGH_RISK)
    original_label = td["risk_label"]
    result = engine.generate_recommendation(td)
    assert not result.get("error")
    assert result.get("risk_label") == original_label, \
        f"risk_label modifié ! {original_label} → {result.get('risk_label')}"
    ok(f"risk_label inchangé par le LLM ({original_label})")
except Exception as e:
    fail("risk_label inchangé par le LLM", e)

# Helper : réponse valide de base (schéma 7-phases)
def _valid_response(risk_score=0.5, risk_level="HIGH", risk_label=1):
    return {
        "summary": "test summary",
        "risk_level": risk_level,
        "risk_score": risk_score,
        "risk_label": risk_label,
        "key_findings": ["finding 1"],
        "analysis_phases": {
            "identifier":  "x",
            "investiguer": "x",
            "evaluer":     "x",
            "prioriser":   "x",
            "recommander": [{"action": "block it", "priority": "HIGH", "reason": "malicious"}],
            "remedier":    [{"step": "1. patch", "tool_or_method": "apt-get"}],
            "verifier":    "monitor afterwards",
        },
    }

# Test 9 : _validate_response lève une erreur si risk_score est modifié
try:
    resp = _valid_response(risk_score=0.9999)   # différent de l'original 0.5
    original_data = {"risk_score": 0.5, "risk_level": "HIGH", "risk_label": 1}
    raised = False
    try:
        _validate_response(resp, original_data)
    except LLMResponseValidationError:
        raised = True
    assert raised, "_validate_response aurait dû lever LLMResponseValidationError"
    ok("_validate_response détecte la modification de risk_score")
except Exception as e:
    fail("_validate_response détecte modification risk_score", e)

# Test 10 : _validate_response lève une erreur si risk_level est modifié
try:
    resp = _valid_response(risk_level="LOW")   # différent de l'original HIGH
    original_data = {"risk_score": 0.5, "risk_level": "HIGH", "risk_label": 1}
    raised = False
    try:
        _validate_response(resp, original_data)
    except LLMResponseValidationError:
        raised = True
    assert raised
    ok("_validate_response détecte la modification de risk_level")
except Exception as e:
    fail("_validate_response détecte modification risk_level", e)

# Test 11 : _validate_response lève une erreur si risk_label est modifié
try:
    resp = _valid_response(risk_label=0)   # modifié : était 1
    original_data = {"risk_score": 0.5, "risk_level": "HIGH", "risk_label": 1}
    raised = False
    try:
        _validate_response(resp, original_data)
    except LLMResponseValidationError:
        raised = True
    assert raised
    ok("_validate_response détecte la modification de risk_label")
except Exception as e:
    fail("_validate_response détecte modification risk_label", e)


# ---------------------------------------------------------------------------
# Tests LLM — Structure de sortie
# ---------------------------------------------------------------------------

print("\n=== TESTS STRUCTURE SORTIE LLM ===\n")

# Test 12 : Les 7 phases sont présentes
try:
    td = make_threat_data(FEATURES_HIGH_RISK)
    result = engine.generate_recommendation(td)
    assert not result.get("error")
    phases = result.get("analysis_phases", {})
    required = ["identifier","investiguer","evaluer","prioriser",
                "recommander","remedier","verifier"]
    for phase in required:
        assert phase in phases, f"Phase manquante : {phase}"
    ok("Les 7 phases sont présentes dans la sortie LLM")
except Exception as e:
    fail("Les 7 phases présentes", e)

# Test 13 : key_findings non vide
try:
    td = make_threat_data(FEATURES_HIGH_RISK)
    result = engine.generate_recommendation(td)
    assert not result.get("error")
    assert isinstance(result["key_findings"], list)
    assert len(result["key_findings"]) > 0
    ok("key_findings non vide")
except Exception as e:
    fail("key_findings non vide", e)

# Test 14 : Fonctionne avec données manquantes (None)
try:
    td = make_threat_data(FEATURES_WITH_NANS)
    result = engine.generate_recommendation(td)
    assert not result.get("error"), f"Erreur avec NaN : {result.get('error_message')}"
    assert result["risk_score"] == td["risk_score"]
    ok("Pipeline fonctionne avec features manquantes (None)")
except Exception as e:
    fail("Pipeline avec features manquantes", e)

# Test 15 : Fonctionne pour les 3 types de cibles
try:
    for t_type, target in [("ip","8.8.8.8"),("domain","example.com"),("url","https://test.com/")]:
        pred = predict(FEATURES_LOW_RISK)
        td = build_threat_data(target, t_type, {}, pred)
        result = engine.generate_recommendation(td)
        assert not result.get("error"), f"Erreur pour {t_type}"
        assert result["risk_score"] == pred["risk_probability"]
    ok("Pipeline fonctionne pour ip/domain/url")
except Exception as e:
    fail("Pipeline pour 3 types de cibles", e)

# Test 16 : JSON de sortie sérialisable
try:
    td = make_threat_data(FEATURES_HIGH_RISK)
    result = engine.generate_recommendation(td)
    json_str = json.dumps(result)
    reparsed = json.loads(json_str)
    assert reparsed["risk_score"] == td["risk_score"]
    ok("Sortie LLM est JSON sérialisable")
except Exception as e:
    fail("Sortie LLM JSON sérialisable", e)


# ---------------------------------------------------------------------------
# Résumé
# ---------------------------------------------------------------------------

total = passed + failed
print(f"\n{'='*50}")
print(f"  {passed}/{total} tests passés  |  {failed} échoué(s)")
print(f"{'='*50}")
if failed == 0:
    print("  ✅ Tous les tests passent — pipeline ML + LLM validé")
else:
    print("  ❌ Des tests ont échoué — voir les détails ci-dessus")
    sys.exit(1)
