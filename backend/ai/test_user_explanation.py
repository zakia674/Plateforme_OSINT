"""
Validation des 4 scénarios demandés pour user_explanation.
Usage : venv\\Scripts\\python.exe backend/ai/test_user_explanation.py
"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from backend.ai.llm_recommender import MockLLMProvider, LLMRecommendationEngine, _load_system_prompt

engine = LLMRecommendationEngine(provider=MockLLMProvider())

PASS = "  ✅ PASS"
FAIL = "  ❌ FAIL"

def run(label, data):
    result = engine.generate_recommendation(data)
    expl = result.get("user_explanation")
    issues = []
    if not expl:
        issues.append("user_explanation absent")
    elif not isinstance(expl, str):
        issues.append(f"user_explanation type={type(expl)}")
    elif len(expl.strip()) < 20:
        issues.append("user_explanation trop court")
    # Scores inchangés
    if result.get("risk_score") != data["risk_score"]:
        issues.append(f"risk_score modifié : {result.get('risk_score')} ≠ {data['risk_score']}")
    if result.get("risk_level") != data["risk_level"]:
        issues.append(f"risk_level modifié : {result.get('risk_level')} ≠ {data['risk_level']}")
    status = PASS if not issues else FAIL
    print(f"{status}  {label}")
    if expl:
        print(f"       → {expl[:200]}{'...' if len(expl) > 200 else ''}")
    if issues:
        for i in issues:
            print(f"       ⚠ {i}")
    print()
    return not issues

ok = 0

# ── Scénario 1 : IP malveillante avec ML + OSINT forts ───────────────────────
print("=" * 60)
print("Scénario 1 — IP malveillante (ML HIGH + OSINT forts)")
print("=" * 60)
ok += run("IP malveillante ML=56/100, VT=18, OTX=50 pulses, AbuseIPDB=0", {
    "target": "203.0.113.42", "target_type": "ip",
    "risk_score": 0.5616, "risk_level": "HIGH", "risk_label": 1,
    "indicators": {
        "vt_malicious": 18, "vt_suspicious": 3,
        "abuse_score": 0, "abuse_reports": 0,
        "otx_pulse_count": 50, "otx_risk_score": 65,
        "ports_open_count": 439, "vulnerability_count": 439,
        "max_cvss": 9.8,
    },
    "ml_context": {
        "model": "XGBoost A0", "risk_probability": 0.5616,
        "missing_features": [], "top_shap_contributions": [],
        "divergence": False, "osint_level": "HIGH",
    },
})

# ── Scénario 2 : IP avec divergence ML/OSINT ─────────────────────────────────
print("=" * 60)
print("Scénario 2 — Divergence ML/OSINT")
print("=" * 60)
ok += run("ML=LOW (score réseau) + OSINT=CRITICAL (VT=15, OTX=80)", {
    "target": "8.8.8.8", "target_type": "ip",
    "risk_score": 0.12, "risk_level": "LOW", "risk_label": 0,
    "indicators": {
        "vt_malicious": 15, "vt_suspicious": 2,
        "abuse_score": 70, "abuse_reports": 150,
        "otx_pulse_count": 20, "otx_risk_score": 80,
    },
    "ml_context": {
        "model": "XGBoost A0", "risk_probability": 0.12,
        "missing_features": [], "top_shap_contributions": [],
        "divergence": True, "osint_level": "CRITICAL",
        "divergence_note": "ML A0 prédit LOW (infrastructure légitime), OSINT indique CRITICAL.",
    },
})

# ── Scénario 3 : données OSINT partielles ─────────────────────────────────────
print("=" * 60)
print("Scénario 3 — Données OSINT partielles")
print("=" * 60)
ok += run("Domain avec VT disponible mais AbuseIPDB/OTX manquants", {
    "target": "suspicious-login.xyz", "target_type": "domain",
    "risk_score": 0.72, "risk_level": "HIGH", "risk_label": 1,
    "indicators": {
        "vt_malicious": 5, "vt_suspicious": None,
        "abuse_score": None, "abuse_reports": None,
        "otx_pulse_count": None, "domain_age_days": 3, "recently_created": True,
    },
    "ml_context": {
        "model": "ExtraTrees Domain", "risk_probability": 0.72,
        "missing_features": ["vt_suspicious", "abuse_score"],
        "top_shap_contributions": [],
        "divergence": False, "osint_level": "HIGH",
    },
})

# ── Scénario 4 : aucune donnée OSINT ─────────────────────────────────────────
print("=" * 60)
print("Scénario 4 — Aucune donnée OSINT disponible")
print("=" * 60)
ok += run("IP sans aucune source OSINT disponible", {
    "target": "198.51.100.5", "target_type": "ip",
    "risk_score": 0.45, "risk_level": "MEDIUM", "risk_label": 0,
    "indicators": {
        "vt_malicious": None, "vt_suspicious": None,
        "abuse_score": None, "abuse_reports": None,
        "otx_pulse_count": None, "otx_risk_score": None,
    },
    "ml_context": {
        "model": "XGBoost A0", "risk_probability": 0.45,
        "missing_features": ["vt_malicious", "vt_suspicious", "abuse_score", "abuse_reports"],
        "top_shap_contributions": [],
        "divergence": False, "osint_level": "MEDIUM",
    },
})

print("=" * 60)
print(f"Résultat : {ok}/4 scénarios passés")
print("=" * 60)
sys.exit(0 if ok == 4 else 1)
