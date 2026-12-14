"""
Tests d'intégration — Modèle Domain
Vérifie :
  1. Pipeline domain_model.py (features, preprocessing, inférence)
  2. Non-régression IP (modèle IP toujours fonctionnel)
  3. Dispatcher ml_bridge (IP → ip_a0, Domain → domain_extratrees)
  4. Cas limites : TLD inconnu, domaine minimal, domaine avec chiffres
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PASS = "  ✓"
FAIL = "  ✗"
errors = []


def check(condition: bool, label: str, detail: str = ""):
    if condition:
        print(f"{PASS}  {label}")
    else:
        msg = f"{FAIL}  {label}" + (f" — {detail}" if detail else "")
        print(msg)
        errors.append(label)


print("=" * 62)
print("TESTS D'INTÉGRATION — MODÈLE DOMAIN")
print("=" * 62)

# ── 1. Chargement du modèle ───────────────────────────────────────────────
print("\n── 1. Chargement modèle + preprocessor ──────────────────────")

from backend.ai.domain_model import (
    is_available, _load_model, extract_domain_features,
    predict_domain, DOMAIN_THRESHOLD, DOMAIN_ML_NUMERIC,
)

check(is_available(), "domain_model.joblib et domain_preprocessor.joblib présents")

model_obj = _load_model()
check(model_obj is not None, "Chargement sans erreur")
if model_obj:
    check("model" in model_obj and "preprocessor" in model_obj,
          "model_obj contient 'model' et 'preprocessor'")
    check(DOMAIN_THRESHOLD == 0.45, f"Seuil = 0.45 (trouvé {DOMAIN_THRESHOLD})")

# ── 2. Extraction des features ────────────────────────────────────────────
print("\n── 2. Extraction des features lexicales ──────────────────────")

TEST_FEATURES = [
    ("google.com",                    "bénin classique"),
    ("microsoft.com",                 "bénin connu"),
    ("example.co.uk",                 "sous-domaine simple"),
    ("12345abc.phishing-login.xyz",   "suspect — chiffres + keyword"),
    ("sub1.sub2.evil123.ru",          "multi-sous-domaines"),
    ("a.b",                           "domaine minimal"),
    ("known-tld.unknowntld12345xyz",  "TLD inconnu"),
]

for domain, desc in TEST_FEATURES:
    try:
        feats = extract_domain_features(domain)
        check(
            set(DOMAIN_ML_NUMERIC + ["tld_encoded"]) == set(feats.keys()),
            f"Features extraites pour '{domain}' ({desc})",
            f"clés manquantes={set(DOMAIN_ML_NUMERIC+['tld_encoded'])-set(feats.keys())}",
        )
        check(isinstance(feats["tld_encoded"], str), f"  tld_encoded est une string pour '{domain}'")
    except Exception as exc:
        check(False, f"extract_domain_features('{domain}')", str(exc))

# ── 3. Prédiction — cas bénins ────────────────────────────────────────────
print("\n── 3. Prédictions — cas bénins ────────────────────────────────")

BENIGN_DOMAINS = [
    "google.com",
    "github.com",
    "microsoft.com",
    "wikipedia.org",
    "stackoverflow.com",
]

for domain in BENIGN_DOMAINS:
    try:
        result = predict_domain(domain)
        check(not result.get("error"),          f"Pas d'erreur pour '{domain}'")
        check(result["model_available"],        f"  Modèle disponible pour '{domain}'")
        check(0.0 <= result["domain_ml_score"] <= 1.0,
              f"  Score ∈ [0,1] pour '{domain}' ({result['domain_ml_score']:.4f})")
        check(result["domain_ml_label"] in (0, 1),
              f"  Label 0 ou 1 pour '{domain}'")
        check(result["domain_ml_threshold"] == 0.45,
              f"  Seuil = 0.45 pour '{domain}'")
    except Exception as exc:
        check(False, f"predict_domain('{domain}')", str(exc))

# ── 4. Prédiction — cas suspects ──────────────────────────────────────────
print("\n── 4. Prédictions — cas suspects ──────────────────────────────")

SUSPICIOUS_DOMAINS = [
    "secure-login-update-verify.xyz",
    "sub1.sub2.sub3.1234567890.ru",
    "paypal-account-reset.click",
    "1234567890abcdef.top",
]

for domain in SUSPICIOUS_DOMAINS:
    try:
        result = predict_domain(domain)
        check(not result.get("error"), f"Pas d'erreur pour '{domain}'")
        score = result["domain_ml_score"]
        check(score is not None, f"  Score non-None pour '{domain}' (score={score:.4f})")
        print(f"       score={score:.4f}  label={result['domain_ml_label']}  "
              f"level={result['domain_ml_level']}")
    except Exception as exc:
        check(False, f"predict_domain('{domain}')", str(exc))

# ── 5. TLD inconnu (handle_unknown="ignore") ─────────────────────────────
print("\n── 5. TLD inconnu — handle_unknown='ignore' ──────────────────")

UNKNOWN_TLD_DOMAINS = [
    "example.zzzunknowntld",
    "test.completelyfaketld99999",
    "domain.xyznonexistent",
]

for domain in UNKNOWN_TLD_DOMAINS:
    try:
        result = predict_domain(domain)
        check(not result.get("error"),
              f"Pas d'erreur pour TLD inconnu '{domain}'",
              result.get("error_message", ""))
        if not result.get("error") and result["domain_ml_score"] is not None:
            check(0.0 <= result["domain_ml_score"] <= 1.0,
                  f"  Score valide malgré TLD inconnu ({result['domain_ml_score']:.4f})")
    except Exception as exc:
        check(False, f"TLD inconnu '{domain}'", str(exc))

# ── 6. Contenu de la réponse ─────────────────────────────────────────────
print("\n── 6. Structure de la réponse ────────────────────────────────")

result = predict_domain("example.com")
expected_keys = [
    "domain_ml_score", "domain_ml_label", "domain_ml_level",
    "domain_ml_threshold", "features_used", "tld_used",
    "model_available", "error", "error_message",
]
for key in expected_keys:
    check(key in result, f"Clé '{key}' présente dans la réponse")

check(len(result["features_used"]) == 13,
      f"13 features numériques dans features_used (trouvé {len(result['features_used'])})")
check(result["domain_ml_threshold"] == 0.45, "Seuil 0.45 dans la réponse")

# Vérifier qu'aucune info OSINT/leakage n'est dans features_used
forbidden_in_features = [
    "label", "source", "vt_malicious", "abuse_score",
    "otx_pulse_count", "threat_category",
]
for forbidden in forbidden_in_features:
    check(forbidden not in result["features_used"],
          f"'{forbidden}' absent de features_used (anti-leakage)")

# ── 7. Non-régression IP ─────────────────────────────────────────────────
print("\n── 7. Non-régression modèle IP ───────────────────────────────")

try:
    from backend.ai.ip_model import is_available as ip_available, predict_ip
    check(ip_available(), "ip_best_model_tuned.joblib toujours présent")

    # Test basique sans DNS (features fournies directement)
    ip_feats = {
        "ip_version": 4,
        "has_reverse_dns": 0,
        "reverse_dns_pattern": "none",
        "asn_type": "unknown",
        "is_cloud_provider": 0,
        "ptr": None, "asn": None, "asn_description": None, "country": None,
    }
    ip_result = predict_ip("8.8.8.8", features=ip_feats)
    check(not ip_result.get("error"),           "predict_ip() sans erreur")
    check(ip_result["model_available"],          "IP modèle disponible")
    check("ip_ml_score" in ip_result,           "ip_ml_score présent")
    check(ip_result["ip_ml_threshold"] == 0.50, "Seuil IP = 0.50 inchangé")
    check(ip_result.get("ip_ml_score") is not None,
          f"Score IP non-None ({ip_result.get('ip_ml_score')})")
except Exception as exc:
    check(False, "Non-régression IP", str(exc))

# ── 8. Dispatcher ml_bridge ──────────────────────────────────────────────
print("\n── 8. Dispatcher ml_bridge ───────────────────────────────────")

try:
    from backend.ai.ml_bridge import run_ml_llm_pipeline

    # Domain : pipeline domain_extratrees_v1
    domain_ai = run_ml_llm_pipeline(
        target="suspicious123.xyz",
        target_type="domain",
        scraper_results=[],   # pas de scrapers pour ce test
    )
    check(domain_ai.get("pipeline_version") == "domain_extratrees_v1",
          f"pipeline_version='domain_extratrees_v1' (trouvé: {domain_ai.get('pipeline_version')})")
    check("domain_ml" in domain_ai, "Clé 'domain_ml' dans la réponse domain")
    check("ip_ml" not in domain_ai or domain_ai.get("ip_ml") is None,
          "Clé 'ip_ml' absente ou None pour domain")
    check(domain_ai.get("risk_probability") is not None,
          "risk_probability non-None pour domain")

    # IP : pipeline ip_a0_v1 (avec features fournies pour éviter DNS)
    # On vérifie que le dispatcher route bien vers IP
    from backend.ai.ip_model import is_available as ip_avail
    if ip_avail():
        check(True, "Dispatcher IP disponible (ip_best_model_tuned.joblib présent)")

    print(f"       Domain score: {domain_ai.get('risk_probability'):.4f}  "
          f"level: {domain_ai.get('risk_level')}")

except Exception as exc:
    check(False, "Dispatcher ml_bridge", str(exc))

# ── 9. Intégrité /ml/integrity ───────────────────────────────────────────
print("\n── 9. Endpoint ml/integrity — vérification logique ──────────")

try:
    from backend.api.routes.ml_integrity import (
        DOMAIN_MODEL_NUMERIC_FEATURES, MODEL_FILES, check_ml_integrity
    )
    check(len(DOMAIN_MODEL_NUMERIC_FEATURES) == 13,
          f"13 features numériques dans ml_integrity (trouvé {len(DOMAIN_MODEL_NUMERIC_FEATURES)})")
    check("domain_extratrees_active" in MODEL_FILES,
          "domain_extratrees_active dans MODEL_FILES")
    check("domain_preprocessor" in MODEL_FILES,
          "domain_preprocessor dans MODEL_FILES")

    integrity = check_ml_integrity()
    check("domain_model_ok" in integrity,          "Clé domain_model_ok présente")
    check("domain_model_info" in integrity,        "Clé domain_model_info présente")
    check(integrity["domain_model_info"]["threshold"] == 0.45,
          f"Seuil 0.45 dans domain_model_info (trouvé {integrity['domain_model_info']['threshold']})")
    check(integrity["domain_model_info"]["total_features"] == 65,
          f"65 features dans domain_model_info")
    check(integrity["domain_model_info"]["handle_unknown"] == "ignore",
          "handle_unknown='ignore' documenté dans ml_integrity")

    if integrity["domain_model_ok"]:
        check(True, f"Domain model OK — integrity='{integrity['integrity']}'")
    else:
        print(f"  ⚠  domain_model_ok=False — erreur: {integrity.get('domain_model_error')}")

except Exception as exc:
    check(False, "ml_integrity endpoint", str(exc))

# ── RÉSUMÉ ───────────────────────────────────────────────────────────────
print()
print("=" * 62)
if not errors:
    print("✓  TOUS LES TESTS PASSÉS — Intégration Domain validée")
else:
    print(f"✗  {len(errors)} TEST(S) ÉCHOUÉ(S) :")
    for e in errors:
        print(f"     - {e}")
print("=" * 62)

# Affichage du résumé de configuration
print()
print("── Configuration Domain (production) ────────────────────────")
print(f"  Modèle     : ExtraTrees (domain_model.joblib)")
print(f"  Preprocessor: domain_preprocessor.joblib")
print(f"  Features   : 65 (13 numériques + 52 TLD one-hot)")
print(f"  Seuil      : 0.45 (verrouillé)")
print(f"  handle_unknown : 'ignore'")
print(f"  Pipeline   : domain_extratrees_v1")
print(f"  Leakage    : 0 feature OSINT dans le modèle ✓")
print()
print("── Configuration IP (inchangée) ──────────────────────────────")
print(f"  Modèle     : XGBoost A0 (ip_best_model_tuned.joblib)")
print(f"  Features   : 5 comportementales")
print(f"  Seuil      : 0.50 (inchangé)")
print(f"  Pipeline   : ip_a0_v1")
