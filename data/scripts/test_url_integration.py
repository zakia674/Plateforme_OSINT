"""
test_url_integration.py
=======================
Tests d'intégration du modèle URL dans la plateforme.
Vérifie :
  1. URL phishing connue → verdict malveillant
  2. URL légitime connue → verdict bénin
  3. URL avec TLD connu dans les 815 catégories
  4. URL avec TLD inconnu → handle_unknown="ignore" fonctionne
  5. Routage IP toujours fonctionnel
  6. Routage Domain toujours fonctionnel
  7. Routage URL correct (pipeline_version="url_xgboost_v1")
  8. Aucune feature OSINT ou label dans les features ML URL
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

ok_count = 0
fail_count = 0

def ok(msg):
    global ok_count
    ok_count += 1
    print(f"  ✅ {msg}")

def fail(msg, exc=None):
    global fail_count
    fail_count += 1
    print(f"  ❌ {msg}")
    if exc:
        print(f"     {type(exc).__name__}: {exc}")

print("=" * 60)
print("Tests d'intégration — Modèle URL")
print("=" * 60)

# ── Test 1 : URL phishing connue ──────────────────────────────────────────────
print("\n[1] URL phishing connue")
try:
    from backend.ai.url_model import predict_url
    r = predict_url("http://login-paypal-secure-account.com/verify/password")
    assert r["model_available"], "Modèle non disponible"
    assert r["url_ml_score"] is not None, "Score None"
    assert r["url_ml_score"] >= 0.525, f"Score trop bas pour phishing: {r['url_ml_score']:.4f}"
    assert r["url_ml_label"] == 1, f"Label attendu 1, obtenu {r['url_ml_label']}"
    assert r["url_ml_level"] in ("HIGH","CRITICAL"), f"Level inattendu: {r['url_ml_level']}"
    ok(f"Phishing détecté: score={r['url_ml_score']:.4f}  level={r['url_ml_level']}")
except Exception as e:
    fail("URL phishing", e)

# ── Test 2 : URL légitime connue ──────────────────────────────────────────────
print("\n[2] URL légitime connue")
try:
    from backend.ai.url_model import predict_url
    r = predict_url("https://www.wikipedia.org/wiki/Python_(programming_language)")
    assert r["model_available"], "Modèle non disponible"
    assert r["url_ml_score"] is not None
    assert r["url_ml_score"] < 0.525, f"Score trop élevé pour légitime: {r['url_ml_score']:.4f}"
    assert r["url_ml_label"] == 0, f"Label attendu 0, obtenu {r['url_ml_label']}"
    ok(f"Légitime détecté: score={r['url_ml_score']:.4f}  level={r['url_ml_level']}")
except Exception as e:
    fail("URL légitime", e)

# ── Test 3 : TLD connu ────────────────────────────────────────────────────────
print("\n[3] URL avec TLD connu (com)")
try:
    from backend.ai.url_model import predict_url, _load_model
    model_obj = _load_model()
    known_tlds = set(model_obj["ohe"].categories_[0])
    assert "com" in known_tlds, "TLD 'com' absent du vocabulaire"
    r = predict_url("http://evil-login.com/account/secure")
    assert r["tld_used"] == "com"
    assert r["url_ml_score"] is not None
    ok(f"TLD connu 'com' → score={r['url_ml_score']:.4f}")
except Exception as e:
    fail("TLD connu", e)

# ── Test 4 : TLD inconnu ──────────────────────────────────────────────────────
print("\n[4] URL avec TLD inconnu (handle_unknown='ignore')")
try:
    from backend.ai.url_model import predict_url, _load_model
    model_obj = _load_model()
    known_tlds = set(model_obj["ohe"].categories_[0])
    unknown_tld = "xyzunknowntld999"
    assert unknown_tld not in known_tlds, "TLD test trouvé dans le vocabulaire"
    r = predict_url(f"http://malicious-login.{unknown_tld}/paypal/verify")
    assert r["url_ml_score"] is not None, "Score None sur TLD inconnu"
    assert r["error"] is False, f"Erreur inattendue : {r['error_message']}"
    assert r["tld_used"] == unknown_tld
    ok(f"TLD inconnu '{unknown_tld}' → score={r['url_ml_score']:.4f} (vecteur OHE nul) ✅")
except Exception as e:
    fail("TLD inconnu", e)

# ── Test 5 : Features — aucune feature OSINT ─────────────────────────────────
print("\n[5] Aucune feature OSINT dans les features ML URL")
try:
    from backend.ai.url_model import predict_url, URL_ML_NUMERIC
    FORBIDDEN_FEATURES = {
        "vt_malicious","vt_suspicious","abuse_score","abuse_reports",
        "malware_family","threat_type","confidence_level","tags",
        "first_seen","domain_age_days","ports_open_count","label","source",
    }
    r = predict_url("https://test.example.com/path")
    leaked = FORBIDDEN_FEATURES & set(r["features_used"].keys())
    assert not leaked, f"Features interdites trouvées : {leaked}"
    assert set(r["features_used"].keys()) == set(URL_ML_NUMERIC), \
        f"Features inattendues : {set(r['features_used'].keys()) - set(URL_ML_NUMERIC)}"
    ok(f"Aucune feature OSINT dans X ({len(URL_ML_NUMERIC)} features numériques) ✅")
except Exception as e:
    fail("Vérification features OSINT", e)

# ── Test 6 : Routage URL dans ml_bridge ──────────────────────────────────────
print("\n[6] Routage target_type='url' → pipeline url_xgboost_v1")
try:
    from backend.ai.ml_bridge import run_ml_llm_pipeline
    result = run_ml_llm_pipeline(
        target="http://secure-login-paypal.com/account",
        target_type="url",
        scraper_results=[],
    )
    assert result.get("pipeline_version") == "url_xgboost_v1", \
        f"pipeline_version inattendu: {result.get('pipeline_version')}"
    assert "url_ml" in result, "Clé 'url_ml' absente du résultat"
    assert result["url_ml"]["url_ml_score"] is not None
    ok(f"Routage URL correct → pipeline={result['pipeline_version']}  "
       f"score={result['url_ml']['url_ml_score']:.4f}")
except Exception as e:
    fail("Routage URL ml_bridge", e)

# ── Test 7 : Routage Domain non affecté ──────────────────────────────────────
print("\n[7] Routage target_type='domain' toujours fonctionnel")
try:
    from backend.ai.ml_bridge import run_ml_llm_pipeline
    result = run_ml_llm_pipeline(
        target="login-secure-account.net",
        target_type="domain",
        scraper_results=[],
    )
    assert result.get("pipeline_version") == "domain_extratrees_v1", \
        f"pipeline_version domain inattendu: {result.get('pipeline_version')}"
    assert "domain_ml" in result
    assert result["domain_ml"]["domain_ml_score"] is not None
    ok(f"Domain non affecté → pipeline={result['pipeline_version']}  "
       f"score={result['domain_ml']['domain_ml_score']:.4f}")
except Exception as e:
    fail("Routage Domain", e)

# ── Test 8 : Routage IP non affecté ──────────────────────────────────────────
print("\n[8] Routage target_type='ip' toujours fonctionnel")
try:
    from backend.ai.ml_bridge import run_ml_llm_pipeline
    result = run_ml_llm_pipeline(
        target="8.8.8.8",
        target_type="ip",
        scraper_results=[],
    )
    assert result.get("pipeline_version") == "ip_a0_v1", \
        f"pipeline_version IP inattendu: {result.get('pipeline_version')}"
    assert "ip_ml" in result
    ok(f"IP non affecté → pipeline={result['pipeline_version']}  "
       f"score={result['ip_ml'].get('ip_ml_score')}")
except Exception as e:
    fail("Routage IP", e)

# ── Test 9 : Dimensions X ────────────────────────────────────────────────────
print("\n[9] Dimensions X_url = 834 (19 num + 815 TLD)")
try:
    import numpy as np
    from backend.ai.url_model import extract_url_features, URL_ML_NUMERIC, _load_model
    model_obj = _load_model()
    ohe       = model_obj["ohe"]
    n_tld     = len(ohe.categories_[0])
    feats     = extract_url_features("https://example.com/path?q=1")
    X_num     = np.array([[feats.get(k,0) for k in URL_ML_NUMERIC]])
    tld_enc   = ohe.transform([[feats["tld_raw"]]])
    X         = np.hstack([X_num, tld_enc])
    assert X.shape == (1, 834), f"Shape inattendue : {X.shape}"
    assert n_tld == 815, f"TLD catégories : {n_tld} (attendu 815)"
    ok(f"X shape = {X.shape}  ({len(URL_ML_NUMERIC)} num + {n_tld} TLD) ✅")
except Exception as e:
    fail("Dimensions X", e)

# ── Bilan ─────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"BILAN : {ok_count}/{ok_count+fail_count} tests passés")
if fail_count == 0:
    print("✅ Intégration URL validée — IP et Domain inchangés")
else:
    print(f"❌ {fail_count} test(s) échoué(s) — voir détails ci-dessus")
print("=" * 60)

sys.exit(0 if fail_count == 0 else 1)
