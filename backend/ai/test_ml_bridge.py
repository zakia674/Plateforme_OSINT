"""
Tests d'intégration : ml_bridge.py
Vérifie :
  1. extract_features_from_scrapers() — mapping correct par source
  2. Gestion des None/NaN (pas de substitution par 0)
  3. Prédiction XGBoost via run_ml_llm_pipeline()
  4. SHAP : 3 contributions, triées par |valeur|
  5. LLM : 7 phases présentes, valeurs ML inviolables
  6. Persistance ai_analysis (sérialisabilité JSON)
  7. Pipeline sur 3 target_type : ip, domain, url
"""

import json
import sys
import io
from pathlib import Path

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.ai.ml_bridge import (
    extract_features_from_scrapers,
    extract_osint_context,
    run_ml_llm_pipeline,
)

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
# Fixtures : résultats scrapers simulés
# ---------------------------------------------------------------------------

def make_vt_result(malicious: int, suspicious: int):
    return {
        "source": "virustotal",
        "data_type": "ip_scan",
        "result": {
            "status": "success",
            "data": {
                "malicious": malicious,
                "suspicious": suspicious,
                "country": "US",
            }
        }
    }


def make_whois_result(domain_age_days: float, registrar: str = "NameCheap"):
    return {
        "source": "whois",
        "data_type": "domain_registration",
        "result": {
            "status": "success",
            "data": {
                "domain_age_days": domain_age_days,
                "registrar": registrar,
                "recently_created": domain_age_days < 30,
            }
        }
    }


def make_shodan_result(ports: list):
    return {
        "source": "shodan",
        "data_type": "ip_scan",
        "result": {
            "status": "success",
            "data": {
                "ports": ports,
                "org": "Amazon AWS",
                "country": "US",
                "vulnerability_count": 2,
                "max_cvss": 7.5,
            }
        }
    }


def make_abuseipdb_result(score: float, reports: int):
    return {
        "source": "abuseipdb",
        "data_type": "abuse_report",
        "result": {
            "status": "success",
            "data": {
                "abuse_confidence_score": score,
                "total_reports": reports,
            }
        }
    }


# Scraper avec status error → doit être ignoré
def make_failed_result():
    return {
        "source": "virustotal",
        "data_type": "ip_scan",
        "result": {"status": "error", "data": {}}
    }


# ---------------------------------------------------------------------------
# Tests extract_features_from_scrapers
# ---------------------------------------------------------------------------

print("\n=== TESTS extract_features_from_scrapers ===\n")

# Test 1 : mapping VirusTotal → vt_malicious, vt_suspicious
try:
    results = [make_vt_result(12, 3)]
    f = extract_features_from_scrapers(results)
    assert f["vt_malicious"] == 12.0,    f"vt_malicious={f['vt_malicious']}"
    assert f["vt_suspicious"] == 3.0,    f"vt_suspicious={f['vt_suspicious']}"
    assert f["domain_age_days"] is None, "domain_age_days devrait être None"
    assert f["abuse_score"] is None,     "abuse_score devrait être None"
    ok("VirusTotal -> vt_malicious, vt_suspicious")
except Exception as e:
    fail("VirusTotal mapping", e)

# Test 2 : mapping WHOIS → domain_age_days
try:
    results = [make_whois_result(365.0)]
    f = extract_features_from_scrapers(results)
    assert f["domain_age_days"] == 365.0, f"domain_age_days={f['domain_age_days']}"
    assert f["vt_malicious"] is None
    ok("WHOIS -> domain_age_days")
except Exception as e:
    fail("WHOIS mapping", e)

# Test 3 : mapping Shodan → ports_open_count (depuis liste)
try:
    results = [make_shodan_result([80, 443, 8080, 22, 3389])]
    f = extract_features_from_scrapers(results)
    assert f["ports_open_count"] == 5.0, f"ports_open_count={f['ports_open_count']}"
    ok("Shodan -> ports_open_count (liste -> count)")
except Exception as e:
    fail("Shodan ports_open_count", e)

# Test 4 : mapping AbuseIPDB → abuse_score, abuse_reports
try:
    results = [make_abuseipdb_result(85.0, 120)]
    f = extract_features_from_scrapers(results)
    assert f["abuse_score"] == 85.0,    f"abuse_score={f['abuse_score']}"
    assert f["abuse_reports"] == 120.0, f"abuse_reports={f['abuse_reports']}"
    ok("AbuseIPDB -> abuse_score, abuse_reports")
except Exception as e:
    fail("AbuseIPDB mapping", e)

# Test 5 : scraper échoué (status=error) → features restent None
try:
    results = [make_failed_result()]
    f = extract_features_from_scrapers(results)
    assert all(v is None for v in f.values()), \
        f"Des features non-None trouvées sur résultat error : {f}"
    ok("Resultat scraper echoue -> features restent None (pas de substitution)")
except Exception as e:
    fail("Scraper échoué → None", e)

# Test 6 : None explicite dans les données → reste None (pas converti en 0)
try:
    result = {
        "source": "virustotal",
        "data_type": "ip_scan",
        "result": {
            "status": "success",
            "data": {"malicious": None, "suspicious": None}
        }
    }
    f = extract_features_from_scrapers([result])
    assert f["vt_malicious"] is None,  "None devrait rester None"
    assert f["vt_suspicious"] is None, "None devrait rester None"
    ok("None dans data -> feature reste None (pas converti en 0)")
except Exception as e:
    fail("None reste None", e)

# Test 7 : mapping combiné (toutes sources)
try:
    results = [
        make_vt_result(5, 2),
        make_whois_result(90.0),
        make_shodan_result([22, 80, 443]),
        make_abuseipdb_result(40.0, 15),
    ]
    f = extract_features_from_scrapers(results)
    assert f["vt_malicious"] == 5.0
    assert f["vt_suspicious"] == 2.0
    assert f["domain_age_days"] == 90.0
    assert f["ports_open_count"] == 3.0
    assert f["abuse_score"] == 40.0
    assert f["abuse_reports"] == 15.0
    ok("Mapping combine toutes sources -> 6 features correctes")
except Exception as e:
    fail("Mapping combiné", e)


# ---------------------------------------------------------------------------
# Tests run_ml_llm_pipeline (pipeline complet)
# ---------------------------------------------------------------------------

print("\n=== TESTS run_ml_llm_pipeline (XGBoost + SHAP + LLM) ===\n")

SCRAPER_HIGH = [
    make_vt_result(12, 5),
    make_abuseipdb_result(85.0, 120),
    make_shodan_result([22, 80, 443, 8080, 3389, 21, 23]),
]

SCRAPER_LOW = [
    make_vt_result(0, 0),
    make_whois_result(3650.0),
    make_shodan_result([80, 443]),
    make_abuseipdb_result(0.0, 0),
]

SCRAPER_MISSING = []  # aucun scraper → toutes features None


# Test 8 : pipeline retourne tous les champs requis
try:
    ai = run_ml_llm_pipeline("192.168.1.1", "ip", SCRAPER_HIGH)
    for key in ["risk_probability", "risk_label", "risk_level",
                "features_used", "missing_features", "shap_contributions", "llm_analysis"]:
        assert key in ai, f"Champ manquant : {key}"
    assert isinstance(ai["risk_probability"], float)
    assert 0.0 <= ai["risk_probability"] <= 1.0
    assert ai["risk_label"] in (0, 1)
    assert ai["risk_level"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    ok("Pipeline retourne tous les champs requis")
except Exception as e:
    fail("Pipeline champs requis", e)

# Test 9 : SHAP — max 3 contributions, triées par |shap_value|
try:
    ai = run_ml_llm_pipeline("192.168.1.1", "ip", SCRAPER_HIGH)
    shap = ai["shap_contributions"]
    assert len(shap) <= 3, f"Plus de 3 contributions SHAP : {len(shap)}"
    abs_vals = [abs(c["shap_value"]) for c in shap]
    assert abs_vals == sorted(abs_vals, reverse=True), "SHAP non triées par |valeur|"
    for c in shap:
        assert "feature" in c and "value" in c and "shap_value" in c and "direction" in c
    ok(f"SHAP : {len(shap)} contributions triées par |shap_value|")
except Exception as e:
    fail("SHAP contributions", e)

# Test 10 : LLM ne modifie pas risk_probability
try:
    ai = run_ml_llm_pipeline("192.168.1.1", "ip", SCRAPER_HIGH)
    llm = ai["llm_analysis"]
    assert llm is not None, "llm_analysis est None"
    assert not llm.get("error"), f"LLM error : {llm.get('error_message')}"
    assert abs(llm["risk_score"] - ai["risk_probability"]) < 1e-9, \
        f"risk_score modifié par LLM : {llm['risk_score']} ≠ {ai['risk_probability']}"
    ok(f"LLM ne modifie pas risk_probability ({ai['risk_probability']:.6f})")
except Exception as e:
    fail("LLM ne modifie pas risk_probability", e)

# Test 11 : LLM ne modifie pas risk_level
try:
    ai = run_ml_llm_pipeline("192.168.1.1", "ip", SCRAPER_HIGH)
    llm = ai["llm_analysis"]
    assert llm["risk_level"] == ai["risk_level"], \
        f"risk_level modifié : {llm['risk_level']} ≠ {ai['risk_level']}"
    ok(f"LLM ne modifie pas risk_level ({ai['risk_level']})")
except Exception as e:
    fail("LLM ne modifie pas risk_level", e)

# Test 12 : LLM ne modifie pas risk_label
try:
    ai = run_ml_llm_pipeline("192.168.1.1", "ip", SCRAPER_HIGH)
    llm = ai["llm_analysis"]
    assert llm.get("risk_label") == ai["risk_label"], \
        f"risk_label modifié : {llm.get('risk_label')} ≠ {ai['risk_label']}"
    ok(f"LLM ne modifie pas risk_label ({ai['risk_label']})")
except Exception as e:
    fail("LLM ne modifie pas risk_label", e)

# Test 13 : Les 7 phases sont présentes
try:
    ai = run_ml_llm_pipeline("malicious.example.com", "domain", SCRAPER_HIGH)
    llm = ai["llm_analysis"]
    assert llm is not None
    phases = llm.get("analysis_phases", {})
    required_phases = ["identifier", "investiguer", "evaluer", "prioriser",
                       "recommander", "remedier", "verifier"]
    for ph in required_phases:
        assert ph in phases, f"Phase manquante : {ph}"
    ok("Les 7 phases sont présentes dans la réponse LLM")
except Exception as e:
    fail("7 phases présentes", e)

# Test 14 : Pipeline avec toutes features None (données manquantes)
try:
    ai = run_ml_llm_pipeline("unknown.target", "url", SCRAPER_MISSING)
    assert not ai.get("error") or ai.get("error") is False or ai.get("risk_probability") == 0.0
    # Vérifier que les missing_features contiennent toutes les 6 features
    # (ou que le pipeline gère gracieusement)
    assert "risk_probability" in ai
    assert "missing_features" in ai
    ok(f"Pipeline avec 0 scraper — {len(ai['missing_features'])} features manquantes")
except Exception as e:
    fail("Pipeline features manquantes (0 scrapers)", e)

# Test 15 : Pipeline pour les 3 target_type
try:
    for t_type, target, scrapers in [
        ("ip",     "8.8.8.8",            SCRAPER_LOW),
        ("domain", "google.com",          SCRAPER_LOW),
        ("url",    "https://google.com/", SCRAPER_LOW),
    ]:
        ai = run_ml_llm_pipeline(target, t_type, scrapers)
        assert "risk_probability" in ai
        assert ai["llm_analysis"] is not None or ai.get("error")
    ok("Pipeline fonctionne pour ip / domain / url")
except Exception as e:
    fail("Pipeline 3 target_type", e)

# Test 16 : ai_analysis est JSON-sérialisable (prêt pour DB)
try:
    ai = run_ml_llm_pipeline("test.example.com", "domain", SCRAPER_HIGH)
    serialized = json.dumps(ai)
    reparsed = json.loads(serialized)
    assert reparsed["risk_probability"] == ai["risk_probability"]
    ok("ai_analysis JSON-sérialisable (prêt pour persistance DB)")
except Exception as e:
    fail("ai_analysis JSON-sérialisable", e)

# Test 17 : features_used reflète exactement ce qui a été envoyé au modèle
try:
    results = [
        make_vt_result(3, 1),
        make_abuseipdb_result(50.0, 30),
        # Pas de WHOIS ni Shodan → domain_age_days et ports_open_count doivent être None
    ]
    ai = run_ml_llm_pipeline("partial.test.com", "domain", results)
    fu = ai["features_used"]
    assert fu["vt_malicious"] == 3.0
    assert fu["vt_suspicious"] == 1.0
    assert fu["abuse_score"] == 50.0
    assert fu["abuse_reports"] == 30.0
    assert fu["domain_age_days"] is None,    "domain_age_days absent → doit être None"
    assert fu["ports_open_count"] is None,   "ports_open_count absent → doit être None"
    ok("features_used reflète exactement l'entrée (None conservé)")
except Exception as e:
    fail("features_used fidèle à l'entrée", e)


# ---------------------------------------------------------------------------
# Tests OSINT-only : hash, email, username
# ---------------------------------------------------------------------------

print("\n=== TESTS OSINT-ONLY (hash / email / username) ===\n")


def make_hash_result(hash_status: str, vt_malicious=None, vt_suspicious=None,
                     total_engines=None, risk_score=None, risk_level=None):
    """Fixture hash — simule le retour de VirusTotalScraper.parse_hash()."""
    data = {
        "hash_status":   hash_status,
        "hash_found":    hash_status == "known",
        "vt_malicious":  vt_malicious,
        "vt_suspicious": vt_suspicious,
        "total_engines": total_engines,
        "risk_score":    risk_score,
        "risk_level":    risk_level,
    }
    return {
        "source":    "virustotal",
        "data_type": "hash_scan",
        "result":    {"status": "success", "data": data},
    }


def make_email_result(risk_score=None, risk_level=None, sources_available=None):
    """Fixture email — simule EmailScraper.parse()."""
    data = {
        "email":      "test@example.com",
        "risk_score": risk_score,
        "risk_level": risk_level,
        "sources_available": sources_available or {},
        "validation": {"valid_format": True, "disposable": False},
        "reputation": {},
        "data_breaches": {"found": False, "count": 0, "sources": []},
        "social_accounts": {"count": None, "platforms": [], "details": []},
    }
    return {
        "source":    "email_osint",
        "data_type": "email_profile",
        "result":    {"status": "success", "data": data},
    }


def make_username_result(scan_status: str, sherlock_success: bool,
                         accounts_found=None, risk_score=None, risk_level=None):
    """Fixture username — simule UsernameScraper.parse()."""
    data = {
        "username":         "testuser",
        "scan_status":      scan_status,
        "sherlock_success": sherlock_success,
        "accounts_found":   accounts_found,
        "risk_score":       risk_score,
        "risk_level":       risk_level,
        "verified_accounts": [],
        "potential_urls":   {},
    }
    return {
        "source":    "username_osint",
        "data_type": "social_accounts",
        "result":    {"status": "success", "data": data},
    }


# ── Hash inconnu (VT ne connaît pas ce hash) ──────────────────────────────────

# Test H1 : hash inconnu → UNKNOWN, score None — jamais LOW
try:
    scrapers = [make_hash_result("unknown")]
    ai = run_ml_llm_pipeline("aabbccddeeff00112233445566778899", "hash", scrapers)
    assert ai["risk_level"] == "UNKNOWN", \
        f"Hash inconnu doit être UNKNOWN, obtenu : {ai['risk_level']}"
    assert ai["risk_probability"] is None, \
        f"risk_probability doit être None pour OSINT-only, obtenu : {ai['risk_probability']}"
    assert ai["osint_score"] is None, \
        f"osint_score doit être None pour hash inconnu, obtenu : {ai['osint_score']}"
    ok("Hash inconnu → UNKNOWN / score None — jamais LOW")
except Exception as e:
    fail("Hash inconnu → UNKNOWN", e)

# Test H2 : hash inconnu ≠ VT indisponible — les notes doivent différer
try:
    scrapers_unknown     = [make_hash_result("unknown")]
    scrapers_unavailable = [make_hash_result("unavailable")]
    ai_unknown     = run_ml_llm_pipeline("aabbccddeeff00112233445566778899", "hash", scrapers_unknown)
    ai_unavailable = run_ml_llm_pipeline("aabbccddeeff00112233445566778899", "hash", scrapers_unavailable)
    notes_unknown     = ai_unknown.get("osint_notes", "")
    notes_unavailable = ai_unavailable.get("osint_notes", "")
    assert notes_unknown != notes_unavailable, \
        "Les notes hash inconnu et VT indisponible ne doivent pas être identiques"
    # hash inconnu : message sur "non référencé"
    assert any(kw in notes_unknown.lower() for kw in ("non référencé", "not found", "inconnu", "unknown")), \
        f"Note hash inconnu doit mentionner 'non référencé' : {notes_unknown}"
    ok("Hash inconnu vs VT indisponible → messages distincts")
except Exception as e:
    fail("Hash inconnu vs VT indisponible", e)

# Test H3 : hash connu + malicious > 0 → niveau de risque adapté
try:
    scrapers = [make_hash_result("known", vt_malicious=8, vt_suspicious=2,
                                 total_engines=72, risk_score=70, risk_level="high")]
    ai = run_ml_llm_pipeline("deadbeef" * 8, "hash", scrapers)
    assert ai["risk_level"] in ("HIGH", "CRITICAL", "MEDIUM"), \
        f"Hash malveillant doit être ≥ MEDIUM, obtenu : {ai['risk_level']}"
    assert ai["risk_probability"] is None, \
        "risk_probability doit rester None pour OSINT-only (pas de modèle ML)"
    ok(f"Hash malveillant (8 moteurs) → {ai['risk_level']}, risk_probability=None")
except Exception as e:
    fail("Hash malveillant → niveau adapté", e)

# Test H4 : aucun scraper hash → UNKNOWN
try:
    ai = run_ml_llm_pipeline("aabbccddeeff00112233445566778899", "hash", [])
    assert ai["risk_level"] == "UNKNOWN", \
        f"Hash sans données doit être UNKNOWN, obtenu : {ai['risk_level']}"
    ok("Hash sans scraper → UNKNOWN")
except Exception as e:
    fail("Hash sans scraper → UNKNOWN", e)


# ── Username avec échec Sherlock ───────────────────────────────────────────────

# Test U1 : sherlock_success=False → UNKNOWN, jamais LOW
try:
    scrapers = [make_username_result("unavailable", sherlock_success=False,
                                    accounts_found=None, risk_score=None)]
    ai = run_ml_llm_pipeline("zakia el", "username", scrapers)
    assert ai["risk_level"] == "UNKNOWN", \
        f"Username sans Sherlock doit être UNKNOWN, obtenu : {ai['risk_level']}"
    assert ai["risk_probability"] is None, "risk_probability doit être None"
    assert ai["osint_score"] is None, \
        f"osint_score doit être None si sherlock échoué, obtenu : {ai['osint_score']}"
    ok("Username sherlock_success=False → UNKNOWN / score None — jamais LOW")
except Exception as e:
    fail("Username Sherlock échoué → UNKNOWN", e)

# Test U2 : accounts_found=0 sur scan réussi → LOW (pas UNKNOWN)
try:
    scrapers = [make_username_result("completed", sherlock_success=True,
                                    accounts_found=0, risk_score=0.0, risk_level="low")]
    ai = run_ml_llm_pipeline("testuser", "username", scrapers)
    assert ai["risk_level"] == "LOW", \
        f"Username scan réussi 0 compte doit être LOW, obtenu : {ai['risk_level']}"
    ok("Username scan OK 0 compte → LOW (scan réussi, rien trouvé)")
except Exception as e:
    fail("Username scan 0 compte → LOW", e)

# Test U3 : sherlock_success=False — accounts_found ne doit pas être 0 (None)
try:
    scrapers = [make_username_result("unavailable", sherlock_success=False,
                                    accounts_found=None, risk_score=None)]
    ai = run_ml_llm_pipeline("zakia el", "username", scrapers)
    assert ai["osint_score"] != 0, \
        "osint_score ne doit pas être 0 quand Sherlock a échoué (0 serait trompeur)"
    ok("Username Sherlock échoué → osint_score ≠ 0 (None ou absent)")
except Exception as e:
    fail("Username Sherlock échoué → osint_score ≠ 0", e)


# ── Email sans données exploitables ───────────────────────────────────────────

# Test E1 : aucune source email disponible → UNKNOWN (jamais LOW 0)
try:
    scrapers = [make_email_result(risk_score=None, risk_level=None,
                                  sources_available={"emailrep": False, "leakcheck": False, "holehe": False})]
    ai = run_ml_llm_pipeline("zakia.wafik@gmail.com", "email", scrapers)
    assert ai["risk_level"] == "UNKNOWN", \
        f"Email sans données doit être UNKNOWN, obtenu : {ai['risk_level']}"
    assert ai["osint_score"] is None, \
        f"osint_score doit être None si aucune source, obtenu : {ai['osint_score']}"
    ok("Email sans sources disponibles → UNKNOWN / score None — jamais LOW 0")
except Exception as e:
    fail("Email sans sources → UNKNOWN", e)

# Test E2 : email avec données positives → score calculé
try:
    scrapers = [make_email_result(risk_score=45, risk_level="medium",
                                  sources_available={"emailrep": True, "leakcheck": True, "holehe": False})]
    ai = run_ml_llm_pipeline("suspicious@badexample.com", "email", scrapers)
    assert ai["risk_level"] in ("MEDIUM", "HIGH", "CRITICAL"), \
        f"Email avec données de risque doit être ≥ MEDIUM, obtenu : {ai['risk_level']}"
    assert ai["risk_probability"] is None, \
        "risk_probability doit rester None (pas de modèle ML email)"
    ok(f"Email avec données positives → {ai['risk_level']}, risk_probability=None")
except Exception as e:
    fail("Email avec données → niveau adapté", e)

# Test E3 : OSINT-only → risk_probability toujours None, jamais de score ML
try:
    for t_type, target, scrapers in [
        ("hash",     "aabbccddeeff00112233445566778899", [make_hash_result("unknown")]),
        ("email",    "zakia.wafik@gmail.com",            [make_email_result(risk_score=None)]),
        ("username", "testuser",                         [make_username_result("unavailable", False)]),
    ]:
        ai = run_ml_llm_pipeline(target, t_type, scrapers)
        assert ai["risk_probability"] is None, \
            f"{t_type} : risk_probability doit être None, obtenu : {ai['risk_probability']}"
        assert ai.get("pipeline_version", "").startswith("osint_only_"), \
            f"{t_type} : pipeline_version doit commencer par 'osint_only_'"
    ok("hash/email/username → risk_probability=None, pipeline_version=osint_only_*")
except Exception as e:
    fail("OSINT-only → risk_probability=None", e)


# ---------------------------------------------------------------------------
# Tests mapping VT hash → osint_context (anti-régression VT —)
# Vérifie que extract_osint_context peuple vt_malicious / total_engines
# correctement depuis les champs "vt_malicious" du parse_hash() scraper.
# Garantit qu'aucun composant ne peut afficher "VT —" quand vt_malicious=62.
# ---------------------------------------------------------------------------

print("\n=== TESTS MAPPING VT HASH → osint_context ===\n")


def make_raw_hash_scraper(hash_status, vt_malicious=None, vt_suspicious=None,
                          total_engines=None):
    """
    Simule exactement le format retourné par VirusTotalScraper.parse_hash()
    puis wrappé dans process_hash() : champs vt_malicious (préfixe vt_),
    pas malicious (format IP/domain).
    """
    return {
        "source":    "virustotal",
        "data_type": "hash_scan",
        "result": {
            "status": "success",
            "data": {
                "hash_status":   hash_status,
                "hash_found":    hash_status == "known",
                "vt_malicious":  vt_malicious,   # préfixe vt_ — format hash
                "vt_suspicious": vt_suspicious,
                "total_engines": total_engines,
                "risk_score":    min(vt_malicious * 20 + (vt_suspicious or 0) * 10, 100)
                                 if vt_malicious is not None else None,
            },
        },
    }


# Test V1 : hash malveillant (62/64) → osint_context.vt_malicious = 62
try:
    scrapers = [make_raw_hash_scraper("known", vt_malicious=62, vt_suspicious=1,
                                      total_engines=64)]
    ctx = extract_osint_context(scrapers)
    assert ctx["vt_malicious"] == 62.0, \
        f"vt_malicious doit être 62, obtenu : {ctx['vt_malicious']}"
    assert ctx["total_engines"] == 64.0, \
        f"total_engines doit être 64, obtenu : {ctx['total_engines']}"
    assert ctx["hash_status"] == "known", \
        f"hash_status doit être 'known', obtenu : {ctx['hash_status']}"
    ok("Hash malveillant 62/64 → osint_context.vt_malicious=62, total_engines=64")
except Exception as e:
    fail("Hash 62/64 → osint_context peuplé", e)

# Test V2 : quand vt_malicious=62 → aucun composant ne peut afficher 'VT —'
# (simulation de la logique resolveHashVtData côté frontend)
try:
    scrapers = [make_raw_hash_scraper("known", vt_malicious=62, vt_suspicious=1,
                                      total_engines=64)]
    ctx = extract_osint_context(scrapers)
    vm = ctx.get("vt_malicious")
    te = ctx.get("total_engines")
    hs = ctx.get("hash_status")

    # Logique miroir de resolveHashVtData() + affichage VerdictBanner
    if vm is not None and te is not None:
        display = f"VT {int(vm)}/{int(te)} moteurs"
    elif vm is not None:
        display = f"VT {int(vm)} détections"
    elif hs == "unknown":
        display = "VT — hash non référencé"
    elif hs == "unavailable":
        display = "VT — API indisponible"
    else:
        display = "VT — données insuffisantes"

    assert display == "VT 62/64 moteurs", \
        f"Affichage incorrect : '{display}' (attendu 'VT 62/64 moteurs')"
    assert "VT —" not in display or "non référencé" in display or "indisponible" in display, \
        f"'VT —' ne doit jamais apparaître quand vt_malicious=62 : '{display}'"
    ok(f"vt_malicious=62 → affichage '{display}' — jamais 'VT —'")
except Exception as e:
    fail("vt_malicious=62 → jamais 'VT —'", e)

# Test V3 : hash unknown → vt_malicious reste None dans osint_context
try:
    scrapers = [make_raw_hash_scraper("unknown")]
    ctx = extract_osint_context(scrapers)
    assert ctx["vt_malicious"] is None, \
        f"Hash unknown → vt_malicious doit être None, obtenu : {ctx['vt_malicious']}"
    assert ctx["hash_status"] == "unknown", \
        f"hash_status doit être 'unknown', obtenu : {ctx['hash_status']}"
    ok("Hash unknown → vt_malicious=None, hash_status='unknown'")
except Exception as e:
    fail("Hash unknown → vt_malicious=None", e)

# Test V4 : hash unavailable → vt_malicious None, hash_status='unavailable'
try:
    scrapers = [make_raw_hash_scraper("unavailable")]
    ctx = extract_osint_context(scrapers)
    assert ctx["vt_malicious"] is None, \
        f"Hash unavailable → vt_malicious doit être None, obtenu : {ctx['vt_malicious']}"
    assert ctx["hash_status"] == "unavailable"
    ok("Hash unavailable → vt_malicious=None, hash_status='unavailable'")
except Exception as e:
    fail("Hash unavailable → vt_malicious=None", e)

# Test V5 : fallback collected_data — simule investigation pré-fix
# (osint_context.vt_malicious=None mais processed_data a les vraies données)
try:
    # Simule ce que resolveHashVtData fait côté frontend
    ai_analysis_prefixed = {
        "osint_context": {
            "vt_malicious": None,   # non peuplé (pré-fix)
            "hash_status":  None,
            "total_engines": None,
        }
    }
    collected_data = [
        {
            "source": "virustotal",
            "processed_data": {
                "vt_malicious":  62,
                "vt_suspicious": 1,
                "total_engines": 64,
                "hash_status":   "known",
            }
        }
    ]

    # Logique Python miroir de resolveHashVtData()
    ctx = ai_analysis_prefixed.get("osint_context", {})
    if ctx.get("vt_malicious") is not None or ctx.get("hash_status") is not None:
        resolved = {
            "vt_malicious":  ctx.get("vt_malicious"),
            "total_engines": ctx.get("total_engines"),
            "hash_status":   ctx.get("hash_status"),
        }
    else:
        vt_entry = next((d for d in collected_data if d.get("source") == "virustotal"), None)
        pd = vt_entry.get("processed_data", {}) if vt_entry else {}
        resolved = {
            "vt_malicious":  pd.get("vt_malicious"),
            "total_engines": pd.get("total_engines"),
            "hash_status":   pd.get("hash_status"),
        }

    assert resolved["vt_malicious"] == 62, \
        f"Fallback collected_data → vt_malicious doit être 62, obtenu : {resolved['vt_malicious']}"
    assert resolved["total_engines"] == 64
    assert resolved["hash_status"] == "known"

    vm = resolved["vt_malicious"]
    te = resolved["total_engines"]
    display = f"VT {vm}/{te} moteurs" if vm is not None and te is not None else "VT —"
    assert display == "VT 62/64 moteurs", f"Fallback affichage : '{display}'"
    ok("Fallback collected_data (pré-fix) → vt_malicious=62 → 'VT 62/64 moteurs'")
except Exception as e:
    fail("Fallback collected_data pré-fix", e)

# Test V6 : pipeline complet hash 62/64 → osint_context bien peuplé dans ai_analysis
try:
    scrapers = [make_raw_hash_scraper("known", vt_malicious=62, vt_suspicious=1,
                                      total_engines=64)]
    ai = run_ml_llm_pipeline("275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f",
                              "hash", scrapers)
    ctx = ai.get("osint_context", {})
    assert ctx.get("vt_malicious") == 62.0, \
        f"ai_analysis.osint_context.vt_malicious doit être 62, obtenu : {ctx.get('vt_malicious')}"
    assert ctx.get("total_engines") == 64.0, \
        f"ai_analysis.osint_context.total_engines doit être 64, obtenu : {ctx.get('total_engines')}"
    assert ai.get("risk_level") in ("HIGH", "CRITICAL"), \
        f"Hash 62/64 malveillants → risque doit être HIGH ou CRITICAL, obtenu : {ai.get('risk_level')}"
    ok(f"Pipeline complet hash 62/64 → osint_context peuplé, risk_level={ai.get('risk_level')}")
except Exception as e:
    fail("Pipeline complet hash 62/64 → osint_context", e)


# ---------------------------------------------------------------------------
# Tests distinguishing known+0 / unknown / unavailable
# Vérifie que parse_hash retourne les bons None pour unknown/unavailable.
# ---------------------------------------------------------------------------

print("\n=== TESTS HASH known+0 / unknown / unavailable ===\n")

from backend.scrapers.virustotal_scraper import VirusTotalScraper

_vt = VirusTotalScraper()


def _make_vt_raw(stats: dict):
    """Construit une réponse VT minimale avec les stats données."""
    return {"data": {"attributes": {"last_analysis_stats": stats}}}


# Test K1 : known + 0 détection → vt_malicious=0 (valeur réelle), hash_status='known'
try:
    raw = _make_vt_raw({"malicious": 0, "suspicious": 0, "harmless": 40, "undetected": 32})
    parsed = _vt.parse_hash(raw)
    assert parsed["hash_status"] == "known", \
        f"hash_status doit être 'known', obtenu : {parsed['hash_status']}"
    assert parsed["vt_malicious"] == 0, \
        f"known + 0 détection → vt_malicious doit être 0, obtenu : {parsed['vt_malicious']}"
    assert parsed["total_engines"] == 72, \
        f"total_engines doit être 72, obtenu : {parsed['total_engines']}"
    assert parsed["hash_found"] is True
    ok("known + 0 détection → vt_malicious=0 (valeur réelle), total_engines=72")
except Exception as e:
    fail("known+0 → vt_malicious=0", e)

# Test K2 : unknown (VT 404, stats toutes à 0) → vt_malicious=None, jamais 0
try:
    raw = _make_vt_raw({"malicious": 0, "suspicious": 0, "harmless": 0, "undetected": 0})
    parsed = _vt.parse_hash(raw)
    assert parsed["hash_status"] == "unknown", \
        f"hash_status doit être 'unknown', obtenu : {parsed['hash_status']}"
    assert parsed["vt_malicious"] is None, \
        f"unknown → vt_malicious doit être None (jamais 0), obtenu : {parsed['vt_malicious']}"
    assert parsed["vt_suspicious"] is None, \
        f"unknown → vt_suspicious doit être None, obtenu : {parsed['vt_suspicious']}"
    assert parsed["total_engines"] is None, \
        f"unknown → total_engines doit être None, obtenu : {parsed['total_engines']}"
    assert parsed["hash_found"] is False
    ok("unknown (VT 404) → vt_malicious=None, vt_suspicious=None, total_engines=None — jamais 0")
except Exception as e:
    fail("unknown → vt_malicious=None", e)

# Test K3 : unavailable (raw_data=None, API down) → tous None
try:
    parsed = _vt.parse_hash(None)
    assert parsed["hash_status"] == "unavailable", \
        f"hash_status doit être 'unavailable', obtenu : {parsed['hash_status']}"
    assert parsed["vt_malicious"] is None
    assert parsed["vt_suspicious"] is None
    assert parsed["total_engines"] is None
    assert parsed["hash_found"] is False
    ok("unavailable (API down) → tous None, hash_status='unavailable'")
except Exception as e:
    fail("unavailable → tous None", e)

# Test K4 : known + malicious > 0 → vt_malicious=valeur réelle, jamais None
try:
    raw = _make_vt_raw({"malicious": 62, "suspicious": 1, "harmless": 1, "undetected": 0})
    parsed = _vt.parse_hash(raw)
    assert parsed["hash_status"] == "known"
    assert parsed["vt_malicious"] == 62, \
        f"known+62 → vt_malicious doit être 62, obtenu : {parsed['vt_malicious']}"
    assert parsed["total_engines"] == 64
    assert parsed["hash_found"] is True
    ok("known + 62 détections → vt_malicious=62, total_engines=64")
except Exception as e:
    fail("known+62 → vt_malicious=62", e)

# Test K5 : osint_context pour unknown → vt_malicious=None (pas 0 propagé)
try:
    scrapers = [make_raw_hash_scraper("unknown")]
    ctx = extract_osint_context(scrapers)
    assert ctx["vt_malicious"] is None, \
        f"unknown → osint_context.vt_malicious doit être None, obtenu : {ctx['vt_malicious']}"
    assert ctx["hash_status"] == "unknown"
    ok("unknown → osint_context.vt_malicious=None (pas 0 propagé)")
except Exception as e:
    fail("unknown → osint_context.vt_malicious=None", e)

# Test K6 : known+0 dans osint_context → vt_malicious=0 (valeur réelle conservée)
try:
    scrapers = [make_raw_hash_scraper("known", vt_malicious=0, vt_suspicious=0,
                                      total_engines=72)]
    ctx = extract_osint_context(scrapers)
    assert ctx["vt_malicious"] == 0.0, \
        f"known+0 → osint_context.vt_malicious doit être 0, obtenu : {ctx['vt_malicious']}"
    assert ctx["hash_status"] == "known"
    ok("known+0 → osint_context.vt_malicious=0 (zéro est une valeur réelle)")
except Exception as e:
    fail("known+0 → osint_context.vt_malicious=0", e)


# ---------------------------------------------------------------------------
# Résumé
# ---------------------------------------------------------------------------

total = passed + failed
print(f"\n{'='*55}")
print(f"  {passed}/{total} tests passés  |  {failed} échoué(s)")
print(f"{'='*55}")
if failed == 0:
    print("  ✅ Tous les tests ml_bridge passent")
else:
    print("  ❌ Des tests ont échoué — voir détails ci-dessus")
    sys.exit(1)
