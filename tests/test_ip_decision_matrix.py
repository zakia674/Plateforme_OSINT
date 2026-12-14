"""
tests/test_ip_decision_matrix.py
=================================
Vérification de cohérence de compute_ip_decision() — LECTURE SEULE.
Aucun modèle, dataset ou seuil n'est modifié.

Couvre :
  - Les 11 combinaisons ML x OSINT de la matrice
  - Le flag divergence
  - La séparation des scores (pas de moyenne)
  - Le cas MEDIUM + LOW (ambigu documenté)
  - Le cas réel 8.8.8.8 (ML=MEDIUM, OSINT=MEDIUM, VT=3)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.ai.ml_bridge import compute_ip_decision

# ── Helpers ────────────────────────────────────────────────────────────────

def make_ip_ml(level: str) -> dict:
    """Construit un ip_ml minimal avec le level demandé."""
    score_map = {"LOW": 0.10, "MEDIUM": 0.55, "HIGH": 0.75, "CRITICAL": 0.92}
    return {
        "ip_ml_score": score_map.get(level, 0.10),
        "ip_ml_level": level,
        "ip_ml_label": 0 if level == "LOW" else 1,
        "model_available": True,
        "error": False,
    }

def make_osint(level: str) -> dict:
    """Construit un osint_ctx minimal qui produit le level demandé."""
    if level == "CRITICAL":
        return {"vt_malicious": 12, "abuse_score": 0, "otx_risk_score": 0,
                "otx_pulse_count": 0, "abuse_reports": 0,
                "malware_family": None, "has_known_exploited_vulnerability": False, "is_tor": False}
    elif level == "HIGH":
        return {"vt_malicious": 6, "abuse_score": 0, "otx_risk_score": 0,
                "otx_pulse_count": 0, "abuse_reports": 0,
                "malware_family": None, "has_known_exploited_vulnerability": False, "is_tor": False}
    elif level == "MEDIUM":
        return {"vt_malicious": 2, "abuse_score": 0, "otx_risk_score": 0,
                "otx_pulse_count": 0, "abuse_reports": 0,
                "malware_family": None, "has_known_exploited_vulnerability": False, "is_tor": False}
    else:  # LOW
        return {"vt_malicious": 0, "abuse_score": 0, "otx_risk_score": 0,
                "otx_pulse_count": 0, "abuse_reports": 0,
                "malware_family": None, "has_known_exploited_vulnerability": False, "is_tor": False}

RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

def check(ml_level, osint_level, expected_final, expected_divergence):
    """Exécute compute_ip_decision et vérifie les résultats attendus."""
    result = compute_ip_decision(make_ip_ml(ml_level), make_osint(osint_level))
    ml_rank    = RANK[ml_level]
    osint_rank = RANK[osint_level]
    final      = result["final_level"]
    divergence = result["divergence"]
    reason     = result["reason"]

    status_final = "✅" if final == expected_final else "❌"
    status_div   = "✅" if divergence == expected_divergence else "❌"

    print(f"  ML={ml_level:<8} OSINT={osint_level:<8} "
          f"→ final={final:<8} {status_final}(attendu={expected_final})  "
          f"divergence={str(divergence):<5} {status_div}(attendu={expected_divergence})")
    if status_final == "❌" or status_div == "❌":
        print(f"    reason: {reason}")
    return status_final == "✅" and status_div == "✅"


# ── Tests ──────────────────────────────────────────────────────────────────

def test_matrix():
    print("\n══════════════════════════════════════════════════════")
    print("  MATRICE DE DÉCISION compute_ip_decision()")
    print("══════════════════════════════════════════════════════")

    cases = [
        # (ml_level, osint_level, expected_final, expected_divergence)
        # ── Règle 1 : OSINT >= HIGH → toujours CRITICAL ──────────────────
        ("LOW",      "HIGH",     "CRITICAL", True),
        ("LOW",      "CRITICAL", "CRITICAL", True),
        ("MEDIUM",   "HIGH",     "CRITICAL", True),
        ("MEDIUM",   "CRITICAL", "CRITICAL", True),
        # ── Règle 2 : ML >= HIGH + OSINT = LOW → MEDIUM (faux positif) ──
        ("HIGH",     "LOW",      "MEDIUM",   True),
        ("CRITICAL", "LOW",      "MEDIUM",   True),
        # ── Règle 3 : ML >= HIGH + OSINT >= MEDIUM → CRITICAL ────────────
        ("HIGH",     "MEDIUM",   "CRITICAL", True),
        ("HIGH",     "HIGH",     "CRITICAL", False),   # même niveau → pas de divergence
        ("CRITICAL", "HIGH",     "CRITICAL", True),    # CRITICAL != HIGH → divergence
        # ── Cas médians : max(ml_rank, osint_rank) ────────────────────────
        ("LOW",      "LOW",      "LOW",      False),
        ("LOW",      "MEDIUM",   "MEDIUM",   True),
        ("MEDIUM",   "MEDIUM",   "MEDIUM",   False),
        # ── Cas MEDIUM + LOW : ambigu documenté ──────────────────────────
        ("MEDIUM",   "LOW",      "MEDIUM",   True),
    ]

    failures = 0
    for args in cases:
        ok = check(*args)
        if not ok:
            failures += 1

    print(f"\n  {len(cases) - failures}/{len(cases)} cas passés")
    return failures == 0


def test_divergence_flag():
    print("\n══════════════════════════════════════════════════════")
    print("  FLAG DIVERGENCE")
    print("══════════════════════════════════════════════════════")
    failures = 0

    # ML HIGH + OSINT LOW → divergence=True → décision À SURVEILLER (MEDIUM)
    r = compute_ip_decision(make_ip_ml("HIGH"), make_osint("LOW"))
    ok1 = r["divergence"] is True and r["final_level"] == "MEDIUM"
    print(f"  ML=HIGH  OSINT=LOW  → divergence={r['divergence']} final={r['final_level']}  "
          f"{'✅' if ok1 else '❌'}")
    if not ok1: failures += 1

    # ML LOW + OSINT CRITICAL → divergence=True → décision CRITICAL (OSINT prime)
    r = compute_ip_decision(make_ip_ml("LOW"), make_osint("CRITICAL"))
    ok2 = r["divergence"] is True and r["final_level"] == "CRITICAL"
    print(f"  ML=LOW   OSINT=CRITICAL → divergence={r['divergence']} final={r['final_level']}  "
          f"{'✅' if ok2 else '❌'}")
    if not ok2: failures += 1

    # ML LOW + OSINT LOW → divergence=False → BÉNIN
    r = compute_ip_decision(make_ip_ml("LOW"), make_osint("LOW"))
    ok3 = r["divergence"] is False and r["final_level"] == "LOW"
    print(f"  ML=LOW   OSINT=LOW  → divergence={r['divergence']} final={r['final_level']}  "
          f"{'✅' if ok3 else '❌'}")
    if not ok3: failures += 1

    # ML MEDIUM + OSINT MEDIUM → divergence=False → MEDIUM
    r = compute_ip_decision(make_ip_ml("MEDIUM"), make_osint("MEDIUM"))
    ok4 = r["divergence"] is False and r["final_level"] == "MEDIUM"
    print(f"  ML=MEDIUM OSINT=MEDIUM → divergence={r['divergence']} final={r['final_level']}  "
          f"{'✅' if ok4 else '❌'}")
    if not ok4: failures += 1

    print(f"\n  {4 - failures}/4 cas passés")
    return failures == 0


def test_score_separation():
    print("\n══════════════════════════════════════════════════════")
    print("  SÉPARATION DES SCORES (pas de moyenne)")
    print("══════════════════════════════════════════════════════")
    failures = 0

    ip_ml   = make_ip_ml("HIGH")
    osint   = make_osint("LOW")
    result  = compute_ip_decision(ip_ml, osint)

    # ml_score doit être la valeur brute du modèle, non altérée
    ml_score_in  = ip_ml["ip_ml_score"]
    ml_score_out = result["ml_score"]
    ok1 = ml_score_out == ml_score_in
    print(f"  ml_score transmis intact : {ml_score_in} → {ml_score_out}  {'✅' if ok1 else '❌'}")
    if not ok1: failures += 1

    # osint_level calculé indépendamment
    ok2 = "osint_level" in result and result["osint_level"] is not None
    print(f"  osint_level présent et indépendant : {result.get('osint_level')}  {'✅' if ok2 else '❌'}")
    if not ok2: failures += 1

    # final_level ≠ moyenne numérique des scores
    # (HIGH + LOW ne doit pas être une interpolation — c'est MEDIUM par règle métier)
    ok3 = result["final_level"] == "MEDIUM"
    print(f"  final_level est MEDIUM (règle métier, pas moyenne) : {result['final_level']}  {'✅' if ok3 else '❌'}")
    if not ok3: failures += 1

    print(f"\n  {3 - failures}/3 cas passés")
    return failures == 0


def test_real_8888():
    print("\n══════════════════════════════════════════════════════")
    print("  CAS RÉEL : 8.8.8.8 (ML=MEDIUM, OSINT=MEDIUM, VT=3)")
    print("══════════════════════════════════════════════════════")

    ip_ml = {
        "ip_ml_score": 0.55,
        "ip_ml_level": "MEDIUM",
        "ip_ml_label": 1,
        "model_available": True,
        "error": False,
    }
    osint = {
        "vt_malicious":   3,
        "abuse_score":    0,
        "otx_risk_score": 0,
        "otx_pulse_count": 0,
        "abuse_reports":  0,
        "malware_family": None,
        "has_known_exploited_vulnerability": False,
        "is_tor": False,
    }

    result = compute_ip_decision(ip_ml, osint)

    print(f"  ml_level    : {result['ml_level']}")
    print(f"  osint_level : {result['osint_level']}")
    print(f"  final_level : {result['final_level']}")
    print(f"  final_label : {result['final_label']}")
    print(f"  divergence  : {result['divergence']}")
    print(f"  action      : {result['action']}")
    print(f"  signals     : {result['signals']}")
    print(f"  reason      : {result['reason']}")

    # VT=3 → osint_level MEDIUM (vt_mal >= 1 mais < 5)
    # ML=MEDIUM + OSINT=MEDIUM → combined = max(1,1) = 1 → MEDIUM
    # divergence = (MEDIUM != MEDIUM) = False
    ok = (
        result["osint_level"] == "MEDIUM" and
        result["final_level"] == "MEDIUM" and
        result["divergence"]  is False
    )
    print(f"\n  Cohérence matrice : {'✅' if ok else '❌'}")
    return ok


def test_medium_low_ambiguity():
    print("\n══════════════════════════════════════════════════════")
    print("  CAS AMBIGU : MEDIUM + LOW")
    print("══════════════════════════════════════════════════════")

    result = compute_ip_decision(make_ip_ml("MEDIUM"), make_osint("LOW"))

    print(f"  ml_level    : {result['ml_level']}")
    print(f"  osint_level : {result['osint_level']}")
    print(f"  final_level : {result['final_level']}")
    print(f"  divergence  : {result['divergence']}")
    print(f"  reason      : {result['reason']}")

    # MEDIUM + LOW : ml_rank=1, osint_rank=0
    # Aucune des 3 règles prioritaires ne s'applique → combined = max(1,0) = 1 → MEDIUM
    # Comportement attendu : À SURVEILLER, divergence=True
    ok = result["final_level"] == "MEDIUM" and result["divergence"] is True
    print(f"\n  MEDIUM+LOW → À SURVEILLER, divergence=True : {'✅' if ok else '❌'}")
    if not ok:
        print(f"  ⚠ Comportement réel : final={result['final_level']} divergence={result['divergence']}")
    return ok


# ── Entrée principale ──────────────────────────────────────────────────────

if __name__ == "__main__":
    results = [
        test_matrix(),
        test_divergence_flag(),
        test_score_separation(),
        test_real_8888(),
        test_medium_low_ambiguity(),
    ]

    total  = len(results)
    passed = sum(results)
    print("\n══════════════════════════════════════════════════════")
    print(f"  BILAN : {passed}/{total} suites passées")
    if passed == total:
        print("  ✅ Logique compute_ip_decision() entièrement cohérente")
    else:
        print("  ❌ Des incohérences ont été détectées — voir détails ci-dessus")
    print("══════════════════════════════════════════════════════\n")

    sys.exit(0 if passed == total else 1)
