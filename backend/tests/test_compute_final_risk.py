"""
Tests unitaires de compute_final_risk() — nouvelle matrice 16 combinaisons.

Matrice officielle :
  LOW   + LOW      → LOW
  LOW   + MEDIUM   → MEDIUM
  LOW   + HIGH     → MEDIUM
  LOW   + CRITICAL → HIGH
  MEDIUM + LOW     → MEDIUM
  MEDIUM + MEDIUM  → MEDIUM
  MEDIUM + HIGH    → HIGH
  MEDIUM + CRITICAL→ HIGH
  HIGH   + LOW     → MEDIUM
  HIGH   + MEDIUM  → HIGH
  HIGH   + HIGH    → HIGH
  HIGH   + CRITICAL→ CRITICAL
  CRITICAL + LOW   → HIGH
  CRITICAL + MEDIUM→ HIGH
  CRITICAL + HIGH  → CRITICAL
  CRITICAL + CRITICAL → CRITICAL
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ai.ml_bridge import compute_final_risk


def test_all_16_combinations():
    matrix = [
        ("LOW",      "LOW",      "LOW"),
        ("LOW",      "MEDIUM",   "MEDIUM"),
        ("LOW",      "HIGH",     "MEDIUM"),
        ("LOW",      "CRITICAL", "HIGH"),
        ("MEDIUM",   "LOW",      "MEDIUM"),
        ("MEDIUM",   "MEDIUM",   "MEDIUM"),
        ("MEDIUM",   "HIGH",     "HIGH"),
        ("MEDIUM",   "CRITICAL", "HIGH"),
        ("HIGH",     "LOW",      "MEDIUM"),
        ("HIGH",     "MEDIUM",   "HIGH"),
        ("HIGH",     "HIGH",     "HIGH"),
        ("HIGH",     "CRITICAL", "CRITICAL"),
        ("CRITICAL", "LOW",      "HIGH"),
        ("CRITICAL", "MEDIUM",   "HIGH"),
        ("CRITICAL", "HIGH",     "CRITICAL"),
        ("CRITICAL", "CRITICAL", "CRITICAL"),
    ]
    for ml, osint, expected in matrix:
        result = compute_final_risk(ml, osint)
        assert result == expected, (
            f"ÉCHEC : ML={ml} OSINT={osint} → attendu={expected} obtenu={result}"
        )
    print(f"✅ 16/16 combinaisons OK")


# Cas de vérification obligatoires demandés
def test_critical_low_returns_high():
    """URL update-flashplayer : CRITICAL + LOW → HIGH"""
    assert compute_final_risk("CRITICAL", "LOW") == "HIGH"

def test_high_low_returns_medium():
    assert compute_final_risk("HIGH", "LOW") == "MEDIUM"

def test_low_high_returns_medium():
    assert compute_final_risk("LOW", "HIGH") == "MEDIUM"

def test_low_critical_returns_high():
    assert compute_final_risk("LOW", "CRITICAL") == "HIGH"

def test_high_critical_returns_critical():
    assert compute_final_risk("HIGH", "CRITICAL") == "CRITICAL"

def test_critical_high_returns_critical():
    assert compute_final_risk("CRITICAL", "HIGH") == "CRITICAL"

def test_critical_critical_returns_critical():
    assert compute_final_risk("CRITICAL", "CRITICAL") == "CRITICAL"


if __name__ == "__main__":
    test_all_16_combinations()
    test_critical_low_returns_high()
    test_high_low_returns_medium()
    test_low_high_returns_medium()
    test_low_critical_returns_high()
    test_high_critical_returns_critical()
    test_critical_high_returns_critical()
    test_critical_critical_returns_critical()
    print("✅ Tous les tests compute_final_risk() passent.")
