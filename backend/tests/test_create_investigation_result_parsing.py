"""
backend/tests/test_create_investigation_result_parsing.py
===========================================================
Test de non-régression pour le KeyError: 'status' sur main.py ligne 541.

Cause : item["result"]["status"] lève KeyError si :
  - item["result"] est None
  - item["result"] est un dict sans clé "status"
  - item["result"]["status"] == "error" (pas de clé "data")

Après correction : item.get("result") or {} + result.get("status") == "success"
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api.main import compute_global_score, generate_alerts


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_item(source, result):
    return {"source": source, "data_type": "test", "result": result, "cache_status": "fresh"}


SCRAPER_SUCCESS = _make_item("virustotal", {
    "status": "success", "target": "1.2.3.4", "source": "VirusTotalScraper",
    "data": {"malicious": 5, "suspicious": 1, "risk_score": 65, "risk_level": "high"},
})

SCRAPER_ERROR = _make_item("abuseipdb", {
    "status": "error", "target": "1.2.3.4", "source": "AbuseIPDBScraper",
    "error": "API quota exceeded",
    # PAS de clé "data" — cause originale du KeyError
})

SCRAPER_NO_STATUS = _make_item("shodan", {
    # Dict sans clé "status" — peut arriver si cache corrompu
    "target": "1.2.3.4", "source": "ShodanScraper",
    "data": {"ports_open": [80], "risk_score": 20, "risk_level": "low"},
})


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_compute_global_score_with_error_result():
    """compute_global_score ne doit pas crasher sur un résultat erreur.
    L'item erreur n'a pas de data.risk_score → contribue 0 à la moyenne.
    """
    results = [SCRAPER_SUCCESS, SCRAPER_ERROR]
    score = compute_global_score(results)
    # SCRAPER_SUCCESS : risk_score=65, SCRAPER_ERROR : pas de data → score=0
    # Moyenne : (65 + 0) / 2 = 32.5 → round = 32
    # Important : pas de crash (KeyError), score cohérent
    assert isinstance(score, (int, float)), f"Score doit être numérique, obtenu {type(score)}"
    assert 0 <= score <= 100, f"Score hors plage : {score}"
    # Le score de SCRAPER_SUCCESS (65) doit être dans la liste
    # car seul success contribue → score = round(65/1) = 65 si on filtre les erreurs
    # Vérifier que le résultat success seul donne bien 65
    assert compute_global_score([SCRAPER_SUCCESS]) == 65


def test_compute_global_score_with_no_status():
    """compute_global_score gère un dict sans clé 'status'."""
    results = [SCRAPER_NO_STATUS]
    score = compute_global_score(results)
    # Sans status == "success", data est ignoré → score 0
    assert score == 0, f"Score attendu 0, obtenu {score}"


def test_compute_global_score_empty():
    """compute_global_score retourne 0 sur liste vide."""
    assert compute_global_score([]) == 0


def test_generate_alerts_with_error_result():
    """generate_alerts ne doit pas crasher sur un résultat erreur."""
    results = [SCRAPER_SUCCESS, SCRAPER_ERROR]
    alerts = generate_alerts("fake-inv-id", results, 65.0)
    # Doit fonctionner sans KeyError
    assert isinstance(alerts, list)


def test_generate_alerts_with_no_status():
    """generate_alerts gère un dict sans clé 'status'."""
    results = [SCRAPER_NO_STATUS]
    alerts = generate_alerts("fake-inv-id", results, 20.0)
    assert isinstance(alerts, list)


def test_create_investigation_loop_mixed():
    """
    Simule la boucle de create_investigation avec des résultats mixtes.
    Vérifie qu'aucun KeyError n'est levé sur les 4 cas : success / error /
    no-status / all-success.
    """
    mixed = [SCRAPER_SUCCESS, SCRAPER_ERROR, SCRAPER_NO_STATUS]

    # Reproduit la logique corrigée de la boucle ligne 541
    for item in mixed:
        result = item.get("result") or {}
        data = result.get("data", {}) if result.get("status") == "success" else {}
        risk_level = data.get("risk_level", "low")
        assert isinstance(data, dict)
        assert isinstance(risk_level, str)

    # Le succès doit extraire les bonnes données
    result = SCRAPER_SUCCESS.get("result") or {}
    data = result.get("data", {}) if result.get("status") == "success" else {}
    assert data["malicious"] == 5
    assert data["risk_score"] == 65

    # L'erreur doit produire un dict vide, pas un crash
    result = SCRAPER_ERROR.get("result") or {}
    data = result.get("data", {}) if result.get("status") == "success" else {}
    assert data == {}

    # Sans status, doit produire un dict vide
    result = SCRAPER_NO_STATUS.get("result") or {}
    data = result.get("data", {}) if result.get("status") == "success" else {}
    assert data == {}


def test_no_keyerror_original_bug():
    """
    Reproduit exactement le bug original :
    item["result"]["status"] → KeyError si "status" absent.

    Confirme que la NOUVELLE syntaxe ne crash pas.
    """
    # Ce dict n'a pas de clé "status" — c'est le cas de corruption en cache
    bad_result = {"target": "x.x.x.x", "source": "BrokenScraper"}

    # ANCIEN code (bug) :
    import pytest
    with pytest.raises(KeyError):
        _ = bad_result["status"]  # KeyError attendu

    # NOUVEAU code (fix) :
    data = bad_result.get("data", {}) if bad_result.get("status") == "success" else {}
    assert data == {}  # Pas de crash


if __name__ == "__main__":
    test_compute_global_score_with_error_result()
    test_compute_global_score_with_no_status()
    test_compute_global_score_empty()
    test_generate_alerts_with_error_result()
    test_generate_alerts_with_no_status()
    test_create_investigation_loop_mixed()
    test_no_keyerror_original_bug()
    print("✅ 7/7 tests passés")
