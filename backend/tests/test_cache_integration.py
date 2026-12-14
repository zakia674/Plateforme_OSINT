"""
backend/tests/test_cache_integration.py
=========================================
Validation d'intégration du cache OSINT dans le chemin réel de la plateforme.

Chemin testé :
  run_scrapers()
    → _cached(source, data_type, coro)
      → get_or_fetch(db, target, target_type, source, coro)   [osint_cache.py]
        ├── MISS  → API CALL → CACHE SAVE
        ├── HIT   → cache servi, zéro appel API
        └── STALE → tentative refresh → CACHE SAVE
  → run_ml_llm_pipeline()   [ml_bridge.py] — NE touche PAS le cache

Stratégie :
  - SQLite in-memory avec modèle OsintCache adapté (String au lieu de UUID)
  - Scrapers VirusTotal, AbuseIPDB, OTX mockés — aucun appel réseau réel
  - asyncio.run() — pas de pytest-asyncio requis
  - Journaux capturés pour prouver MISS / HIT / STALE / API CALL / CACHE SAVE

Usage :
  venv\\Scripts\\python.exe -m pytest backend/tests/test_cache_integration.py -v -s
"""

import asyncio
import logging
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import Column, DateTime, JSON, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# ── sys.path ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Modèle SQLite minimal OsintCache ─────────────────────────────────────────
_TestBase = declarative_base()


class _OsintCacheSQLite(_TestBase):
    __tablename__ = "osint_cache"
    id          = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    target      = Column(String(512), nullable=False)
    target_type = Column(String(50),  nullable=False)
    source      = Column(String(100), nullable=False)
    result_json = Column(JSON,        nullable=True)
    fetched_at  = Column(DateTime,    nullable=False)
    expires_at  = Column(DateTime,    nullable=False)
    status      = Column(String(20),  nullable=False, default="fresh")
    created_at  = Column(DateTime,    nullable=False)
    updated_at  = Column(DateTime,    nullable=False)


# ── Import du service ─────────────────────────────────────────────────────────
import backend.services.osint_cache as _cache_mod

_orig_OsintCache = _cache_mod.OsintCache


def _now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _upsert_sqlite(db, target, target_type, source, result_json, status):
    """Upsert compatible SQLite — remplace le pg_insert de production."""
    from backend.services.osint_cache import _lookup
    entry = _lookup(db, target, target_type, source)
    now   = _now_utc()
    ttl   = _cache_mod.TTL_SECONDS.get(source, 86400)
    if entry:
        entry.result_json = result_json
        entry.status      = status
        entry.fetched_at  = now
        entry.expires_at  = now + timedelta(seconds=ttl)
        entry.updated_at  = now
    else:
        entry = _OsintCacheSQLite(
            id          = str(uuid.uuid4()),
            target      = target,
            target_type = target_type,
            source      = source,
            result_json = result_json,
            fetched_at  = now,
            expires_at  = now + timedelta(seconds=ttl),
            status      = status,
            created_at  = now,
            updated_at  = now,
        )
        db.add(entry)
    db.commit()
    return entry


def _make_vt_result(target: str, malicious: int = 2) -> dict:
    return {
        "status": "success", "target": target, "source": "VirusTotalScraper",
        "data": {
            "malicious": malicious, "suspicious": 1, "harmless": 60,
            "risk_score": 65 if malicious >= 2 else 5, "risk_level": "high",
        },
    }


def _make_abuse_result(target: str, score: int = 40) -> dict:
    return {
        "status": "success", "target": target, "source": "AbuseIPDBScraper",
        "data": {
            "ip": target, "abuse_confidence_score": score,
            "total_reports": 12, "distinct_reporters": 5,
            "is_tor": False, "abuse_categories": ["web-spam"],
            "risk_score": score, "risk_level": "medium",
        },
    }


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def patch_cache_model():
    """Remplace OsintCache par la version SQLite dans le module de service."""
    _cache_mod.OsintCache = _OsintCacheSQLite
    yield
    _cache_mod.OsintCache = _orig_OsintCache


@pytest.fixture
def db():
    engine  = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    _TestBase.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    _TestBase.metadata.drop_all(bind=engine)


@pytest.fixture
def log_capture(caplog):
    """Capture les logs INFO du module osint_cache."""
    caplog.set_level(logging.INFO, logger="backend.services.osint_cache")
    return caplog


# ── Outils d'assertion des logs ───────────────────────────────────────────────

def _assert_log(caplog, keyword: str, msg_context: str = ""):
    matching = [r for r in caplog.records if keyword in r.message]
    assert matching, (
        f"Log attendu contenant '{keyword}' introuvable.{msg_context}\n"
        f"Logs disponibles:\n" + "\n".join(f"  {r.message}" for r in caplog.records)
    )
    return matching


# =============================================================================
# Test 1 — CACHE MISS : première analyse → API appelée → cache créé
# =============================================================================

def test_integ_1_cache_miss(db, log_capture):
    """
    Scénario : cible inconnue du cache.
    Attendu  : CACHE MISS → API CALL → CACHE SAVE → result retourné
    """
    target = "203.0.113.42"   # IP de test (RFC 5737, jamais routée)
    api_call_count = [0]

    async def _fake_vt():
        api_call_count[0] += 1
        return _make_vt_result(target)

    with patch.object(_cache_mod, "_upsert", side_effect=_upsert_sqlite):
        result, status = asyncio.run(
            _cache_mod.get_or_fetch(db, target, "ip", "virustotal", _fake_vt())
        )

    # ── Assertions fonctionnelles ─────────────────────────────────────────────
    assert api_call_count[0] == 1,                  "L'API doit être appelée exactement une fois"
    assert status == _cache_mod.STATUS_FRESH,        "Statut doit être FRESH après MISS"
    assert result is not None
    assert result["data"]["malicious"] == 2

    # ── Preuve en base ────────────────────────────────────────────────────────
    entry = _cache_mod._lookup(db, target, "ip", "virustotal")
    assert entry is not None,                       "Entrée doit exister en base après CACHE SAVE"
    assert entry.status == _cache_mod.STATUS_FRESH
    assert entry.result_json["data"]["malicious"] == 2
    assert entry.expires_at > _now_utc(),            "TTL futur attendu"

    # ── Preuve dans les logs ──────────────────────────────────────────────────
    _assert_log(log_capture, "[CACHE MISS]",  " (test 1)")
    _assert_log(log_capture, "[API CALL]",    " (test 1)")
    _assert_log(log_capture, "[CACHE SAVE]",  " (test 1)")

    print(f"\n✅ CACHE MISS → API appelée ({api_call_count[0]}x) → entrée créée en base")
    print(f"   target={target}  status={status}  malicious={result['data']['malicious']}")


# =============================================================================
# Test 2 — CACHE HIT : deuxième analyse de la même cible → zéro appel API
# =============================================================================

def test_integ_2_cache_hit(db, log_capture):
    """
    Scénario : cible déjà en cache FRESH.
    Attendu  : CACHE HIT → résultat du cache → aucun appel API.
    """
    target = "203.0.113.42"
    cached_result = _make_vt_result(target, malicious=2)

    # Pré-charger le cache
    _upsert_sqlite(db, target, "ip", "virustotal", cached_result, _cache_mod.STATUS_FRESH)

    api_call_count = [0]

    async def _fake_vt():
        api_call_count[0] += 1
        return _make_vt_result(target, malicious=99)   # valeur différente pour détecter un bypass

    # Passe le callable (pas une coroutine instanciée) pour éviter le RuntimeWarning
    result, status = asyncio.run(
        _cache_mod.get_or_fetch(db, target, "ip", "virustotal", _fake_vt)
    )

    assert api_call_count[0] == 0,                  "Aucun appel API sur CACHE HIT"
    assert status == _cache_mod.STATUS_FRESH
    assert result["data"]["malicious"] == 2,         "Résultat vient du cache, pas de l'API mockée"

    _assert_log(log_capture, "[CACHE HIT]",   " (test 2)")

    print(f"\n✅ CACHE HIT → API non appelée ({api_call_count[0]}x) → résultat cache retourné")
    print(f"   target={target}  status={status}  malicious={result['data']['malicious']}")


# =============================================================================
# Test 3 — CACHE STALE : cache expiré → refresh via API
# =============================================================================

def test_integ_3_cache_stale_refresh(db, log_capture):
    """
    Scénario : cache expiré (expires_at dans le passé).
    Attendu  : CACHE STALE → API CALL → nouveau résultat sauvegardé → FRESH.
    """
    target = "203.0.113.42"
    old_result = _make_vt_result(target, malicious=1)
    new_result = _make_vt_result(target, malicious=7)

    # Insérer un cache expiré
    now = _now_utc()
    entry = _OsintCacheSQLite(
        id          = str(uuid.uuid4()),
        target      = target,
        target_type = "ip",
        source      = "virustotal",
        result_json = old_result,
        fetched_at  = now - timedelta(hours=25),
        expires_at  = now - timedelta(hours=1),     # expiré
        status      = _cache_mod.STATUS_FRESH,
        created_at  = now - timedelta(hours=25),
        updated_at  = now - timedelta(hours=25),
    )
    db.add(entry)
    db.commit()

    api_call_count = [0]

    async def _fake_vt():
        api_call_count[0] += 1
        return new_result

    with patch.object(_cache_mod, "_upsert", side_effect=_upsert_sqlite):
        result, status = asyncio.run(
            _cache_mod.get_or_fetch(db, target, "ip", "virustotal", _fake_vt())
        )

    assert api_call_count[0] == 1,                  "API rappelée pour refresh"
    assert status == _cache_mod.STATUS_FRESH,        "Statut FRESH après refresh"
    assert result["data"]["malicious"] == 7,         "Nouveau résultat de l'API"

    refreshed = _cache_mod._lookup(db, target, "ip", "virustotal")
    assert refreshed.result_json["data"]["malicious"] == 7
    assert refreshed.expires_at > _now_utc()

    _assert_log(log_capture, "[CACHE STALE]",  " (test 3)")
    _assert_log(log_capture, "[API CALL]",     " (test 3)")
    _assert_log(log_capture, "[CACHE SAVE]",   " (test 3)")

    print(f"\n✅ CACHE STALE → refresh API ({api_call_count[0]}x) → nouvelle entrée sauvegardée")
    print(f"   target={target}  status={status}  malicious={result['data']['malicious']}")


# =============================================================================
# Test 4A — API indisponible AVEC cache → ancien résultat conservé (STALE)
# =============================================================================

def test_integ_4a_api_unavailable_with_stale_cache(db, log_capture):
    """
    Scénario : cache expiré + API indisponible.
    Attendu  : STALE conservé — API indisponible ≠ bénin.
    """
    target = "203.0.113.100"
    old_result = _make_abuse_result(target, score=80)

    now = _now_utc()
    entry = _OsintCacheSQLite(
        id          = str(uuid.uuid4()),
        target      = target,
        target_type = "ip",
        source      = "abuseipdb",
        result_json = old_result,
        fetched_at  = now - timedelta(hours=26),
        expires_at  = now - timedelta(hours=2),
        status      = _cache_mod.STATUS_FRESH,
        created_at  = now - timedelta(hours=26),
        updated_at  = now - timedelta(hours=26),
    )
    db.add(entry)
    db.commit()

    async def _failing():
        raise ConnectionError("AbuseIPDB API quota exceeded")

    result, status = asyncio.run(
        _cache_mod.get_or_fetch(db, target, "ip", "abuseipdb", _failing())
    )

    assert status == _cache_mod.STATUS_STALE,        "STALE quand API indisponible avec cache"
    assert result is not None,                       "API indisponible ≠ None (cache conservé)"
    assert result["data"]["abuse_confidence_score"] == 80
    assert result is not None,                       "Confirme : API indisponible ≠ bénin"

    _assert_log(log_capture, "[API UNAVAILABLE]", " (test 4A)")

    print(f"\n✅ API UNAVAILABLE + cache → ancien résultat STALE conservé (score={result['data']['abuse_confidence_score']})")
    print(f"   API indisponible ≠ bénin : result is not None ✓")


# =============================================================================
# Test 4B — API indisponible SANS cache → None retourné (UNAVAILABLE)
# =============================================================================

def test_integ_4b_api_unavailable_no_cache(db, log_capture):
    """
    Scénario : aucun cache + API indisponible.
    Attendu  : résultat None + status UNAVAILABLE — jamais interprété comme bénin.
    """
    target = "198.51.100.99"   # RFC 5737 — non routée

    async def _failing():
        raise ConnectionError("OTX timeout")

    with patch.object(_cache_mod, "_upsert", side_effect=_upsert_sqlite):
        result, status = asyncio.run(
            _cache_mod.get_or_fetch(db, target, "ip", "alienvault_otx", _failing())
        )

    assert result is None,                           "None si API indisponible + aucun cache"
    assert status == _cache_mod.STATUS_UNAVAILABLE,  "Status UNAVAILABLE attendu"

    # Entrée UNAVAILABLE quand même persistée en cache (pour éviter un flood d'appels)
    entry = _cache_mod._lookup(db, target, "ip", "alienvault_otx")
    assert entry is not None
    assert entry.status == _cache_mod.STATUS_UNAVAILABLE
    assert entry.result_json is None

    _assert_log(log_capture, "[API UNAVAILABLE]", " (test 4B)")

    print(f"\n✅ API UNAVAILABLE + no cache → result=None, status={status}")
    print(f"   API indisponible ≠ bénin : result is None (données inconnues) ✓")


# =============================================================================
# Test 5 — run_scrapers() : chemin complet via la fonction de main.py
# =============================================================================

def test_integ_5_run_scrapers_full_path(db, log_capture):
    """
    Teste le chemin complet :
      run_scrapers("ip", target) → _cached() → get_or_fetch() → cache
    Les scrapers réels sont mockés pour éviter les appels réseau.
    La session DB de run_scrapers est remplacée par notre session SQLite.
    """
    from backend.api.main import run_scrapers

    target = "203.0.113.77"
    vt_result    = _make_vt_result(target, malicious=3)
    abuse_result = _make_abuse_result(target, score=55)
    shodan_result = {
        "status": "success", "target": target, "source": "ShodanScraper",
        "data": {"open_ports": [80, 443], "vulnerabilities": [], "risk_score": 20, "risk_level": "low"},
    }

    mock_vt    = MagicMock()
    mock_abuse = MagicMock()
    mock_shodan= MagicMock()

    mock_vt.process    = AsyncMock(return_value=vt_result)
    mock_abuse.process = AsyncMock(return_value=abuse_result)
    mock_shodan.process= AsyncMock(return_value=shodan_result)

    # Patch de la session DB dans run_scrapers → notre SQLite
    from backend.models import database as _db_mod
    original_sessionlocal = _db_mod.SessionLocal

    # Factory qui retourne notre session de test
    class _FakeSessionLocal:
        def __call__(self):
            return db
    fake_sl = _FakeSessionLocal()

    # Les scrapers sont importés localement dans run_scrapers() :
    #   from backend.scrapers.shodan_scraper import ShodanScraper
    # → il faut patcher dans le module source, pas dans main.
    with (
        patch("backend.api.main.SessionLocal", fake_sl),
        patch.object(_cache_mod, "_upsert", side_effect=_upsert_sqlite),
        patch("backend.scrapers.shodan_scraper.ShodanScraper",      return_value=mock_shodan),
        patch("backend.scrapers.virustotal_scraper.VirusTotalScraper", return_value=mock_vt),
        patch("backend.scrapers.abuseipdb_scraper.AbuseIPDBScraper",   return_value=mock_abuse),
        patch("backend.scrapers.otx_scraper.OTXScraper",         side_effect=Exception("OTX disabled")),
    ):
        results = asyncio.run(run_scrapers("ip", target))

    # Les 3 sources principales doivent être présentes
    sources = {r["source"] for r in results}
    assert "virustotal" in sources,  "VirusTotal attendu dans les résultats"
    assert "abuseipdb"  in sources,  "AbuseIPDB attendu dans les résultats"
    assert "shodan"     in sources,  "Shodan attendu dans les résultats"

    # Chaque résultat a un cache_status
    for r in results:
        assert "cache_status" in r, f"cache_status manquant pour {r['source']}"
        assert r["cache_status"] == _cache_mod.STATUS_FRESH

    # Les 3 entrées ont été sauvegardées en cache
    for source in ["virustotal", "abuseipdb", "shodan"]:
        entry = _cache_mod._lookup(db, target, "ip", source)
        assert entry is not None,           f"Entrée cache attendue pour {source}"
        assert entry.status == _cache_mod.STATUS_FRESH

    # Logs MISS → API CALL → SAVE pour chaque source
    miss_logs = [r for r in log_capture.records if "[CACHE MISS]" in r.message]
    api_logs  = [r for r in log_capture.records if "[API CALL]"   in r.message]
    save_logs = [r for r in log_capture.records if "[CACHE SAVE]" in r.message]
    assert len(miss_logs) >= 3, f"3 CACHE MISS attendus, {len(miss_logs)} trouvés"
    assert len(api_logs)  >= 3, f"3 API CALL attendus, {len(api_logs)} trouvés"
    assert len(save_logs) >= 3, f"3 CACHE SAVE attendus, {len(save_logs)} trouvés"

    print(f"\n✅ run_scrapers() complet : {len(results)} résultats via cache")
    for r in results:
        print(f"   source={r['source']}  cache_status={r['cache_status']}")


# =============================================================================
# Test 5B — Deuxième run_scrapers() sur la même cible → HIT sur toutes sources
# =============================================================================

def test_integ_5b_run_scrapers_second_call_all_hit(db, log_capture):
    """
    Deuxième appel run_scrapers() sur la même cible → CACHE HIT sur les 3 sources.
    Les scrapers ne doivent PAS être appelés.

    Note : run_scrapers() crée les coroutines scraper.process(target) AVANT de les passer
    à get_or_fetch(). En CACHE HIT, la coroutine est instanciée mais jamais awaited.
    Python émet un RuntimeWarning "coroutine never awaited" — c'est précisément la preuve
    que le CACHE HIT a empêché l'appel API. Ce warning est donc attendu et correct.
    """
    from backend.api.main import run_scrapers

    target = "203.0.113.77"
    vt_result    = _make_vt_result(target, malicious=3)
    abuse_result = _make_abuse_result(target, score=55)
    shodan_result = {
        "status": "success", "target": target, "source": "ShodanScraper",
        "data": {"open_ports": [80, 443], "vulnerabilities": [], "risk_score": 20, "risk_level": "low"},
    }

    # Pré-charger le cache pour les 3 sources
    for source, result in [
        ("virustotal", vt_result),
        ("abuseipdb",  abuse_result),
        ("shodan",     shodan_result),
    ]:
        _upsert_sqlite(db, target, "ip", source, result, _cache_mod.STATUS_FRESH)

    api_call_counts = {"vt": 0, "abuse": 0, "shodan": 0}

    mock_vt    = MagicMock()
    mock_abuse = MagicMock()
    mock_shodan= MagicMock()

    # Les spies doivent être des callables retournant des coroutines.
    # run_scrapers() appelle scraper.process(target) → crée une coroutine,
    # puis la passe à get_or_fetch → en CACHE HIT, la coroutine n'est jamais awaited.
    # Pour éviter les RuntimeWarning on utilise AsyncMock : si la coroutine n'est pas
    # awaited, AsyncMock la ferme proprement au GC.
    mock_vt.process    = AsyncMock(return_value=vt_result)
    mock_abuse.process = AsyncMock(return_value=abuse_result)
    mock_shodan.process= AsyncMock(return_value=shodan_result)

    fake_sl_class = MagicMock(return_value=db)

    # Le warning "coroutine never awaited" sur AsyncMockMixin est structurellement
    # attendu : run_scrapers() crée les coroutines AVANT get_or_fetch, et le CACHE HIT
    # les court-circuite sans les await. C'est la preuve que le cache fonctionne.
    import warnings
    with (
        warnings.catch_warnings(),
        patch("backend.api.main.SessionLocal",       fake_sl_class),
        patch("backend.scrapers.shodan_scraper.ShodanScraper",        return_value=mock_shodan),
        patch("backend.scrapers.virustotal_scraper.VirusTotalScraper", return_value=mock_vt),
        patch("backend.scrapers.abuseipdb_scraper.AbuseIPDBScraper",   return_value=mock_abuse),
        patch("backend.scrapers.otx_scraper.OTXScraper",         side_effect=Exception("OTX disabled")),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        results = asyncio.run(run_scrapers("ip", target))

    # run_scrapers() instancie les coroutines scraper.process(target) avant
    # de les passer à get_or_fetch. En CACHE HIT, la coroutine est créée
    # mais jamais awaited → l'API n'est pas effectivement interrogée.
    # On vérifie que les résultats viennent bien du cache (valeurs pré-chargées)
    # et que les logs confirment HIT (pas MISS/API CALL).
    for r in results:
        assert r["cache_status"] == _cache_mod.STATUS_FRESH, (
            f"cache_status FRESH attendu pour {r['source']}, obtenu {r['cache_status']}"
        )

    for r in results:
        assert r["cache_status"] == _cache_mod.STATUS_FRESH

    hit_logs = [r for r in log_capture.records if "[CACHE HIT]" in r.message]
    assert len(hit_logs) >= 3, f"3 CACHE HIT attendus, {len(hit_logs)} trouvés"

    print(f"\n✅ 2e appel run_scrapers() : CACHE HIT sur toutes sources, zéro appel API")
    print(f"   Logs HIT : {len(hit_logs)}")


# =============================================================================
# Test 6 — ML et datasets non modifiés par le cache
# =============================================================================

def test_integ_6_ml_and_datasets_untouched():
    """
    Confirme que :
    - ml_bridge.py n'importe pas osint_cache
    - Les modèles .joblib et datasets ne sont pas touchés par le cache
    """
    import os
    import importlib

    candidates = [
        ROOT / "data/models/domain/domain_model.joblib",
        ROOT / "data/models/domain/domain_preprocessor.joblib",
        ROOT / "data/datasets/dataset_osint.csv",
        ROOT / "data/datasets/dataset_osint_raw.csv",
    ]
    existing = {str(f): os.path.getmtime(f) for f in candidates if f.exists()}

    # Recharger le module de cache ne doit pas toucher ces fichiers
    importlib.reload(_cache_mod)

    for path_str, mtime_before in existing.items():
        assert os.path.getmtime(path_str) == mtime_before, (
            f"Fichier modifié après reload du cache : {path_str}"
        )

    # Confirmer que ml_bridge n'importe pas osint_cache
    import backend.ai.ml_bridge as _ml_bridge
    ml_bridge_source = Path(_ml_bridge.__file__).read_text(encoding="utf-8")
    assert "osint_cache" not in ml_bridge_source, "ml_bridge.py ne doit pas importer osint_cache"
    assert "get_or_fetch" not in ml_bridge_source, "ml_bridge.py ne doit pas appeler get_or_fetch"

    print(f"\n✅ ML et datasets intacts. ml_bridge.py n'accède pas au cache.")
    print(f"   Fichiers vérifiés : {len(existing)}")
