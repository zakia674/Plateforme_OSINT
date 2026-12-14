"""
backend/tests/test_osint_cache.py
==================================
Tests du cache OSINT TTL.

Scénarios couverts :
  1. Première analyse → API appelée + cache créé (CACHE MISS)
  2. Deuxième analyse de la même cible → CACHE HIT + aucun appel API
  3. Cache expiré → CACHE STALE + tentative refresh
  4. API indisponible avec ancien cache → résultat conservé + status STALE
  5. API indisponible sans cache → None + status UNAVAILABLE
  6. Vérifier que ML et datasets ne sont pas touchés
  7. get_cache_status helper
  8. invalidate
  9. purge_expired

Stratégie :
  - SQLite en mémoire avec une table OsintCache minimale
    (UUID → String pour compatibilité SQLite)
  - Pas de pytest-asyncio requis : asyncio.run() sur les coroutines
  - Pas de Base.metadata.create_all (évite UUID PostgreSQL sur les autres tables)

Usage :
  venv\\Scripts\\python.exe -m pytest backend/tests/test_osint_cache.py -v
"""

import sys
import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, Column, String, JSON, DateTime, text
from sqlalchemy.orm import sessionmaker, declarative_base

# ── sys.path : racine du projet ───────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Modèle SQLite minimal pour OsintCache ────────────────────────────────────
# On redéfinit le modèle ici avec String au lieu de UUID(as_uuid=True)
# pour que SQLite en mémoire fonctionne — sans toucher au modèle de production.
_TestBase = declarative_base()


class _OsintCacheSQLite(_TestBase):
    """Version SQLite du modèle OsintCache — tests uniquement."""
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


# ── Imports du service à tester ───────────────────────────────────────────────
# On patche OsintCache pour que le service utilise notre modèle SQLite.
import backend.services.osint_cache as _cache_mod

_orig_OsintCache = _cache_mod.OsintCache   # sauvegarder pour test_6


def _now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ── Fixture : session SQLite isolée par test ─────────────────────────────────

@pytest.fixture(autouse=True)
def patch_osint_cache_model():
    """Remplace OsintCache dans le module de service par la version SQLite."""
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


# ── Helpers ───────────────────────────────────────────────────────────────────

def _insert(db, target, target_type, source, result, status, expires_delta_s=86400):
    """Insère directement une entrée cache (contourne l'upsert PostgreSQL)."""
    now     = _now_utc()
    expires = now + timedelta(seconds=expires_delta_s)
    entry   = _OsintCacheSQLite(
        id          = str(uuid.uuid4()),
        target      = target,
        target_type = target_type,
        source      = source,
        result_json = result,
        fetched_at  = now,
        expires_at  = expires,
        status      = status,
        created_at  = now,
        updated_at  = now,
    )
    db.add(entry)
    db.commit()
    return entry


def _upsert_sqlite(db, target, target_type, source, result_json, status):
    """Upsert compatible SQLite (mock de _cache_mod._upsert pour les tests)."""
    entry = _cache_mod._lookup(db, target, target_type, source)
    now   = _now_utc()
    if entry:
        entry.result_json = result_json
        entry.status      = status
        entry.fetched_at  = now
        entry.expires_at  = now + timedelta(seconds=86400)
        entry.updated_at  = now
    else:
        entry = _OsintCacheSQLite(
            id          = str(uuid.uuid4()),
            target      = target,
            target_type = target_type,
            source      = source,
            result_json = result_json,
            fetched_at  = now,
            expires_at  = now + timedelta(seconds=86400),
            status      = status,
            created_at  = now,
            updated_at  = now,
        )
        db.add(entry)
    db.commit()
    return entry


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_1_cache_miss_calls_api_and_saves(db):
    """CACHE MISS : API appelée + résultat sauvegardé."""
    api_result = {"status": "success", "data": {"malicious": 3}}
    call_count = [0]

    async def mock_fetcher():
        call_count[0] += 1
        return api_result

    with patch.object(_cache_mod, "_upsert", side_effect=_upsert_sqlite):
        result, status = asyncio.run(
            _cache_mod.get_or_fetch(db, "1.2.3.4", "ip", "virustotal", mock_fetcher())
        )

    assert call_count[0] == 1,             "L'API doit être appelée une fois"
    assert status         == _cache_mod.STATUS_FRESH
    assert result         == api_result
    entry = _cache_mod._lookup(db, "1.2.3.4", "ip", "virustotal")
    assert entry is not None
    assert entry.status == _cache_mod.STATUS_FRESH


def test_2_cache_hit_no_api_call(db):
    """CACHE HIT : aucun appel API, résultat depuis le cache."""
    cached = {"status": "success", "data": {"malicious": 3}}
    _insert(db, "1.2.3.4", "ip", "virustotal", cached, _cache_mod.STATUS_FRESH)

    call_count = [0]

    async def mock_fetcher():
        call_count[0] += 1
        return {"status": "success", "data": {"malicious": 99}}

    # Passe le callable directement (pas d'instanciation de coroutine inutile)
    result, status = asyncio.run(
        _cache_mod.get_or_fetch(db, "1.2.3.4", "ip", "virustotal", mock_fetcher)
    )

    assert call_count[0] == 0,             "Aucun appel API (HIT)"
    assert status         == _cache_mod.STATUS_FRESH
    assert result         == cached


def test_3_stale_cache_triggers_refresh(db):
    """CACHE STALE : cache expiré → refresh."""
    old_result = {"status": "success", "data": {"malicious": 1}}
    new_result = {"status": "success", "data": {"malicious": 5}}
    _insert(db, "5.6.7.8", "ip", "abuseipdb", old_result, _cache_mod.STATUS_FRESH, -3600)

    call_count = [0]

    async def mock_fetcher():
        call_count[0] += 1
        return new_result

    with patch.object(_cache_mod, "_upsert", side_effect=_upsert_sqlite):
        result, status = asyncio.run(
            _cache_mod.get_or_fetch(db, "5.6.7.8", "ip", "abuseipdb", mock_fetcher())
        )

    assert call_count[0] == 1,             "L'API rappelée pour refresh"
    assert status         == _cache_mod.STATUS_FRESH
    assert result         == new_result


def test_4_unavailable_api_keeps_stale_result(db):
    """API indisponible avec ancien cache → STALE conservé. API ≠ bénin."""
    old_result = {"status": "success", "data": {"otx_risk_score": 80}}
    _insert(db, "9.10.11.12", "ip", "alienvault_otx", old_result, _cache_mod.STATUS_FRESH, -1)

    async def failing_fetcher():
        raise ConnectionError("API quota exceeded")

    result, status = asyncio.run(
        _cache_mod.get_or_fetch(db, "9.10.11.12", "ip", "alienvault_otx", failing_fetcher())
    )

    assert status == _cache_mod.STATUS_STALE,  "STALE quand API indisponible avec cache"
    assert result == old_result,               "Ancien résultat conservé"
    assert result is not None,                 "API indisponible ≠ None/bénin"


def test_5_unavailable_api_no_cache_returns_none(db):
    """API indisponible sans cache → None + UNAVAILABLE."""
    async def failing_fetcher():
        raise ConnectionError("API timeout")

    with patch.object(_cache_mod, "_upsert", side_effect=_upsert_sqlite):
        result, status = asyncio.run(
            _cache_mod.get_or_fetch(
                db, "100.200.300.400", "ip", "virustotal", failing_fetcher()
            )
        )

    assert result is None,                          "None si API indisponible + aucun cache"
    assert status == _cache_mod.STATUS_UNAVAILABLE


def test_6_ml_and_datasets_untouched():
    """Vérifier que les fichiers ML et datasets ne sont pas modifiés par le cache."""
    import os
    candidates = [
        ROOT / "data/models/ip_best_model_tuned.joblib",
        ROOT / "data/models/ip_best_model.joblib",
        ROOT / "data/models/domain/domain_model.joblib",
        ROOT / "data/processed/ip_ml_features.csv",
        ROOT / "data/datasets/dataset_osint.csv",
        ROOT / "data/datasets/dataset_osint_raw.csv",
    ]
    before = {str(f): os.path.getmtime(f) for f in candidates if f.exists()}

    # Importer le service ne doit pas toucher ces fichiers
    import importlib
    importlib.reload(_cache_mod)

    for path_str, mtime_before in before.items():
        assert os.path.getmtime(path_str) == mtime_before, (
            f"Fichier modifié par le cache : {path_str}"
        )


def test_7_cache_status_helper(db):
    """get_cache_status retourne le bon statut pour chaque source."""
    _insert(db, "example.com", "domain", "virustotal", {"ok": 1}, _cache_mod.STATUS_FRESH)
    _insert(db, "example.com", "domain", "abuseipdb",  {"ok": 2}, _cache_mod.STATUS_FRESH, -1)

    statuses = _cache_mod.get_cache_status(
        db, "example.com", "domain", ["virustotal", "abuseipdb", "alienvault_otx"]
    )
    assert statuses["virustotal"]     == _cache_mod.STATUS_FRESH
    assert statuses["abuseipdb"]      == _cache_mod.STATUS_STALE
    assert statuses["alienvault_otx"] == "miss"


def test_8_invalidate(db):
    """invalidate() supprime les entrées et retourne le compte."""
    _insert(db, "bad.com", "domain", "virustotal", {"x": 1}, _cache_mod.STATUS_FRESH)
    _insert(db, "bad.com", "domain", "abuseipdb",  {"x": 2}, _cache_mod.STATUS_FRESH)

    deleted = _cache_mod.invalidate(db, "bad.com", "domain")
    assert deleted == 2
    assert _cache_mod._lookup(db, "bad.com", "domain", "virustotal") is None
    assert _cache_mod._lookup(db, "bad.com", "domain", "abuseipdb")  is None


def test_9_purge_expired(db):
    """purge_expired() supprime STALE/UNAVAILABLE anciens, garde FRESH."""
    now = _now_utc()

    # Entrée STALE de 8 jours → doit être purgée
    old = _OsintCacheSQLite(
        id="stale-old", target="old.com", target_type="domain", source="virustotal",
        result_json=None, fetched_at=now,
        expires_at=now - timedelta(days=8),
        status=_cache_mod.STATUS_STALE,
        created_at=now - timedelta(days=8),
        updated_at=now - timedelta(days=8),
    )
    db.add(old)

    # Entrée FRESH récente → ne doit PAS être purgée
    fresh = _OsintCacheSQLite(
        id="fresh-new", target="new.com", target_type="domain", source="virustotal",
        result_json={"ok": True}, fetched_at=now,
        expires_at=now + timedelta(days=1),
        status=_cache_mod.STATUS_FRESH,
        created_at=now, updated_at=now,
    )
    db.add(fresh)
    db.commit()

    deleted = _cache_mod.purge_expired(db)
    assert deleted == 1
    assert _cache_mod._lookup(db, "old.com", "domain", "virustotal") is None
    assert _cache_mod._lookup(db, "new.com", "domain", "virustotal") is not None
