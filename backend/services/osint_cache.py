"""
backend/services/osint_cache.py
================================
Service de cache TTL pour les résultats OSINT.

Architecture : OSINTManager → OsintCacheService → APIs externes (VT, AbuseIPDB, OTX…)

Flux :
  get_or_fetch(target, type, source, fetcher_fn)
    ├── Lookup DB → FRESH  : retourne result_json sans appel API  [CACHE HIT]
    ├── Lookup DB → absent : appelle fetcher_fn, sauvegarde       [CACHE MISS]
    ├── Lookup DB → STALE  : tente refresh via fetcher_fn         [CACHE STALE]
    │     ├── refresh OK   : met à jour l'entrée → FRESH          [API CALL + CACHE SAVE]
    │     └── refresh KO   : conserve ancien résultat → STALE     [API UNAVAILABLE]
    └── Absent + fetcher KO: retourne None → UNAVAILABLE          [API UNAVAILABLE]

Règles fondamentales :
  ✅ API indisponible ≠ résultat bénin  → on retourne None, jamais 0
  ✅ Le pipeline ML n'est JAMAIS modifié par ce service
  ✅ dataset_osint.csv / dataset_osint_raw.csv restent inchangés
  ✅ Transparent pour le reste de l'application (même format de retour)
"""

from __future__ import annotations

import inspect
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional, Tuple

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from backend.models.models import OsintCache

logger = logging.getLogger(__name__)

# ── TTL par source (secondes) ────────────────────────────────────────────────
TTL_SECONDS: Dict[str, int] = {
    "virustotal"    : 86_400,   # 24 h
    "abuseipdb"     : 86_400,   # 24 h
    "alienvault_otx": 86_400,   # 24 h
    "shodan"        : 86_400,   # 24 h
    "urlhaus"       : 86_400,   # 24 h
    "whois"         : 86_400,   # 24 h
    "_default"      : 86_400,
}

STATUS_FRESH       = "fresh"
STATUS_STALE       = "stale"
STATUS_UNAVAILABLE = "unavailable"


def _now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _ttl_for(source: str) -> int:
    return TTL_SECONDS.get(source, TTL_SECONDS["_default"])


# ── Lecture ───────────────────────────────────────────────────────────────────

def _lookup(
    db: Session,
    target: str,
    target_type: str,
    source: str,
) -> Optional[OsintCache]:
    return (
        db.query(OsintCache)
        .filter(
            OsintCache.target      == target,
            OsintCache.target_type == target_type,
            OsintCache.source      == source,
        )
        .first()
    )


def _is_fresh(entry: OsintCache) -> bool:
    return _now_utc() < entry.expires_at


# ── Écriture ─────────────────────────────────────────────────────────────────

def _upsert(
    db: Session,
    target: str,
    target_type: str,
    source: str,
    result_json: Any,
    status: str,
) -> OsintCache:
    now     = _now_utc()
    expires = now + timedelta(seconds=_ttl_for(source))

    stmt = (
        pg_insert(OsintCache)
        .values(
            target      = target,
            target_type = target_type,
            source      = source,
            result_json = result_json,
            fetched_at  = now,
            expires_at  = expires,
            status      = status,
            created_at  = now,
            updated_at  = now,
        )
        .on_conflict_do_update(
            index_elements=["target", "target_type", "source"],
            set_={
                "result_json": result_json,
                "fetched_at" : now,
                "expires_at" : expires,
                "status"     : status,
                "updated_at" : now,
            },
        )
    )
    db.execute(stmt)
    db.commit()
    return _lookup(db, target, target_type, source)


def _mark_stale(db: Session, entry: OsintCache) -> None:
    entry.status     = STATUS_STALE
    entry.updated_at = _now_utc()
    db.commit()


# ── Appel du fetcher (coroutine ou callable) ─────────────────────────────────

async def _invoke(fetcher: Any) -> Any:
    """
    Invoque `fetcher` qu'il soit :
      - une coroutine déjà instanciée  (ex: scraper.process(ip))
      - un callable async              (ex: lambda: scraper.process(ip))
      - un callable sync               (rare, cas de test)
    """
    if inspect.isawaitable(fetcher):
        return await fetcher
    result = fetcher()
    if inspect.isawaitable(result):
        return await result
    return result


# ── Point d'entrée principal ─────────────────────────────────────────────────

async def get_or_fetch(
    db: Session,
    target: str,
    target_type: str,
    source: str,
    fetcher: Any,
) -> Tuple[Any, str]:
    """
    Récupère le résultat OSINT depuis le cache ou via l'API.

    Args:
        db          : session SQLAlchemy active
        target      : valeur de la cible (IP, domaine, URL…)
        target_type : "ip" | "domain" | "url" | …
        source      : "virustotal" | "abuseipdb" | "alienvault_otx" | …
        fetcher     : coroutine déjà créée  OU  callable → coroutine

    Returns:
        (result, cache_status)
        result peut être None si l'API est indisponible et aucun cache n'existe.

    Garantie : API indisponible ≠ résultat bénin. None = données inconnues.
    """
    entry = _lookup(db, target, target_type, source)

    # ── CACHE HIT ─────────────────────────────────────────────────────────────
    if entry and _is_fresh(entry):
        logger.info("[CACHE HIT]  target=%s  source=%s", target, source)
        return entry.result_json, STATUS_FRESH

    # ── CACHE STALE ───────────────────────────────────────────────────────────
    if entry and not _is_fresh(entry):
        logger.info(
            "[CACHE STALE]  target=%s  source=%s — tentative refresh", target, source
        )
        _mark_stale(db, entry)
        try:
            logger.info("[API CALL]  target=%s  source=%s", target, source)
            fresh_result = await _invoke(fetcher)
            updated = _upsert(db, target, target_type, source, fresh_result, STATUS_FRESH)
            logger.info("[CACHE SAVE]  target=%s  source=%s", target, source)
            return updated.result_json, STATUS_FRESH
        except Exception as exc:
            logger.warning(
                "[API UNAVAILABLE]  target=%s  source=%s — conserve STALE : %s",
                target, source, exc,
            )
            return entry.result_json, STATUS_STALE

    # ── CACHE MISS ────────────────────────────────────────────────────────────
    logger.info("[CACHE MISS]  target=%s  source=%s", target, source)
    try:
        logger.info("[API CALL]  target=%s  source=%s", target, source)
        result = await _invoke(fetcher)
        _upsert(db, target, target_type, source, result, STATUS_FRESH)
        logger.info("[CACHE SAVE]  target=%s  source=%s", target, source)
        return result, STATUS_FRESH
    except Exception as exc:
        logger.warning(
            "[API UNAVAILABLE]  target=%s  source=%s — aucun cache : %s",
            target, source, exc,
        )
        _upsert(db, target, target_type, source, None, STATUS_UNAVAILABLE)
        return None, STATUS_UNAVAILABLE


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_cache_status(
    db: Session,
    target: str,
    target_type: str,
    sources: list,
) -> Dict[str, str]:
    """Retourne le statut cache de chaque source pour une cible."""
    result = {}
    for source in sources:
        entry = _lookup(db, target, target_type, source)
        if entry is None:
            result[source] = "miss"
        elif _is_fresh(entry):
            result[source] = STATUS_FRESH
        else:
            result[source] = STATUS_STALE
    return result


def invalidate(
    db: Session,
    target: str,
    target_type: str,
    source: Optional[str] = None,
) -> int:
    """Invalide le cache pour une cible (toutes les sources ou une seule)."""
    q = db.query(OsintCache).filter(
        OsintCache.target      == target,
        OsintCache.target_type == target_type,
    )
    if source:
        q = q.filter(OsintCache.source == source)
    count = q.count()
    q.delete(synchronize_session=False)
    db.commit()
    logger.info("[CACHE INVALIDATE]  target=%s  source=%s  deleted=%d", target, source or "*", count)
    return count


def purge_expired(db: Session) -> int:
    """Supprime les entrées STALE/UNAVAILABLE de plus de 7 jours."""
    cutoff = _now_utc() - timedelta(days=7)
    q = db.query(OsintCache).filter(
        OsintCache.status.in_([STATUS_STALE, STATUS_UNAVAILABLE]),
        OsintCache.updated_at < cutoff,
    )
    count = q.count()
    q.delete(synchronize_session=False)
    db.commit()
    logger.info("[CACHE PURGE]  deleted=%d", count)
    return count
