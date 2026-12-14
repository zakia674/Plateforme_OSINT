#!/usr/bin/env python3
"""
Migration : osint_cache
Crée la table osint_cache pour le cache TTL OSINT.

Idempotent — ne fait rien si la table existe déjà.
Usage : python backend/migrate_osint_cache.py

Règles :
  ✅ Ne touche pas aux tables ML ni aux datasets d'entraînement
  ✅ Peut être relancé sans danger
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.database import engine
from sqlalchemy import text

MIGRATION_SQL = """
-- Table de cache TTL OSINT
CREATE TABLE IF NOT EXISTS osint_cache (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    target        VARCHAR(512)  NOT NULL,
    target_type   VARCHAR(50)   NOT NULL,
    source        VARCHAR(100)  NOT NULL,
    result_json   JSONB,
    fetched_at    TIMESTAMP     NOT NULL DEFAULT NOW(),
    expires_at    TIMESTAMP     NOT NULL,
    status        VARCHAR(20)   NOT NULL DEFAULT 'fresh',
    created_at    TIMESTAMP     NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMP     NOT NULL DEFAULT NOW()
);

-- Contrainte d'unicité (target, target_type, source)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_indexes
        WHERE tablename = 'osint_cache'
          AND indexname  = 'uq_osint_cache_target_source'
    ) THEN
        CREATE UNIQUE INDEX uq_osint_cache_target_source
            ON osint_cache (target, target_type, source);
    END IF;
END $$;

-- Index sur expires_at pour les purges et lookups rapides
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_indexes
        WHERE tablename = 'osint_cache'
          AND indexname  = 'ix_osint_cache_expires_at'
    ) THEN
        CREATE INDEX ix_osint_cache_expires_at ON osint_cache (expires_at);
    END IF;
END $$;

-- Index sur (status, updated_at) pour la purge des entrées expirées
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_indexes
        WHERE tablename = 'osint_cache'
          AND indexname  = 'ix_osint_cache_status_updated'
    ) THEN
        CREATE INDEX ix_osint_cache_status_updated
            ON osint_cache (status, updated_at);
    END IF;
END $$;
"""


def run_migration() -> None:
    print("=" * 55)
    print("Migration : osint_cache")
    print("=" * 55)

    with engine.connect() as conn:
        conn.execute(text(MIGRATION_SQL))
        conn.commit()

    print("✅ Table osint_cache créée (ou déjà existante).")
    print("✅ Index uq_osint_cache_target_source — OK")
    print("✅ Index ix_osint_cache_expires_at    — OK")
    print("✅ Index ix_osint_cache_status_updated — OK")
    print()
    print("Aucune table ML ni dataset d'entraînement modifié.")


if __name__ == "__main__":
    run_migration()
