#!/usr/bin/env python3
"""
Migration : ajoute la colonne ai_analysis (JSON) sur la table investigations.
Idempotent — ne fait rien si la colonne existe déjà.
Usage : python backend/migrate_add_ai_analysis.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.database import engine
from sqlalchemy import text

MIGRATION_SQL = """
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'investigations'
          AND column_name = 'ai_analysis'
    ) THEN
        ALTER TABLE investigations ADD COLUMN ai_analysis JSONB;
        RAISE NOTICE 'Colonne ai_analysis ajoutée.';
    ELSE
        RAISE NOTICE 'Colonne ai_analysis déjà présente — rien à faire.';
    END IF;
END
$$;
"""

if __name__ == "__main__":
    print("🗄️  Migration : ajout colonne ai_analysis sur investigations…")
    try:
        with engine.connect() as conn:
            conn.execute(text(MIGRATION_SQL))
            conn.commit()
        print("✅ Migration terminée.")
    except Exception as e:
        print(f"❌ Erreur migration : {e}")
        sys.exit(1)
