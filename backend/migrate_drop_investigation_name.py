#!/usr/bin/env python3
"""
Migration : suppression de la colonne 'name' de la table investigations.
Idempotent — ne fait rien si la colonne n'existe pas.
Usage : python backend/migrate_drop_investigation_name.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.database import engine
from sqlalchemy import text

SQL = """
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'investigations' AND column_name = 'name'
    ) THEN
        ALTER TABLE investigations DROP COLUMN name;
        RAISE NOTICE 'Colonne name supprimee de investigations.';
    ELSE
        RAISE NOTICE 'Colonne name deja absente.';
    END IF;
END
$$;
"""

if __name__ == "__main__":
    print("Migration : suppression colonne name...")
    try:
        with engine.connect() as conn:
            conn.execute(text(SQL))
            conn.commit()
        print("Migration terminee.")
    except Exception as e:
        print(f"Erreur : {e}")
        sys.exit(1)
