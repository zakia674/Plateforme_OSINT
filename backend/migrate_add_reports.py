#!/usr/bin/env python3
"""
Migration : ajout des colonnes rapport périodique sur notification_configs.
Idempotent — ne fait rien si les colonnes existent déjà.
Usage : python backend/migrate_add_reports.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.database import engine
from sqlalchemy import text

MIGRATION = """
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'notification_configs' AND column_name = 'report_enabled'
    ) THEN
        ALTER TABLE notification_configs ADD COLUMN report_enabled BOOLEAN DEFAULT FALSE;
        RAISE NOTICE 'Colonne report_enabled ajoutée.';
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'notification_configs' AND column_name = 'report_frequency'
    ) THEN
        ALTER TABLE notification_configs ADD COLUMN report_frequency VARCHAR(20) DEFAULT 'weekly';
        RAISE NOTICE 'Colonne report_frequency ajoutée.';
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'notification_configs' AND column_name = 'report_slack_enabled'
    ) THEN
        ALTER TABLE notification_configs ADD COLUMN report_slack_enabled BOOLEAN DEFAULT FALSE;
        RAISE NOTICE 'Colonne report_slack_enabled ajoutée.';
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'notification_configs' AND column_name = 'last_report_date'
    ) THEN
        ALTER TABLE notification_configs ADD COLUMN last_report_date TIMESTAMP;
        RAISE NOTICE 'Colonne last_report_date ajoutée.';
    END IF;
END
$$;
"""

if __name__ == "__main__":
    with engine.connect() as conn:
        conn.execute(text(MIGRATION))
        conn.commit()
    print("Migration rapports terminée.")
