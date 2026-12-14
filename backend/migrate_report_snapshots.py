"""
Migration : création de la table monitoring_report_snapshots.
Exécuter une seule fois : python backend/migrate_report_snapshots.py
"""
from dotenv import load_dotenv
load_dotenv()

from backend.models.database import engine
from sqlalchemy import text

DDL = """
CREATE TABLE IF NOT EXISTS monitoring_report_snapshots (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    report_id       VARCHAR(40) NOT NULL UNIQUE,
    generated_at    TIMESTAMP NOT NULL DEFAULT NOW(),
    period_start    TIMESTAMP,
    period_end      TIMESTAMP NOT NULL,
    count_critical  INTEGER DEFAULT 0,
    count_high      INTEGER DEFAULT 0,
    count_medium    INTEGER DEFAULT 0,
    count_low       INTEGER DEFAULT 0,
    count_unknown   INTEGER DEFAULT 0,
    total_targets   INTEGER DEFAULT 0,
    avg_score       FLOAT,
    escalation_count INTEGER DEFAULT 0,
    alert_count      INTEGER DEFAULT 0,
    new_target_count INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_monitoring_snapshots_generated_at
    ON monitoring_report_snapshots (generated_at);
"""

with engine.connect() as conn:
    conn.execute(text(DDL))
    conn.commit()
    print("Table monitoring_report_snapshots créée (ou déjà existante).")
