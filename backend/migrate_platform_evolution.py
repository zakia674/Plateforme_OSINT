#!/usr/bin/env python3
"""
Migration : platform-evolution
Ajoute les colonnes et tables nécessaires pour :
  - Historique et évolution du risque
  - Corrélation entre IOC
  - Monitoring multi-cibles et alertes
  - Notifications multi-canaux

Idempotent — ne fait rien si les colonnes/tables existent déjà.
Usage : python backend/migrate_platform_evolution.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.database import engine
from sqlalchemy import text

# ---------------------------------------------------------------------------
# 1. Modifications de la table investigations existante
# ---------------------------------------------------------------------------
MIGRATION_INVESTIGATIONS = """
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'investigations' AND column_name = 'risk_level'
    ) THEN
        ALTER TABLE investigations ADD COLUMN risk_level VARCHAR(20);
        RAISE NOTICE 'Colonne risk_level ajoutée sur investigations.';
    ELSE
        RAISE NOTICE 'Colonne risk_level déjà présente.';
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'investigations' AND column_name = 'target_normalized'
    ) THEN
        ALTER TABLE investigations ADD COLUMN target_normalized VARCHAR(255);
        RAISE NOTICE 'Colonne target_normalized ajoutée sur investigations.';
    ELSE
        RAISE NOTICE 'Colonne target_normalized déjà présente.';
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS idx_investigations_target_normalized
    ON investigations(target_normalized);
"""

# ---------------------------------------------------------------------------
# 2. Nouvelle table target_history
# ---------------------------------------------------------------------------
MIGRATION_TARGET_HISTORY = """
CREATE TABLE IF NOT EXISTS target_history (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    target_normalized   VARCHAR(255) NOT NULL UNIQUE,
    target_type         VARCHAR(50)  NOT NULL,
    first_seen_at       TIMESTAMP    NOT NULL DEFAULT NOW(),
    last_seen_at        TIMESTAMP    NOT NULL DEFAULT NOW(),
    investigation_count INTEGER      NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_target_history_normalized
    ON target_history(target_normalized);
"""

# ---------------------------------------------------------------------------
# 3. Nouvelle table monitored_targets
# ---------------------------------------------------------------------------
MIGRATION_MONITORED_TARGETS = """
CREATE TABLE IF NOT EXISTS monitored_targets (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    target_normalized     VARCHAR(255) NOT NULL UNIQUE,
    target_type           VARCHAR(50)  NOT NULL,
    target_value          VARCHAR(255) NOT NULL,
    status                VARCHAR(20)  NOT NULL DEFAULT 'active',
    check_interval_hours  INTEGER      NOT NULL DEFAULT 24,
    last_checked_at       TIMESTAMP,
    next_check_at         TIMESTAMP,
    baseline_score        FLOAT,
    last_score            FLOAT,
    last_investigation_id UUID REFERENCES investigations(id),
    activated_at          TIMESTAMP    NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_monitored_targets_status
    ON monitored_targets(status);
"""

# ---------------------------------------------------------------------------
# 4. Nouvelle table monitoring_alerts
# ---------------------------------------------------------------------------
MIGRATION_MONITORING_ALERTS = """
CREATE TABLE IF NOT EXISTS monitoring_alerts (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    monitored_target_id  UUID        NOT NULL REFERENCES monitored_targets(id) ON DELETE CASCADE,
    investigation_id     UUID        REFERENCES investigations(id),
    severity             VARCHAR(20) NOT NULL,
    event_type           VARCHAR(50) NOT NULL,
    title                VARCHAR(255) NOT NULL,
    description          TEXT,
    previous_score       FLOAT,
    current_score        FLOAT,
    previous_level       VARCHAR(20),
    current_level        VARCHAR(20),
    is_read              BOOLEAN     NOT NULL DEFAULT FALSE,
    notified_channels    JSONB,
    created_at           TIMESTAMP   NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_monitoring_alerts_target
    ON monitoring_alerts(monitored_target_id);
CREATE INDEX IF NOT EXISTS idx_monitoring_alerts_created
    ON monitoring_alerts(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_monitoring_alerts_unread
    ON monitoring_alerts(is_read) WHERE is_read = FALSE;
"""

# ---------------------------------------------------------------------------
# 5. Nouvelle table ioc_relations
# ---------------------------------------------------------------------------
MIGRATION_IOC_RELATIONS = """
CREATE TABLE IF NOT EXISTS ioc_relations (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    investigation_id UUID         NOT NULL REFERENCES investigations(id),
    source_ioc       VARCHAR(255) NOT NULL,
    source_type      VARCHAR(50)  NOT NULL,
    target_ioc       VARCHAR(255) NOT NULL,
    target_type      VARCHAR(50)  NOT NULL,
    relation_type    VARCHAR(100) NOT NULL,
    osint_source     VARCHAR(100) NOT NULL,
    created_at       TIMESTAMP    NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ioc_source  ON ioc_relations(source_ioc);
CREATE INDEX IF NOT EXISTS idx_ioc_target  ON ioc_relations(target_ioc);
CREATE INDEX IF NOT EXISTS idx_ioc_investigation ON ioc_relations(investigation_id);
"""

# ---------------------------------------------------------------------------
# 6. Nouvelle table notification_configs
# ---------------------------------------------------------------------------
MIGRATION_NOTIFICATION_CONFIGS = """
CREATE TABLE IF NOT EXISTS notification_configs (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email_enabled      BOOLEAN     NOT NULL DEFAULT FALSE,
    email_address      VARCHAR(255),
    smtp_host          VARCHAR(255),
    smtp_port          INTEGER              DEFAULT 587,
    smtp_user          VARCHAR(255),
    smtp_password_enc  TEXT,
    slack_enabled      BOOLEAN     NOT NULL DEFAULT FALSE,
    slack_webhook_enc  TEXT,
    slack_min_severity VARCHAR(20)          DEFAULT 'critical',
    updated_at         TIMESTAMP   NOT NULL DEFAULT NOW()
);
"""

MIGRATIONS = [
    ("modifications investigations", MIGRATION_INVESTIGATIONS),
    ("table target_history",          MIGRATION_TARGET_HISTORY),
    ("table monitored_targets",       MIGRATION_MONITORED_TARGETS),
    ("table monitoring_alerts",       MIGRATION_MONITORING_ALERTS),
    ("table ioc_relations",           MIGRATION_IOC_RELATIONS),
    ("table notification_configs",    MIGRATION_NOTIFICATION_CONFIGS),
]

if __name__ == "__main__":
    print("🗄️  Migration platform-evolution…")
    try:
        with engine.connect() as conn:
            for label, sql in MIGRATIONS:
                print(f"  ▶ {label}…")
                conn.execute(text(sql))
            conn.commit()
        print("✅ Migration platform-evolution terminée.")
    except Exception as e:
        print(f"❌ Erreur migration : {e}")
        sys.exit(1)
