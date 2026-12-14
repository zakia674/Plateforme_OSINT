#!/usr/bin/env python3
"""
Migration : tables ioc_nodes et ioc_edges pour le graphe IOC centré.
Idempotent — ne fait rien si les tables existent déjà.
Usage : python backend/migrate_ioc_graph.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.database import engine
from sqlalchemy import text

MIGRATION = """
-- Table ioc_nodes
CREATE TABLE IF NOT EXISTS ioc_nodes (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    value               VARCHAR(512) NOT NULL,
    node_type           VARCHAR(20)  NOT NULL,
    risk_level          VARCHAR(20),
    risk_score          FLOAT,
    last_investigation_id UUID REFERENCES investigations(id),
    asn                 VARCHAR(20),
    org                 VARCHAR(255),
    first_seen_at       TIMESTAMP NOT NULL DEFAULT NOW(),
    last_seen_at        TIMESTAMP NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ioc_node_value UNIQUE (value)
);
CREATE INDEX IF NOT EXISTS ix_ioc_nodes_value    ON ioc_nodes(value);
CREATE INDEX IF NOT EXISTS ix_ioc_nodes_type     ON ioc_nodes(node_type);
CREATE INDEX IF NOT EXISTS ix_ioc_nodes_level    ON ioc_nodes(risk_level);
CREATE INDEX IF NOT EXISTS ix_ioc_nodes_asn      ON ioc_nodes(asn);

-- Ajout des colonnes asn/org si la table existe déjà (idempotent)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ioc_nodes' AND column_name='asn') THEN
        ALTER TABLE ioc_nodes ADD COLUMN asn VARCHAR(20);
        CREATE INDEX IF NOT EXISTS ix_ioc_nodes_asn ON ioc_nodes(asn);
        RAISE NOTICE 'Colonne asn ajoutée sur ioc_nodes.';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_name='ioc_nodes' AND column_name='org') THEN
        ALTER TABLE ioc_nodes ADD COLUMN org VARCHAR(255);
        RAISE NOTICE 'Colonne org ajoutée sur ioc_nodes.';
    END IF;
END
$$;

-- Table ioc_edges
CREATE TABLE IF NOT EXISTS ioc_edges (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_node_id      UUID NOT NULL REFERENCES ioc_nodes(id) ON DELETE CASCADE,
    target_node_id      UUID NOT NULL REFERENCES ioc_nodes(id) ON DELETE CASCADE,
    relation_type       VARCHAR(100) NOT NULL,
    source_data         VARCHAR(100) NOT NULL,
    investigation_id    UUID REFERENCES investigations(id),
    discovered_at       TIMESTAMP NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_ioc_edge UNIQUE (source_node_id, target_node_id, relation_type, source_data)
);
CREATE INDEX IF NOT EXISTS ix_ioc_edges_source ON ioc_edges(source_node_id);
CREATE INDEX IF NOT EXISTS ix_ioc_edges_target ON ioc_edges(target_node_id);
"""

if __name__ == "__main__":
    with engine.connect() as conn:
        conn.execute(text(MIGRATION))
        conn.commit()
    print("Migration ioc_graph terminée — tables ioc_nodes et ioc_edges créées.")
