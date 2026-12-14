"""Migration : table action_plan_items pour le suivi persistant du plan d'action."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from backend.models.database import engine
from sqlalchemy import text

SQL = """
CREATE TABLE IF NOT EXISTS action_plan_items (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    investigation_id UUID NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
    organization_id  UUID REFERENCES organizations(id),
    item_index       INTEGER NOT NULL,
    status           VARCHAR(20) NOT NULL DEFAULT 'todo',
    updated_at       TIMESTAMP NOT NULL DEFAULT now(),
    updated_by       UUID REFERENCES users(id),
    CONSTRAINT uq_action_plan_inv_idx UNIQUE (investigation_id, item_index)
);
CREATE INDEX IF NOT EXISTS ix_action_plan_investigation ON action_plan_items(investigation_id);
"""

if __name__ == "__main__":
    with engine.begin() as conn:
        conn.execute(text(SQL))
    print("✅ Table action_plan_items créée.")
