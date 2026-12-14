"""
Ajoute la table demo_requests pour les demandes de démo depuis la page vitrine.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from backend.models.database import engine
from sqlalchemy import text

SQL = """
CREATE TABLE IF NOT EXISTS demo_requests (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name       VARCHAR(255) NOT NULL,
    company    VARCHAR(255) NOT NULL,
    email      VARCHAR(255) NOT NULL,
    message    TEXT,
    status     VARCHAR(20)  NOT NULL DEFAULT 'nouveau',
    created_at TIMESTAMP    NOT NULL DEFAULT now(),
    updated_at TIMESTAMP    NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_demo_requests_status     ON demo_requests(status);
CREATE INDEX IF NOT EXISTS ix_demo_requests_created_at ON demo_requests(created_at DESC);
"""

if __name__ == "__main__":
    with engine.begin() as conn:
        conn.execute(text(SQL))
    print("✅ Table demo_requests créée.")
