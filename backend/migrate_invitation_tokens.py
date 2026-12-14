"""Migration : table invitation_tokens + colonne pending sur users."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from backend.models.database import engine
from sqlalchemy import text

SQL = """
CREATE TABLE IF NOT EXISTS invitation_tokens (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    token      VARCHAR(128) NOT NULL UNIQUE,
    user_id    UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    org_id     UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    expires_at TIMESTAMP NOT NULL,
    used_at    TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_invitation_tokens_token ON invitation_tokens(token);
CREATE INDEX IF NOT EXISTS ix_invitation_tokens_user  ON invitation_tokens(user_id);
"""

if __name__ == "__main__":
    with engine.begin() as conn:
        conn.execute(text(SQL))
    print("✅ Table invitation_tokens créée.")
