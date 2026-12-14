"""
Migration multi-tenant.

Actions :
1. Crée les tables organizations et users
2. Ajoute organization_id sur toutes les tables métier
3. Crée l'organisation "Demo" et un compte SUPERADMIN
4. Rattache toutes les données existantes à l'organisation Demo
5. Crée la contrainte UNIQUE uq_monitored_target_org (remplace l'ancienne)
6. Crée la contrainte UNIQUE uq_target_history_org_target
7. Crée la contrainte UNIQUE uq_ioc_node_org_value (remplace l'ancienne)

Exécuter UNE seule fois :
  python backend/migrate_multitenancy.py

Variables d'environnement requises :
  SUPERADMIN_EMAIL    (défaut : admin@platform.local)
  SUPERADMIN_PASSWORD (défaut : ChangeMe123! — à changer impérativement)
  DEMO_ORG_NAME       (défaut : Demo)
"""
from dotenv import load_dotenv
load_dotenv()

import os, sys
from sqlalchemy import text
from backend.models.database import engine
from backend.auth.core import hash_password

SUPERADMIN_EMAIL    = os.environ.get("SUPERADMIN_EMAIL",    "admin@platform.local")
SUPERADMIN_PASSWORD = os.environ.get("SUPERADMIN_PASSWORD", "ChangeMe123!")
DEMO_ORG_NAME       = os.environ.get("DEMO_ORG_NAME",       "Demo")

DDL = """
-- ── 1. Table organizations ────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS organizations (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name       VARCHAR(255) NOT NULL UNIQUE,
    slug       VARCHAR(100) UNIQUE,
    is_active  BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- ── 2. Table users ────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email            VARCHAR(255) NOT NULL UNIQUE,
    hashed_password  TEXT NOT NULL,
    full_name        VARCHAR(255),
    role             VARCHAR(20) NOT NULL DEFAULT 'VIEWER',
    organization_id  UUID REFERENCES organizations(id),
    is_active        BOOLEAN DEFAULT TRUE,
    created_at       TIMESTAMP DEFAULT NOW(),
    last_login_at    TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_users_email ON users(email);
CREATE INDEX IF NOT EXISTS ix_users_org_role ON users(organization_id, role);

-- ── 3. Colonnes organization_id sur les tables métier ────────────────────
ALTER TABLE investigations             ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);
ALTER TABLE alerts                     ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);
ALTER TABLE target_history             ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);
ALTER TABLE monitored_targets          ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);
ALTER TABLE monitoring_alerts          ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);
ALTER TABLE ioc_relations              ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);
ALTER TABLE ioc_nodes                  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);
ALTER TABLE notification_configs       ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);
ALTER TABLE monitoring_report_snapshots ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id);

-- Index sur organization_id pour les requêtes fréquentes
CREATE INDEX IF NOT EXISTS ix_investigations_org_created      ON investigations(organization_id, created_at);
CREATE INDEX IF NOT EXISTS ix_alerts_org                      ON alerts(organization_id);
CREATE INDEX IF NOT EXISTS ix_monitored_targets_org           ON monitored_targets(organization_id);
CREATE INDEX IF NOT EXISTS ix_monitoring_alerts_org           ON monitoring_alerts(organization_id);
CREATE INDEX IF NOT EXISTS ix_ioc_nodes_org                   ON ioc_nodes(organization_id);
CREATE INDEX IF NOT EXISTS ix_notif_configs_org               ON notification_configs(organization_id);
CREATE INDEX IF NOT EXISTS ix_snapshots_org                   ON monitoring_report_snapshots(organization_id);
"""

MIGRATE_DATA = """
-- ── 4. Rattacher les données existantes à l'organisation Demo ─────────────
UPDATE investigations            SET organization_id = :org_id WHERE organization_id IS NULL;
UPDATE alerts                    SET organization_id = :org_id WHERE organization_id IS NULL;
UPDATE target_history            SET organization_id = :org_id WHERE organization_id IS NULL;
UPDATE monitored_targets         SET organization_id = :org_id WHERE organization_id IS NULL;
UPDATE monitoring_alerts         SET organization_id = :org_id WHERE organization_id IS NULL;
UPDATE ioc_relations             SET organization_id = :org_id WHERE organization_id IS NULL;
UPDATE ioc_nodes                 SET organization_id = :org_id WHERE organization_id IS NULL;
UPDATE notification_configs      SET organization_id = :org_id WHERE organization_id IS NULL;
UPDATE monitoring_report_snapshots SET organization_id = :org_id WHERE organization_id IS NULL;
"""

CONSTRAINTS = """
-- ── 5. Contraintes UNIQUE scoped par organisation ─────────────────────────
-- Supprimer l'ancienne contrainte globale sur monitored_targets
ALTER TABLE monitored_targets DROP CONSTRAINT IF EXISTS monitored_targets_target_normalized_key;
CREATE UNIQUE INDEX IF NOT EXISTS uq_monitored_target_org
    ON monitored_targets(organization_id, target_normalized)
    WHERE organization_id IS NOT NULL;

-- target_history : ancienne contrainte globale → scoped
ALTER TABLE target_history DROP CONSTRAINT IF EXISTS target_history_target_normalized_key;
CREATE UNIQUE INDEX IF NOT EXISTS uq_target_history_org_target
    ON target_history(organization_id, target_normalized)
    WHERE organization_id IS NOT NULL;

-- ioc_nodes : ancienne contrainte globale → scoped
ALTER TABLE ioc_nodes DROP CONSTRAINT IF EXISTS ioc_nodes_value_key;
CREATE UNIQUE INDEX IF NOT EXISTS uq_ioc_node_org_value
    ON ioc_nodes(organization_id, value)
    WHERE organization_id IS NOT NULL;

-- notification_configs : une config par organisation
CREATE UNIQUE INDEX IF NOT EXISTS uq_notif_config_org
    ON notification_configs(organization_id)
    WHERE organization_id IS NOT NULL;
"""


def run():
    hashed = hash_password(SUPERADMIN_PASSWORD)

    with engine.connect() as conn:
        # 1-3 : schéma
        print("→ Création des tables organizations + users + colonnes org_id…")
        for stmt in DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                try:
                    conn.execute(text(stmt))
                except Exception as e:
                    print(f"  ⚠ DDL ignoré ({e!s:.80})")
        conn.commit()

        # 4 : créer l'org Demo
        print(f"→ Création de l'organisation '{DEMO_ORG_NAME}'…")
        row = conn.execute(
            text("SELECT id FROM organizations WHERE name = :n"),
            {"n": DEMO_ORG_NAME},
        ).fetchone()
        if row:
            org_id = row[0]
            print(f"  Organisation existante : {org_id}")
        else:
            row = conn.execute(
                text("""INSERT INTO organizations(name, slug) VALUES(:n, :s) RETURNING id"""),
                {"n": DEMO_ORG_NAME, "s": DEMO_ORG_NAME.lower().replace(" ", "-")[:50]},
            ).fetchone()
            org_id = row[0]
            conn.commit()
            print(f"  Organisation créée : {org_id}")

        # 5 : créer le SUPERADMIN
        print(f"→ Création du SUPERADMIN ({SUPERADMIN_EMAIL})…")
        exists = conn.execute(
            text("SELECT id FROM users WHERE email = :e"),
            {"e": SUPERADMIN_EMAIL},
        ).fetchone()
        if exists:
            print(f"  SUPERADMIN existant : {exists[0]}")
        else:
            conn.execute(
                text("""INSERT INTO users(email, hashed_password, role, is_active)
                        VALUES(:e, :p, 'SUPERADMIN', TRUE)"""),
                {"e": SUPERADMIN_EMAIL, "p": hashed},
            )
            conn.commit()
            print(f"  SUPERADMIN créé.")

        # 6 : rattacher les données existantes
        print("→ Rattachement des données existantes à l'organisation Demo…")
        for stmt in MIGRATE_DATA.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                try:
                    result = conn.execute(text(stmt), {"org_id": org_id})
                    if result.rowcount:
                        print(f"  {result.rowcount} ligne(s) mises à jour : {stmt[:60]}…")
                except Exception as e:
                    print(f"  ⚠ Ignoré ({e!s:.80})")
        conn.commit()

        # 7 : contraintes scoped
        print("→ Mise à jour des contraintes UNIQUE…")
        for stmt in CONSTRAINTS.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                try:
                    conn.execute(text(stmt))
                except Exception as e:
                    print(f"  ⚠ Contrainte ignorée ({e!s:.80})")
        conn.commit()

        print()
        print("✅ Migration multi-tenant terminée.")
        print(f"   Organisation Demo : {org_id}")
        print(f"   SUPERADMIN        : {SUPERADMIN_EMAIL}")
        print(f"   Mot de passe      : {SUPERADMIN_PASSWORD}")
        print()
        print("⚠ IMPORTANT : Changez le mot de passe SUPERADMIN dès la première connexion.")


if __name__ == "__main__":
    run()
