"""
Fix: créer l'organisation Demo et le SUPERADMIN manuellement
"""
from sqlalchemy import create_engine, text
import os, uuid
from dotenv import load_dotenv

load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"))

with engine.connect() as conn:
    # Org Demo
    row = conn.execute(text("SELECT id FROM organizations WHERE name = 'Demo'")).fetchone()
    if row:
        org_id = str(row[0])
        print(f"  Organisation Demo existe : {org_id}")
    else:
        org_id = str(uuid.uuid4())
        conn.execute(text(
            "INSERT INTO organizations(id, name, slug) VALUES(:id, :name, :slug)"
        ), {"id": org_id, "name": "Demo", "slug": "demo"})
        conn.commit()
        print(f"  Organisation Demo créée : {org_id}")

    # SUPERADMIN
    SUPERADMIN_EMAIL = os.environ.get("SUPERADMIN_EMAIL", "admin@platform.local")
    SUPERADMIN_PASSWORD = os.environ.get("SUPERADMIN_PASSWORD", "ChangeMe123!")

    from backend.auth.core import hash_password
    hashed = hash_password(SUPERADMIN_PASSWORD)

    admin = conn.execute(text("SELECT id FROM users WHERE email = :e"), {"e": SUPERADMIN_EMAIL}).fetchone()
    if admin:
        print(f"  SUPERADMIN existe : {admin[0]}")
    else:
        admin_id = str(uuid.uuid4())
        conn.execute(text(
            "INSERT INTO users(id, email, hashed_password, role, organization_id, is_active) "
            "VALUES(:id, :e, :p, 'SUPERADMIN', :org_id, TRUE)"
        ), {"id": admin_id, "e": SUPERADMIN_EMAIL, "p": hashed, "org_id": org_id})
        conn.commit()
        print(f"  SUPERADMIN créé : {SUPERADMIN_EMAIL} / mot de passe : {SUPERADMIN_PASSWORD}")
        print("  ⚠ Changez le mot de passe dès la première connexion!")
