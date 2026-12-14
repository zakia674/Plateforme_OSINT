"""
Crée l'organisation + les utilisateurs de démo :
  - Marwa  : ADMIN    → marwa@osint.local   / Marwa123!
  - Jaudia : ANALYST  → jaudia@osint.local  / Jaudia123!
"""
import uuid
from sqlalchemy import text
from backend.models.database import SessionLocal
from backend.auth.core import hash_password

db = SessionLocal()

# ── 1. Organisation ───────────────────────────────────────────────────────────
row = db.execute(text("SELECT id FROM organizations WHERE slug = 'marwa-org'")).fetchone()
if row:
    org_id = str(row[0])
    print(f"  Organisation existe déjà : {org_id}")
else:
    org_id = str(uuid.uuid4())
    db.execute(text(
        "INSERT INTO organizations(id, name, slug) VALUES(:id, :name, :slug)"
    ), {"id": org_id, "name": "Organisation Marwa", "slug": "marwa-org"})
    db.commit()
    print(f"  Organisation créée : {org_id}")

# ── 2. Utilisateurs ───────────────────────────────────────────────────────────
users = [
    {"email": "marwa@osint.local",  "full_name": "Marwa",  "role": "ADMIN",   "password": "Marwa123!"},
    {"email": "jaudia@osint.local", "full_name": "Jaudia", "role": "ANALYST", "password": "Jaudia123!"},
]

for u in users:
    exists = db.execute(text("SELECT id FROM users WHERE email = :e"), {"e": u["email"]}).fetchone()
    if exists:
        print(f"  Utilisateur existe : {u['email']}")
    else:
        uid = str(uuid.uuid4())
        db.execute(text(
            "INSERT INTO users(id, email, hashed_password, full_name, role, organization_id, is_active) "
            "VALUES(:id, :email, :pwd, :name, :role, :org_id, TRUE)"
        ), {
            "id":     uid,
            "email":  u["email"],
            "pwd":    hash_password(u["password"]),
            "name":   u["full_name"],
            "role":   u["role"],
            "org_id": org_id,
        })
        db.commit()
        print(f"  ✅ {u['full_name']} ({u['role']}) créé : {u['email']} / {u['password']}")

db.close()
print()
print("=== Identifiants de connexion ===")
print("  Marwa  (Admin)   : marwa@osint.local  / Marwa123!")
print("  Jaudia (Analyst) : jaudia@osint.local / Jaudia123!")
