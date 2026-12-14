"""
Supprime les users/orgs de démo et rattache toutes les données à SecureNet Maroc.
"""
from sqlalchemy import text
from backend.models.database import SessionLocal

db = SessionLocal()

REAL_ORG_ID = "4c65037f-391f-4ac7-9a8c-f1563c069252"  # SecureNet Maroc

# 1. Rattacher TOUTES les données à SecureNet Maroc d'abord
r1 = db.execute(text("UPDATE investigations SET organization_id = :org"), {"org": REAL_ORG_ID})
r2 = db.execute(text("UPDATE ioc_nodes SET organization_id = :org"), {"org": REAL_ORG_ID})
r3 = db.execute(text("UPDATE users SET organization_id = :org WHERE organization_id != :org AND role != 'SUPERADMIN'"), {"org": REAL_ORG_ID})
db.commit()
print(f"  Investigations -> SecureNet Maroc : {r1.rowcount}")
print(f"  IocNodes -> SecureNet Maroc       : {r2.rowcount}")

# 2. Supprimer les users demo
demo_emails = ["marwa@osint.local", "jaudia@osint.local"]
for email in demo_emails:
    r = db.execute(text("DELETE FROM users WHERE email = :e"), {"e": email})
    print(f"  Supprimé user : {email} ({r.rowcount})")
db.commit()

# 3. Supprimer orgs inutiles (marwa-org, demo)
for slug in ["marwa-org", "demo"]:
    r = db.execute(text("DELETE FROM organizations WHERE slug = :s"), {"s": slug})
    print(f"  Supprimé org {slug} ({r.rowcount})")
db.commit()

# 4. Vérification finale
print()
print("=== Organisations restantes ===")
rows = db.execute(text("SELECT name, slug, id FROM organizations")).fetchall()
for r in rows:
    print(f"  {r[0]} | {r[1]} | {r[2]}")

print()
print("=== Utilisateurs restants ===")
rows = db.execute(text("SELECT email, role, organization_id, last_login_at FROM users ORDER BY last_login_at DESC NULLS LAST")).fetchall()
for r in rows:
    print(f"  {r[0]} | {r[1]} | org={r[2]} | login={r[3]}")

db.close()
print("\nDone.")
