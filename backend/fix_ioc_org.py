"""
Rattache les investigations et nœuds IOC orphelins (org=None)
à l'organisation Demo (ou Marwa si elle existe).
"""
from sqlalchemy import text
from backend.models.database import SessionLocal

db = SessionLocal()

# Trouver une org cible (préférer marwa-org, sinon Demo)
row = db.execute(text("SELECT id, name FROM organizations WHERE slug IN ('marwa-org','demo') ORDER BY slug LIMIT 1")).fetchone()
if not row:
    print("Aucune organisation trouvée.")
    db.close()
    exit(1)

org_id = str(row[0])
org_name = row[1]
print(f"Organisation cible : {org_name} ({org_id})")

# Investigations orphelines
r = db.execute(text("UPDATE investigations SET organization_id = :org WHERE organization_id IS NULL"), {"org": org_id})
print(f"  Investigations rattachées : {r.rowcount}")

# Nœuds IOC orphelins
r = db.execute(text("UPDATE ioc_nodes SET organization_id = :org WHERE organization_id IS NULL"), {"org": org_id})
print(f"  IocNodes rattachés : {r.rowcount}")

db.commit()
db.close()
print("Done.")
