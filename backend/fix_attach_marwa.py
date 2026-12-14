"""Rattache toutes les données à l'organisation de Marwa et Jaudia."""
from sqlalchemy import text
from backend.models.database import SessionLocal

db = SessionLocal()

row = db.execute(text("SELECT id FROM organizations WHERE slug = 'marwa-org'")).fetchone()
if not row:
    print("Organisation marwa-org introuvable.")
    db.close()
    exit(1)

marwa_org = str(row[0])
print(f"Organisation Marwa : {marwa_org}")

# Toutes les investigations (peu importe leur org actuelle)
r1 = db.execute(text("UPDATE investigations SET organization_id = :org"), {"org": marwa_org})
r2 = db.execute(text("UPDATE ioc_nodes SET organization_id = :org"), {"org": marwa_org})
db.commit()

print(f"  Investigations rattachées : {r1.rowcount}")
print(f"  IocNodes rattachés        : {r2.rowcount}")
db.close()
print("Done.")
