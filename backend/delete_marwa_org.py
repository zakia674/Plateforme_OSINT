from sqlalchemy import text
from backend.models.database import SessionLocal
db = SessionLocal()
r = db.execute(text("DELETE FROM organizations WHERE slug = 'marwa-org'"))
db.commit()
print(f"marwa-org supprimée : {r.rowcount}")
db.close()
