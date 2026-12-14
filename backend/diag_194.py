from sqlalchemy import text
from backend.models.database import SessionLocal
from backend.models.models import Investigation, CollectedData

db = SessionLocal()
IP = "194.165.16.11"

row = db.execute(text("SELECT id, value, node_type, risk_score FROM ioc_nodes WHERE value = :v"), {"v": IP}).fetchone()
print(f"Dans ioc_nodes : {row}")

rels = db.execute(text(
    "SELECT source_ioc, relation_type, target_ioc FROM ioc_relations WHERE source_ioc = :v OR target_ioc = :v"
), {"v": IP}).fetchall()
print(f"Relations ioc_relations : {len(rels)}")
for r in rels:
    print(f"  {r[0]} --[{r[1]}]--> {r[2]}")

inv = db.query(Investigation).filter(
    Investigation.target_value == IP
).order_by(Investigation.created_at.desc()).first()

if inv:
    print(f"\nInvestigation : {inv.id} | status={inv.status} | score={inv.risk_score}")
    for cd in db.query(CollectedData).filter(CollectedData.investigation_id == inv.id).all():
        data = cd.processed_data or {}
        print(f"  source={cd.source}")
        print(f"    hostnames={data.get('hostnames', [])}")
        print(f"    domains={data.get('domains', [])}")
        print(f"    asn={data.get('asn')}")
else:
    print("Aucune investigation trouvée pour cette IP.")

db.close()
