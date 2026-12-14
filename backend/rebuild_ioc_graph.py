"""
Relance le graph builder pour toutes les investigations completed
qui n'ont pas de nœud IOC associé.
"""
from backend.models.database import SessionLocal
from backend.models.models import Investigation, IocNode
from backend.services.ioc_graph_builder import build_graph_from_investigation
from sqlalchemy import text

db = SessionLocal()

GRAPH_TYPES = {"ip", "domain", "url"}

# Trouver les investigations sans nœud IOC
invs = db.query(Investigation).filter(
    Investigation.status == "completed",
    Investigation.target_type.in_(GRAPH_TYPES),
).all()

# Valeurs déjà dans ioc_nodes
existing = {n.value for n in db.query(IocNode).all()}

rebuilt = 0
for inv in invs:
    if inv.target_value not in existing:
        print(f"  Rebuilding graph pour : {inv.target_value} ({inv.target_type})")
        # Récupérer les scraper_results depuis CollectedData
        from backend.models.models import CollectedData
        scrapers = []
        for cd in db.query(CollectedData).filter(CollectedData.investigation_id == inv.id).all():
            scrapers.append({
                "source": cd.source,
                "data_type": cd.data_type,
                "result": cd.raw_data,
            })

        graph_db = SessionLocal()
        try:
            build_graph_from_investigation(graph_db, str(inv.id), scrapers)
            rebuilt += 1
            print(f"    OK")
        except Exception as e:
            print(f"    ERREUR : {e}")
        finally:
            graph_db.close()

print(f"\nTotal rebuilt : {rebuilt}")

# Résumé final
nodes = db.query(IocNode).all()
print(f"Nœuds IOC en base : {len(nodes)}")
for n in nodes:
    print(f"  {n.value} | {n.node_type} | score={n.risk_score} | asn={n.asn}")

db.close()
