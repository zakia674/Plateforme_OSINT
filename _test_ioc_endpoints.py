"""Test des endpoints ioc_graph sans serveur — vérifie la logique DB."""
import sys; sys.path.insert(0, '.')
from backend.models.database import SessionLocal
from backend.models.models import IocNode, IocEdge

db = SessionLocal()
try:
    nodes = db.query(IocNode).order_by(IocNode.last_seen_at.desc()).limit(10).all()
    edges = db.query(IocEdge).limit(10).all()

    print(f"Noeuds ({len(nodes)}) :")
    for n in nodes:
        print(f"  [{n.node_type:6}] {n.value:40} | {n.risk_level or 'N/D':8} | {n.risk_score or 0:.1f}")

    print(f"\nAretes ({len(edges)}) :")
    for e in edges:
        src = db.query(IocNode).filter(IocNode.id == e.source_node_id).first()
        tgt = db.query(IocNode).filter(IocNode.id == e.target_node_id).first()
        sv = src.value[:25] if src else str(e.source_node_id)[:20]
        tv = tgt.value[:25] if tgt else str(e.target_node_id)[:20]
        print(f"  {sv:25} --{e.relation_type:20}--> {tv}")

    # Tester que list_ioc_nodes fonctionne
    from backend.api.routes.ioc_graph import list_ioc_nodes
    result = list_ioc_nodes(db=db)
    print(f"\nlist_ioc_nodes() : {len(result)} noeuds retournes")
    if result:
        print("  Premier noeud:", result[0])

    # Tester get_centered_graph sur le premier noeud
    if nodes:
        root = nodes[0]
        from backend.api.routes.ioc_graph import get_centered_graph
        graph = get_centered_graph(node_id=str(root.id), depth=2, db=db)
        print(f"\nget_centered_graph({root.value}) :")
        print(f"  {graph['total_nodes']} noeuds, {graph['total_edges']} aretes")
        for n in graph['nodes'][:5]:
            print(f"    {n['node_type']:6} {n['value']:35} deg={n['degree']}")

    print("\n=== Tous les endpoints fonctionnent ===")
finally:
    db.close()
