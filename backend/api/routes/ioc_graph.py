"""
backend/api/routes/ioc_graph.py

Endpoints pour la corrélation entre IOC.
- GET /ioc        : liste des relations IOC avec filtres
- GET /ioc/graph  : nœuds + arêtes pour React Flow, filtrés si >50 nœuds
"""
from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy import text, or_
from sqlalchemy.orm import Session

from backend.models.database import get_db
from backend.models.models import IocRelation, Investigation
from backend.auth.core import get_current_user

router = APIRouter(tags=["ioc"])

# Seuil au-delà duquel le graphe est filtré automatiquement
GRAPH_MAX_NODES = 50
GRAPH_FILTER_MIN_SCORE = 25.0


@router.get("/ioc")
def get_ioc_relations(
    source_type: Optional[str] = Query(None, description="Filtrer par type IOC source (ip/domain/url/malware/campaign)"),
    target_type: Optional[str] = Query(None, description="Filtrer par type IOC cible"),
    relation_type: Optional[str] = Query(None, description="Filtrer par type de relation"),
    osint_source: Optional[str] = Query(None, description="Filtrer par source OSINT"),
    db: Session = Depends(get_db),
):
    """
    Retourne la liste des relations IOC persistées avec filtres optionnels.
    Chaque relation inclut le type de relation et la source OSINT attestante.
    """
    query = db.query(IocRelation)

    if source_type:
        query = query.filter(IocRelation.source_type == source_type)
    if target_type:
        query = query.filter(IocRelation.target_type == target_type)
    if relation_type:
        query = query.filter(IocRelation.relation_type == relation_type)
    if osint_source:
        query = query.filter(IocRelation.osint_source == osint_source)

    relations = query.order_by(IocRelation.created_at.desc()).limit(1000).all()

    return [
        {
            "id": str(r.id),
            "investigation_id": str(r.investigation_id),
            "source_ioc": r.source_ioc,
            "source_type": r.source_type,
            "target_ioc": r.target_ioc,
            "target_type": r.target_type,
            "relation_type": r.relation_type,
            "osint_source": r.osint_source,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in relations
    ]


@router.get("/ioc/graph")
def get_ioc_graph(
    min_score: Optional[float] = Query(None, description="Filtrer les nœuds avec risk_score >= min_score"),
    filter_type: Optional[str] = Query(None, description="Filtrer par type IOC (ip/domain/url)"),
    filter_level: Optional[str] = Query(None, description="Filtrer par Risk Level (LOW/MEDIUM/HIGH/CRITICAL)"),
    db: Session = Depends(get_db),
):
    """
    Retourne les nœuds et arêtes pour le graphe React Flow.

    - Si >50 nœuds distincts, filtrage automatique sur risk_score >= 25.
    - Chaque nœud contient : value, type, risk_level (dernière investigation valide).
    - Chaque arête contient : source, target, relation_type, osint_source.
    """
    relations = db.query(IocRelation).order_by(IocRelation.created_at.desc()).limit(2000).all()

    if not relations:
        return {"nodes": [], "edges": [], "filtered": False, "total_relations": 0}

    # Collecter tous les IOC uniques
    ioc_values: set[str] = set()
    for r in relations:
        ioc_values.add(r.source_ioc)
        ioc_values.add(r.target_ioc)

    # Récupérer le risk_score et risk_level de la dernière investigation valide par IOC
    ioc_metadata: dict[str, dict] = _get_ioc_metadata(db, ioc_values)

    # Construire les nœuds
    nodes_map: dict[str, dict] = {}
    for r in relations:
        for ioc_value, ioc_type in [
            (r.source_ioc, r.source_type),
            (r.target_ioc, r.target_type),
        ]:
            if ioc_value not in nodes_map:
                meta = ioc_metadata.get(ioc_value, {})
                nodes_map[ioc_value] = {
                    "id": ioc_value,
                    "value": ioc_value,
                    "type": ioc_type,
                    "risk_score": meta.get("risk_score"),
                    "risk_level": meta.get("risk_level"),
                    "investigation_id": meta.get("investigation_id"),
                }

    # Filtres utilisateur optionnels
    if filter_type:
        nodes_map = {k: v for k, v in nodes_map.items() if v["type"] == filter_type}
    if filter_level:
        nodes_map = {k: v for k, v in nodes_map.items() if v["risk_level"] == filter_level.upper()}

    # Filtrage automatique si >50 nœuds
    filtered = False
    effective_min_score = min_score

    if len(nodes_map) > GRAPH_MAX_NODES:
        filtered = True
        effective_min_score = effective_min_score or GRAPH_FILTER_MIN_SCORE
        nodes_map = {
            k: v for k, v in nodes_map.items()
            if v["risk_score"] is not None and v["risk_score"] >= effective_min_score
        }

    # Garder seulement les arêtes dont les deux extrémités sont dans les nœuds filtrés
    valid_ids = set(nodes_map.keys())
    edges = []
    edge_seen: set[tuple] = set()
    for r in relations:
        if r.source_ioc in valid_ids and r.target_ioc in valid_ids:
            edge_key = (r.source_ioc, r.target_ioc, r.relation_type)
            if edge_key not in edge_seen:
                edge_seen.add(edge_key)
                edges.append({
                    "id": str(r.id),
                    "source": r.source_ioc,
                    "target": r.target_ioc,
                    "relation_type": r.relation_type,
                    "osint_source": r.osint_source,
                    "label": r.relation_type.replace("_", " "),
                })

    return {
        "nodes": list(nodes_map.values()),
        "edges": edges,
        "filtered": filtered,
        "filter_applied_min_score": effective_min_score if filtered else None,
        "total_relations": len(relations),
    }


def _get_ioc_metadata(db: Session, ioc_values: set[str]) -> dict[str, dict]:
    """
    Pour chaque valeur IOC, récupère le risk_score et risk_level
    de la dernière investigation valide (status=completed, risk_score non NULL).
    """
    if not ioc_values:
        return {}

    # Requête avec DISTINCT ON pour PostgreSQL — dernière investigation valide par target_value
    sql = text("""
        SELECT DISTINCT ON (target_value)
            target_value,
            risk_score,
            risk_level,
            id::text as investigation_id
        FROM investigations
        WHERE status = 'completed'
          AND risk_score IS NOT NULL
          AND target_value = ANY(:values)
        ORDER BY target_value, created_at DESC
    """)

    rows = db.execute(sql, {"values": list(ioc_values)}).fetchall()
    result = {}
    for row in rows:
        result[row.target_value] = {
            "risk_score": row.risk_score,
            "risk_level": row.risk_level,
            "investigation_id": row.investigation_id,
        }
    return result


# ---------------------------------------------------------------------------
# Graphe IOC centré sur un nœud — Maltego-style (depth 1-2)
# ---------------------------------------------------------------------------

@router.get("/ioc-graph/nodes")
def list_ioc_nodes(
    node_type:  Optional[str] = Query(None, description="Filtrer par type (ip/domain/url)"),
    risk_level: Optional[str] = Query(None, description="Filtrer par niveau (LOW/MEDIUM/HIGH/CRITICAL)"),
    search:     Optional[str] = Query(None, description="Recherche par valeur"),
    limit:      int            = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user),
):
    """Liste les nœuds IOC disponibles pour lancer une exploration."""
    from backend.models.models import IocNode

    q = db.query(IocNode)

    # Filtre org : nœuds de l'org courante OU sans org (legacy)
    if current_user.role != "SUPERADMIN" and current_user.organization_id:
        q = q.filter(or_(
            IocNode.organization_id == current_user.organization_id,
            IocNode.organization_id.is_(None),
        ))

    if node_type:
        q = q.filter(IocNode.node_type == node_type.lower())
    if risk_level:
        q = q.filter(IocNode.risk_level == risk_level.upper())
    if search:
        q = q.filter(IocNode.value.ilike(f"%{search}%"))

    nodes = q.order_by(IocNode.last_seen_at.desc()).limit(limit).all()
    return [
        {
            "id":              str(n.id),
            "value":           n.value,
            "node_type":       n.node_type,
            "risk_level":      n.risk_level,
            "risk_score":      n.risk_score,
            "investigation_id": str(n.last_investigation_id) if n.last_investigation_id else None,
            "first_seen_at":   n.first_seen_at.isoformat() if n.first_seen_at else None,
            "last_seen_at":    n.last_seen_at.isoformat()  if n.last_seen_at  else None,
        }
        for n in nodes
    ]


@router.get("/ioc-graph/{node_id}")
def get_centered_graph(
    node_id:    str,
    depth:      int           = Query(3, ge=1, le=4, description="Profondeur 1–4 (défaut 3)"),
    min_level:  Optional[str] = Query(None, description="Niveau minimal (LOW/MEDIUM/HIGH/CRITICAL)"),
    rel_type:   Optional[str] = Query(None, description="Filtrer par type de relation"),
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user),
):
    """
    Retourne le sous-graphe centré sur le nœud node_id avec profondeur depth (1 ou 2).
    Nœuds colorés par risk_level, taille proportionnelle au degree.
    Clic sur un nœud → investigation_id pour navigation.
    """
    from backend.models.models import IocNode, IocEdge
    import uuid as _uuid

    _LEVEL_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
    min_order = _LEVEL_ORDER.get((min_level or "").upper(), 0)

    # Résoudre l'identifiant : UUID ou valeur textuelle
    root = None
    try:
        root = db.query(IocNode).filter(IocNode.id == _uuid.UUID(node_id)).first()
    except (ValueError, AttributeError):
        pass
    if root is None:
        root = db.query(IocNode).filter(IocNode.value == node_id).first()
    if root is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"Nœud '{node_id}' introuvable.")

    # ── BFS bidirectionnel jusqu'à depth niveaux ────────────────────────
    # Explore les arêtes dans LES DEUX SENS à chaque niveau.
    # Garantit la cohérence quel que soit le nœud de départ dans un cluster connecté.
    visited_ids:  set = {root.id}
    frontier_ids: set = {root.id}
    nodes_map:    dict = {}
    edges_list:   list = []
    edge_seen:    set  = set()

    def _should_include_node(node) -> bool:
        if not min_level:
            return True
        order = _LEVEL_ORDER.get((node.risk_level or "").upper(), 0)
        return order >= min_order or node.id == root.id

    def _node_dict(n) -> dict:
        score_source = n.score_source or "unknown"
        return {
            "id":              str(n.id),
            "value":           n.value,
            "node_type":       n.node_type,
            "risk_level":      n.risk_level or "UNKNOWN",
            "risk_score":      n.risk_score,
            "score_source":    score_source,
            "investigation_id": str(n.last_investigation_id) if n.last_investigation_id else None,
        }

    def _try_add_edge(edge) -> None:
        """Ajoute l'arête si ses deux extrémités sont dans nodes_map."""
        if rel_type and edge.relation_type != rel_type:
            return
        s, t = str(edge.source_node_id), str(edge.target_node_id)
        if s in nodes_map and t in nodes_map:
            ek = (s, t, edge.relation_type)
            if ek not in edge_seen:
                edge_seen.add(ek)
                edges_list.append({
                    "id":            str(edge.id),
                    "source":        s,
                    "target":        t,
                    "relation_type": edge.relation_type,
                    "source_data":   edge.source_data,
                    "label":         edge.relation_type.replace("_", " "),
                })

    nodes_map[str(root.id)] = _node_dict(root)

    for _d in range(depth):
        if not frontier_ids:
            break

        # Charger toutes les arêtes touchant le frontier (sortantes ET entrantes)
        out_edges = db.query(IocEdge).filter(
            IocEdge.source_node_id.in_(frontier_ids)
        ).all()
        in_edges = db.query(IocEdge).filter(
            IocEdge.target_node_id.in_(frontier_ids)
        ).all()

        next_frontier: set = set()

        # Traiter toutes les arêtes — identifier le nœud voisin dans chaque direction
        for edge in out_edges + in_edges:
            if rel_type and edge.relation_type != rel_type:
                continue

            src_id = edge.source_node_id
            tgt_id = edge.target_node_id

            # Le "voisin" est l'extrémité qui n'est pas dans le frontier courant.
            # Si les deux sont dans le frontier (cycle), on ajoute juste l'arête.
            if src_id in frontier_ids and tgt_id not in visited_ids:
                other_id = tgt_id
            elif tgt_id in frontier_ids and src_id not in visited_ids:
                other_id = src_id
            else:
                # Les deux extrémités sont déjà visitées : ajouter l'arête directement
                _try_add_edge(edge)
                continue

            # Charger et évaluer le nœud voisin
            other_node = db.query(IocNode).filter(IocNode.id == other_id).first()
            if other_node and _should_include_node(other_node):
                visited_ids.add(other_id)
                next_frontier.add(other_id)
                nodes_map[str(other_id)] = _node_dict(other_node)

            # Tenter d'ajouter l'arête (sera ignorée si l'autre extrémité n'est pas encore dans nodes_map)
            _try_add_edge(edge)

        frontier_ids = next_frontier

    # Deuxième passe : collecter les arêtes internes entre nœuds déjà visités
    # (relations entre nœuds du même cluster découverts à des niveaux différents)
    if len(visited_ids) > 1:
        internal_edges = db.query(IocEdge).filter(
            IocEdge.source_node_id.in_(visited_ids),
            IocEdge.target_node_id.in_(visited_ids),
        ).all()
        for edge in internal_edges:
            _try_add_edge(edge)

    # Calcul du degree pour la taille des nœuds
    degree_map: dict = {}
    for e in edges_list:
        degree_map[e["source"]] = degree_map.get(e["source"], 0) + 1
        degree_map[e["target"]] = degree_map.get(e["target"], 0) + 1

    for nid, n in nodes_map.items():
        n["degree"] = degree_map.get(nid, 0)

    return {
        "root_id":    str(root.id),
        "root_value": root.value,
        "depth":      depth,
        "nodes":      list(nodes_map.values()),
        "edges":      edges_list,
        "total_nodes": len(nodes_map),
        "total_edges": len(edges_list),
    }


# ---------------------------------------------------------------------------
# Endpoint debug — état du graphe IOC
# ---------------------------------------------------------------------------

@router.get("/ioc-graph/debug/status")
def ioc_graph_debug_status(db: Session = Depends(get_db)):
    """
    Retourne le nombre de nœuds et d'arêtes en base.
    Utile pour diagnostiquer pourquoi le graphe est vide.
    """
    from backend.models.models import IocNode, IocEdge
    from sqlalchemy import func

    node_count = db.query(func.count(IocNode.id)).scalar()
    edge_count = db.query(func.count(IocEdge.id)).scalar()

    nodes_sample = db.query(IocNode).order_by(IocNode.last_seen_at.desc()).limit(5).all()

    return {
        "node_count": node_count,
        "edge_count": edge_count,
        "sample_nodes": [
            {
                "value": n.value,
                "node_type": n.node_type,
                "risk_level": n.risk_level,
                "risk_score": n.risk_score,
                "asn": n.asn,
                "last_seen_at": n.last_seen_at.isoformat() if n.last_seen_at else None,
            }
            for n in nodes_sample
        ],
        "message": (
            "Tables vides — aucune investigation IP/Domain/URL depuis le démarrage du serveur."
            if node_count == 0 else
            f"{node_count} nœud(s), {edge_count} arête(s) en base."
        ),
    }
