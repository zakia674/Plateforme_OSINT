#!/usr/bin/env python3
"""
Script de rattrapage : détecte et insère les relations subdomain_of manquantes
pour les nœuds domaines déjà présents dans ioc_nodes.

Logique :
  Pour chaque nœud de type "domain", chercher parmi tous les domaines connus
  ceux qui en sont des sous-domaines, et créer les arêtes manquantes.

Idempotent — les arêtes existantes sont ignorées (contrainte UNIQUE en DB).
Usage : python backend/backfill_subdomain_relations.py
"""
import sys
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run():
    from backend.models.database import SessionLocal
    from backend.models.models import IocNode, IocEdge
    from backend.services.ioc_graph_builder import _is_subdomain_of, _upsert_edge
    from sqlalchemy.exc import IntegrityError

    db = SessionLocal()
    try:
        # Charger tous les nœuds de type domain
        domains = db.query(IocNode).filter(IocNode.node_type == "domain").all()
        logger.info("Nœuds domain chargés : %d", len(domains))

        if len(domains) < 2:
            logger.info("Moins de 2 domaines — rien à faire.")
            return

        # Index value → node
        domain_map = {n.value: n for n in domains}
        domain_values = list(domain_map.keys())

        edges_created = 0
        edges_skipped = 0

        for sub_val, sub_node in domain_map.items():
            for parent_val, parent_node in domain_map.items():
                if not _is_subdomain_of(sub_val, parent_val):
                    continue

                # Vérifier si l'arête existe déjà
                existing = (
                    db.query(IocEdge)
                    .filter(
                        IocEdge.source_node_id == sub_node.id,
                        IocEdge.target_node_id == parent_node.id,
                        IocEdge.relation_type  == "subdomain_of",
                        IocEdge.source_data    == "local",
                    )
                    .first()
                )
                if existing:
                    edges_skipped += 1
                    continue

                edge = IocEdge(
                    source_node_id=sub_node.id,
                    target_node_id=parent_node.id,
                    relation_type="subdomain_of",
                    source_data="local",
                    investigation_id=None,
                )
                db.add(edge)
                edges_created += 1
                logger.info("  + subdomain_of : %s → %s", sub_val, parent_val)

        db.commit()
        logger.info(
            "Backfill terminé — %d relation(s) créée(s), %d déjà présente(s).",
            edges_created, edges_skipped,
        )

    except Exception as exc:
        logger.error("Erreur : %s", exc)
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    run()
