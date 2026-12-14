#!/usr/bin/env python3
"""
Script de rattrapage : crée les relations same_asn entre toutes les IPs
déjà en base ayant le même ASN dans ioc_nodes.

Prérequis : les nœuds IP doivent avoir leur colonne `asn` peuplée.
Pour les IPs dont l'ASN est absent, le script tente de le récupérer
depuis la DB CollectedData (données Shodan déjà stockées).

Idempotent. Usage : python backend/backfill_same_asn.py
"""
import sys
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _populate_asn_from_collected_data(db) -> int:
    """
    Pour les IPs sans ASN en ioc_nodes, récupère l'ASN depuis
    les données Shodan déjà stockées dans collected_data.
    """
    from backend.models.models import IocNode, CollectedData, Investigation
    from sqlalchemy import and_

    ips_without_asn = (
        db.query(IocNode)
        .filter(IocNode.node_type == "ip", IocNode.asn.is_(None))
        .all()
    )
    updated = 0
    for node in ips_without_asn:
        # Chercher dans collected_data source=shodan pour cette IP
        cd = (
            db.query(CollectedData)
            .join(Investigation, CollectedData.investigation_id == Investigation.id)
            .filter(
                Investigation.target_value == node.value,
                CollectedData.source == "shodan",
            )
            .order_by(CollectedData.collected_at.desc())
            .first()
        )
        if not cd or not cd.processed_data:
            continue
        asn = cd.processed_data.get("asn")
        org = cd.processed_data.get("organization") or cd.processed_data.get("org")
        if asn:
            node.asn = str(asn).strip()
            node.org = str(org).strip() if org else None
            updated += 1
            logger.info("  ASN peuplé : %s → %s (%s)", node.value, node.asn, node.org)

    if updated:
        db.commit()
    return updated


def run():
    from backend.models.database import SessionLocal
    from backend.models.models import IocNode, IocEdge
    from sqlalchemy.exc import IntegrityError
    from itertools import combinations

    db = SessionLocal()
    try:
        # Peupler les ASN manquants depuis collected_data
        populated = _populate_asn_from_collected_data(db)
        logger.info("ASN peuplés depuis collected_data : %d", populated)

        # Grouper les IPs par ASN
        ips_with_asn = (
            db.query(IocNode)
            .filter(IocNode.node_type == "ip", IocNode.asn.isnot(None))
            .all()
        )
        logger.info("IPs avec ASN connu : %d", len(ips_with_asn))

        # Grouper par ASN
        asn_groups: dict = {}
        for node in ips_with_asn:
            asn_groups.setdefault(node.asn, []).append(node)

        edges_created = 0
        edges_skipped = 0

        for asn, nodes in asn_groups.items():
            if len(nodes) < 2:
                continue
            logger.info("ASN %s : %d IP(s) — création des arêtes same_asn", asn, len(nodes))

            for n_a, n_b in combinations(nodes, 2):
                for src, tgt in [(n_a, n_b), (n_b, n_a)]:
                    existing = (
                        db.query(IocEdge)
                        .filter(
                            IocEdge.source_node_id == src.id,
                            IocEdge.target_node_id == tgt.id,
                            IocEdge.relation_type  == "same_asn",
                        )
                        .first()
                    )
                    if existing:
                        edges_skipped += 1
                        continue
                    edge = IocEdge(
                        source_node_id=src.id,
                        target_node_id=tgt.id,
                        relation_type="same_asn",
                        source_data="shodan",
                        investigation_id=None,
                    )
                    db.add(edge)
                    edges_created += 1
                    logger.info("  + same_asn : %s ↔ %s (ASN %s)", src.value, tgt.value, asn)

        db.commit()
        logger.info(
            "Backfill same_asn terminé — %d arête(s) créée(s), %d déjà présente(s).",
            edges_created, edges_skipped,
        )

    except Exception as exc:
        logger.error("Erreur : %s", exc)
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    run()
