"""
backend/backfill_ioc_graph.py

Ré-enrichit les nœuds IOC existants :
  - IPs sans ASN → ipwhois lookup → same_asn
  - Domaines sans org → données WHOIS en base → same_registrant

Usage :
    python -m backend.backfill_ioc_graph
"""
from __future__ import annotations
import logging
from backend.models.database import SessionLocal
from backend.models.models import IocNode, IocEdge, Investigation, CollectedData
from sqlalchemy import desc

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_PRIVACY_KEYWORDS = {"privacy", "redacted", "whoisguard", "protection", "proxy", "withheld", "gdpr"}


def _ipwhois(ip: str):
    try:
        from ipwhois import IPWhois
        r = IPWhois(ip).lookup_rdap(depth=1)
        asn = f"AS{r['asn']}" if r.get("asn") else None
        org = (r.get("network", {}).get("name") or r.get("asn_description") or "").strip() or None
        return asn, org
    except Exception as e:
        logger.debug("ipwhois %s: %s", ip, e)
        return None, None


def _registrant_from_db(domain: str, db) -> str | None:
    inv = (
        db.query(Investigation)
        .filter(Investigation.target_value == domain, Investigation.status == "completed")
        .order_by(desc(Investigation.created_at))
        .first()
    )
    if not inv:
        return None
    cd = db.query(CollectedData).filter(
        CollectedData.investigation_id == inv.id,
        CollectedData.source == "whois",
    ).first()
    if not cd:
        return None
    data = cd.processed_data or {}
    for field in ("org", "registrant_org", "registrant_name", "registrar"):
        val = data.get(field)
        if isinstance(val, list):
            val = val[0] if val else None
        if val and isinstance(val, str):
            norm = val.strip().lower()
            if len(norm) >= 4 and not any(k in norm for k in _PRIVACY_KEYWORDS):
                return norm
    return None


def _upsert_edge(db, src, tgt, rel_type, src_data):
    from sqlalchemy.exc import IntegrityError
    exists = db.query(IocEdge).filter(
        IocEdge.source_node_id == src.id,
        IocEdge.target_node_id == tgt.id,
        IocEdge.relation_type  == rel_type,
    ).first()
    if exists:
        return False
    db.add(IocEdge(
        source_node_id=src.id,
        target_node_id=tgt.id,
        relation_type=rel_type,
        source_data=src_data,
    ))
    try:
        db.flush()
        return True
    except IntegrityError:
        db.rollback()
        return False


def run():
    db = SessionLocal()
    try:
        # ── 1. Enrichir les IPs sans ASN ──────────────────────────────────
        ip_nodes = db.query(IocNode).filter(
            IocNode.node_type == "ip",
            IocNode.asn == None,
        ).all()
        logger.info("%d IP(s) sans ASN à enrichir", len(ip_nodes))

        for node in ip_nodes:
            asn, org = _ipwhois(node.value)
            if asn:
                node.asn = asn
                if org and not node.org:
                    node.org = org
                logger.info("  IP %s → asn=%s org=%s", node.value, asn, org)
            db.flush()

        # ── 2. same_asn : relier les IPs qui partagent le même ASN ────────
        all_ips = db.query(IocNode).filter(
            IocNode.node_type == "ip",
            IocNode.asn != None,
        ).all()

        asn_groups: dict[str, list] = {}
        for n in all_ips:
            asn_groups.setdefault(n.asn, []).append(n)

        edges_added = 0
        for asn, group in asn_groups.items():
            if len(group) < 2:
                continue
            logger.info("  ASN %s : %d nœuds", asn, len(group))
            for i, a in enumerate(group):
                for b in group[i+1:]:
                    if _upsert_edge(db, a, b, "same_asn", "ipwhois"):
                        edges_added += 1
                    if _upsert_edge(db, b, a, "same_asn", "ipwhois"):
                        edges_added += 1

        logger.info("%d arête(s) same_asn créée(s)", edges_added)

        # ── 3. Enrichir les domaines sans org ─────────────────────────────
        domain_nodes = db.query(IocNode).filter(
            IocNode.node_type == "domain",
            IocNode.org == None,
        ).all()
        logger.info("%d domaine(s) sans registrant à enrichir", len(domain_nodes))

        for node in domain_nodes:
            reg = _registrant_from_db(node.value, db)
            if reg:
                node.org = reg
                logger.info("  domain %s → registrant=%s", node.value, reg)
        db.flush()

        # ── 4. same_registrant : relier les domaines par registrant ───────
        all_domains = db.query(IocNode).filter(
            IocNode.node_type == "domain",
            IocNode.org != None,
        ).all()

        reg_groups: dict[str, list] = {}
        for n in all_domains:
            reg_groups.setdefault(n.org, []).append(n)

        reg_edges = 0
        for reg, group in reg_groups.items():
            if len(group) < 2:
                continue
            logger.info("  registrant '%s' : %d domaines", reg, len(group))
            for i, a in enumerate(group):
                for b in group[i+1:]:
                    if _upsert_edge(db, a, b, "same_registrant", "whois"):
                        reg_edges += 1
                    if _upsert_edge(db, b, a, "same_registrant", "whois"):
                        reg_edges += 1

        logger.info("%d arête(s) same_registrant créée(s)", reg_edges)

        # ── 5. Propagation du risque depuis les nœuds HIGH/CRITICAL ───────
        from backend.services.ioc_graph_builder import _propagate_risk
        high_nodes = db.query(IocNode).filter(
            IocNode.risk_level.in_(["HIGH", "CRITICAL"]),
            IocNode.risk_score != None,
        ).all()
        logger.info("Propagation depuis %d nœud(s) HIGH/CRITICAL", len(high_nodes))
        for node in high_nodes:
            _propagate_risk(db, node, depth=2)

        db.commit()
        logger.info("✓ Backfill terminé.")

    except Exception as e:
        logger.error("Erreur backfill : %s", e, exc_info=True)
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    run()
