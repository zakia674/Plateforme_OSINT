"""
backend/services/ioc_graph_builder.py  — v3

Construit incrémentalement le graphe IOC (IocNode + IocEdge).

Relations produites :
  resolves_to     : domaine → IP  (DNS live via dnspython + données WHOIS/Shodan)
  hosted_on       : IP → domaine  (reverse DNS Shodan)
  same_asn        : IP ↔ IP  (même ASN, détecté via ipwhois ou données Shodan)
  same_registrant : domaine ↔ domaine  (même registrant/org WHOIS, via python-whois)
  subdomain_of    : sous-domaine → parent  (extraction locale)
  url_of          : URL → domaine parent  (extraction locale)
  co_occurrence   : IOC ↔ IOC  (OTX / VirusTotal)

v3 :
  - Vraie colonne score_source (seed | propagated | unknown) — plus de hack org
  - Facteurs de propagation : same_registrant 85%, same_asn 80%
  - Propagation en cascade (voisins des voisins) sur 2 niveaux
  - Filtre anti-faux-positifs étendu (nmap, github, google, scanme…)
  - same_registrant cross-DB : regroupe les domaines par registrant en base
  - Depth par défaut 3 dans l'API
  - score_source exposé proprement dans chaque nœud
"""
from __future__ import annotations

import logging
import re
import uuid as _uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

GRAPH_NODE_TYPES = {"ip", "domain", "url"}

_IP_RE     = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_DOMAIN_RE = re.compile(
    r"^(?!https?://)([a-zA-Z0-9]([a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$"
)
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Domaines/IPs d'infrastructure publique connus — exclus du graphe
# ---------------------------------------------------------------------------
_KNOWN_INFRA = {
    # Outils de test réseau
    "scanme.nmap.org", "nmap.org",
    # DNS publics
    "8.8.8.8", "8.8.4.4", "1.1.1.1", "1.0.0.1",
    "dns.google", "dns.cloudflare.com", "cloudflare.com",
    # Grands hébergeurs légitimes souvent résolus mais sans intérêt IOC
    "github.com", "google.com", "googleapis.com",
    "amazon.com", "amazonaws.com", "azure.com",
    "microsoft.com", "windows.com", "office.com",
    "facebook.com", "instagram.com", "twitter.com",
    "apple.com", "icloud.com",
    # Placeholders
    "example.com", "example.org", "example.net",
    "localhost", "test.com", "test.net",
    # DNS racine / anycast bien connus
    "a.root-servers.net", "b.root-servers.net",
}

# Facteurs de propagation par type de relation
_PROPAGATION_FACTOR: Dict[str, float] = {
    "same_registrant": 0.85,   # corrélation forte (même acteur derrière)
    "same_asn":        0.80,   # corrélation infrastructure (même hébergeur)
}

_LEVEL_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def _detect_type(value: str) -> Optional[str]:
    v = (value or "").strip()
    if _IP_RE.match(v):      return "ip"
    if _URL_RE.match(v):     return "url"
    if _DOMAIN_RE.match(v):  return "domain"
    return None


def _normalize(value: str, node_type: str) -> str:
    v = value.strip().lower()
    if node_type == "domain" and v.startswith("www."):
        v = v[4:]
    if node_type == "url":
        parsed = urlparse(v)
        host = parsed.netloc or parsed.path.split("/")[0]
        if host.startswith("www."):
            host = host[4:]
        # Conserver le path s'il apporte de l'information (ex: /agenttesla/payload.exe)
        path = parsed.path.rstrip("/") if parsed.netloc else ""
        v = f"{parsed.scheme or 'http'}://{host}{path}"
    return v


def _is_infra(value: str) -> bool:
    v = value.strip().lower()
    if v in _KNOWN_INFRA:
        return True
    # Sous-domaines des domaines infra connus
    for infra in _KNOWN_INFRA:
        if v.endswith("." + infra):
            return True
    return False


def _is_subdomain_of(sub: str, parent: str) -> bool:
    sub, parent = sub.strip().lower(), parent.strip().lower()
    return sub != parent and sub.endswith("." + parent)


def _extract_subdomain_relations(domains: List[str]) -> List[Tuple]:
    relations: List[Tuple] = []
    domains = list(dict.fromkeys(d.strip().lower() for d in domains if d))[:50]
    for sub in domains:
        for parent in domains:
            if _is_subdomain_of(sub, parent):
                relations.append((sub, "domain", parent, "domain", "subdomain_of", "local"))
    return relations


def _url_to_domain(url: str) -> Optional[str]:
    try:
        parsed = urlparse(url.lower())
        host = (parsed.netloc or parsed.path).split(":")[0].strip()
        if host.startswith("www."):
            host = host[4:]
        if host and (_DOMAIN_RE.match(host) or _IP_RE.match(host)):
            return host
    except Exception:
        pass
    return None


def _dns_resolve(domain: str) -> List[str]:
    """Résolution DNS live via dnspython. Retourne les IPs A résolues."""
    ips: List[str] = []
    try:
        import dns.resolver
        answers = dns.resolver.resolve(domain, "A", lifetime=4.0)
        for rdata in answers:
            ip = str(rdata)
            if _IP_RE.match(ip) and not _is_infra(ip):
                ips.append(ip)
    except Exception:
        pass
    return ips


def _ipwhois_lookup(ip: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Retourne (asn, org) depuis ipwhois RDAP.
    Fallback quand Shodan ne fournit pas l'ASN.
    """
    try:
        from ipwhois import IPWhois
        obj = IPWhois(ip)
        r = obj.lookup_rdap(depth=1)
        asn = f"AS{r['asn']}" if r.get("asn") else None
        org = (
            r.get("network", {}).get("name")
            or r.get("asn_description")
        )
        if org and isinstance(org, str):
            org = org.strip()
        return asn, org
    except Exception:
        return None, None


def _whois_registrant(domain: str) -> Optional[str]:
    """
    Extrait une clé de registrant normalisée depuis python-whois.
    Priorité : org > registrant_org > registrant_name > registrar (fallback).
    Retourne None si les données sont inutilisables (< 3 chars, privacy shield, etc.).
    """
    _PRIVACY_KEYWORDS = {
        "privacy", "redacted", "whoisguard", "protection", "proxy",
        "withheld", "gdpr", "registrant",
    }
    try:
        import whois as _whois
        data = _whois.whois(domain)
        # Ordre de priorité : org d'abord, registrar en dernier recours
        for field in ("org", "registrant_org", "registrant", "registrar"):
            val = data.get(field)
            if isinstance(val, list):
                val = val[0] if val else None
            if val and isinstance(val, str):
                normalized = val.strip().lower()
                if len(normalized) >= 4:
                    if not any(kw in normalized for kw in _PRIVACY_KEYWORDS):
                        return normalized
    except Exception:
        pass
    return None


def _whois_registrant_from_db(domain: str, db) -> Optional[str]:
    """
    Extrait le registrant depuis les données WHOIS déjà collectées en base (CollectedData).
    Évite un appel réseau si les données sont déjà là.
    """
    try:
        from backend.models.models import Investigation, CollectedData
        from sqlalchemy import desc

        inv = (
            db.query(Investigation)
            .filter(
                Investigation.target_value == domain,
                Investigation.status == "completed",
            )
            .order_by(desc(Investigation.created_at))
            .first()
        )
        if not inv:
            return None

        cd = (
            db.query(CollectedData)
            .filter(
                CollectedData.investigation_id == inv.id,
                CollectedData.source == "whois",
            )
            .first()
        )
        if not cd:
            return None

        data = cd.processed_data or {}
        _PRIVACY_KEYWORDS = {"privacy", "redacted", "whoisguard", "protection", "proxy", "withheld"}

        for field in ("org", "registrant_org", "registrant_name", "registrar"):
            val = data.get(field)
            if isinstance(val, list):
                val = val[0] if val else None
            if val and isinstance(val, str):
                normalized = val.strip().lower()
                if len(normalized) >= 4:
                    if not any(kw in normalized for kw in _PRIVACY_KEYWORDS):
                        return normalized
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Extraction des relations depuis les scrapers
# ---------------------------------------------------------------------------

def _extract_relations(
    target_value: str,
    target_type: str,
    scraper_results: List[Dict[str, Any]],
    db=None,
) -> Tuple[List[Tuple], Optional[str]]:
    """
    Retourne (relations, registrant_key).
    relations : liste de (src_val, src_type, tgt_val, tgt_type, rel_type, source_data)
    """
    relations: List[Tuple] = []
    all_domains_seen: List[str] = []
    registrant_key: Optional[str] = None

    tv_clean = target_value.strip().lower()

    if target_type == "domain" and not _is_infra(tv_clean):
        all_domains_seen.append(tv_clean)

    # URL → domaine parent
    if target_type == "url":
        domain = _url_to_domain(target_value)
        if domain and not _is_infra(domain):
            d_type = _detect_type(domain) or "domain"
            relations.append((target_value, "url", domain, d_type, "url_of", "local"))
            if d_type == "domain":
                all_domains_seen.append(domain.strip().lower())

    # Sous-domaine → parent
    if target_type == "domain":
        parts = tv_clean.split(".")
        if len(parts) >= 3:
            parent = ".".join(parts[1:])
            if not _is_infra(parent):
                relations.append((tv_clean, "domain", parent, "domain", "subdomain_of", "local"))

    # DNS live : domaine → IPs résolues
    if target_type == "domain" and not _is_infra(tv_clean):
        for ip in _dns_resolve(tv_clean):
            relations.append((tv_clean, "domain", ip, "ip", "resolves_to", "dns"))

    # Registrant WHOIS (pour same_registrant cross-DB)
    # 1. D'abord depuis les données déjà en base (pas d'appel réseau)
    # 2. Fallback vers python-whois live si rien en base
    if target_type == "domain" and not _is_infra(tv_clean):
        registrant_key = _whois_registrant_from_db(target_value, db) if db else None
        if not registrant_key:
            registrant_key = _whois_registrant(tv_clean)

    # Relations issues des scrapers
    for item in scraper_results:
        source = item.get("source", "")
        result = item.get("result", {})
        if not isinstance(result, dict) or result.get("status") != "success":
            continue
        data = result.get("data", {}) or {}

        try:
            if source == "whois":
                for key in ("resolved_ip", "ip"):
                    ip = data.get(key)
                    if ip and _IP_RE.match(str(ip)) and not _is_infra(str(ip)):
                        relations.append((tv_clean, "domain", ip, "ip", "resolves_to", "whois"))

            elif source == "shodan":
                shodan_domains = list(data.get("hostnames", [])) + list(data.get("domains", []))
                for domain in shodan_domains:
                    if domain and domain != tv_clean and _DOMAIN_RE.match(domain) \
                            and not _is_infra(domain):
                        relations.append((tv_clean, "ip", domain, "domain", "hosted_on", "shodan"))
                        all_domains_seen.append(domain.strip().lower())
                # Stocker ASN meta pour traitement ultérieur
                asn_val = data.get("asn") or data.get("org")
                if asn_val and isinstance(asn_val, str):
                    relations.append((
                        "__asn__", tv_clean, asn_val.strip(),
                        data.get("organization") or data.get("org") or "",
                        "__asn_meta__", "shodan",
                    ))

            elif source == "alienvault_otx":
                for ioc in (data.get("related_iocs") or []):
                    val = ioc.get("indicator") or ioc.get("value")
                    typ = (ioc.get("type") or "").lower()
                    if not val or val == tv_clean or _is_infra(val):
                        continue
                    mapped = (
                        "ip"     if "ipv4" in typ else
                        "domain" if "domain" in typ or "hostname" in typ else
                        "url"    if "url" in typ else None
                    )
                    if mapped and mapped in GRAPH_NODE_TYPES:
                        relations.append((tv_clean, target_type, val, mapped, "co_occurrence", "otx"))

            elif source == "virustotal":
                for ip in (data.get("contacted_ips") or []):
                    if ip and ip != tv_clean and _IP_RE.match(str(ip)) and not _is_infra(str(ip)):
                        relations.append((tv_clean, target_type, ip, "ip", "co_occurrence", "virustotal"))
                for domain in (data.get("contacted_domains") or []):
                    if domain and domain != tv_clean and _DOMAIN_RE.match(domain) \
                            and not _is_infra(domain):
                        relations.append((tv_clean, target_type, domain, "domain", "co_occurrence", "virustotal"))

            elif source == "abuseipdb":
                resolved_from = data.get("resolved_from")
                if resolved_from and target_type == "ip" and not _is_infra(resolved_from):
                    relations.append((resolved_from, "domain", tv_clean, "ip", "resolves_to", "abuseipdb"))

        except Exception as exc:
            logger.warning("[GraphBuilder] source=%s : %s", source, exc)

    if len(all_domains_seen) >= 2:
        relations.extend(_extract_subdomain_relations(all_domains_seen))

    # Dédupliquer
    seen: set = set()
    unique: List[Tuple] = []
    for r in relations:
        key = (r[0], r[2], r[4])
        if key not in seen:
            seen.add(key)
            unique.append(r)

    return unique, registrant_key


# ---------------------------------------------------------------------------
# Upsert nœud / arête
# ---------------------------------------------------------------------------

def _upsert_node(
    db,
    value: str,
    node_type: str,
    risk_level: Optional[str],
    risk_score: Optional[float],
    investigation_id,
    score_source: str = "seed",
    organization_id=None,
) -> Optional[Any]:
    from backend.models.models import IocNode

    if _is_infra(value):
        return None
    norm = _normalize(value, node_type)

    node = db.query(IocNode).filter(IocNode.value == norm).first()
    if node is None:
        node = IocNode(
            value=norm,
            node_type=node_type,
            risk_level=risk_level,
            risk_score=risk_score,
            last_investigation_id=investigation_id,
            score_source=score_source,
            organization_id=organization_id,
        )
        db.add(node)
    else:
        curr_order = _LEVEL_ORDER.get((node.risk_level or "").upper(), 0)
        new_order  = _LEVEL_ORDER.get((risk_level or "").upper(), 0)
        # Mettre à jour le score seulement si le nouveau est plus élevé
        if new_order >= curr_order and risk_score is not None:
            node.risk_level  = risk_level
            node.risk_score  = risk_score
            # Ne pas écraser "seed" par "propagated"
            if score_source == "seed" or node.score_source in (None, "unknown"):
                node.score_source = score_source
        node.last_seen_at          = datetime.utcnow()
        node.last_investigation_id = investigation_id

    try:
        db.flush()
    except Exception:
        db.rollback()
        node = db.query(IocNode).filter(IocNode.value == norm).first()
    return node


def _upsert_edge(db, source_node, target_node, relation_type, source_data, investigation_id):
    from backend.models.models import IocEdge
    from sqlalchemy.exc import IntegrityError

    existing = db.query(IocEdge).filter(
        IocEdge.source_node_id == source_node.id,
        IocEdge.target_node_id == target_node.id,
        IocEdge.relation_type  == relation_type,
        IocEdge.source_data    == source_data,
    ).first()
    if existing:
        return

    edge = IocEdge(
        source_node_id=source_node.id,
        target_node_id=target_node.id,
        relation_type=relation_type,
        source_data=source_data,
        investigation_id=investigation_id,
    )
    db.add(edge)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()


# ---------------------------------------------------------------------------
# Propagation du risque (2 niveaux de cascade)
# ---------------------------------------------------------------------------

def _propagate_risk(db, root_node, depth: int = 2) -> None:
    """
    Propage le score du nœud root_node vers ses voisins connectés par
    same_registrant ou same_asn, avec facteur d'atténuation.

    - Seuls les nœuds UNKNOWN ou LOW sont mis à jour (jamais de dégradation).
    - Propagation en cascade jusqu'à `depth` niveaux.
    - Marque score_source = "propagated" sur les nœuds mis à jour.
    """
    from backend.models.models import IocNode, IocEdge

    root_score = root_node.risk_score
    root_level = (root_node.risk_level or "").upper()

    # Propager seulement depuis HIGH ou CRITICAL
    if not root_score or _LEVEL_ORDER.get(root_level, 0) < 3:
        return

    visited = {root_node.id}
    frontier = [(root_node.id, root_score)]

    for _lvl in range(depth):
        next_frontier = []

        for node_id, score_in in frontier:
            for rel_type, factor in _PROPAGATION_FACTOR.items():
                out_edges = db.query(IocEdge).filter(
                    IocEdge.source_node_id == node_id,
                    IocEdge.relation_type  == rel_type,
                ).all()
                in_edges = db.query(IocEdge).filter(
                    IocEdge.target_node_id == node_id,
                    IocEdge.relation_type  == rel_type,
                ).all()

                for edge in out_edges + in_edges:
                    neighbor_id = (
                        edge.target_node_id
                        if edge.source_node_id == node_id
                        else edge.source_node_id
                    )
                    if neighbor_id in visited:
                        continue
                    visited.add(neighbor_id)

                    neighbor = db.query(IocNode).filter(IocNode.id == neighbor_id).first()
                    if not neighbor:
                        continue

                    curr_order = _LEVEL_ORDER.get((neighbor.risk_level or "").upper(), 0)
                    if curr_order >= 3:
                        # Déjà HIGH/CRITICAL — ne pas toucher
                        continue

                    propagated_score = round(score_in * factor, 2)
                    propagated_level = (
                        "HIGH"   if propagated_score >= 75 else
                        "MEDIUM" if propagated_score >= 50 else
                        "LOW"
                    )
                    new_order = _LEVEL_ORDER.get(propagated_level, 0)

                    if new_order > curr_order:
                        neighbor.risk_score   = propagated_score
                        neighbor.risk_level   = propagated_level
                        neighbor.score_source = "propagated"
                        next_frontier.append((neighbor_id, propagated_score))
                        logger.debug(
                            "[GraphBuilder] Propagation %s→%s via %s : %s (×%.0f%%)",
                            root_node.value, neighbor.value, rel_type,
                            propagated_level, factor * 100,
                        )

        frontier = next_frontier

    try:
        db.flush()
    except Exception:
        db.rollback()


# ---------------------------------------------------------------------------
# Point d'entrée principal
# ---------------------------------------------------------------------------

def build_graph_from_investigation(
    db,
    investigation_id: str,
    scraper_results: List[Dict[str, Any]],
) -> None:
    """
    Construit ou enrichit le graphe IOC (v3).
    """
    try:
        from backend.models.models import Investigation, IocNode

        inv = db.query(Investigation).filter(
            Investigation.id == _uuid.UUID(investigation_id)
        ).first()
        if not inv or inv.target_type not in GRAPH_NODE_TYPES:
            return

        target_value = inv.target_value
        target_type  = inv.target_type
        risk_level   = inv.risk_level or (inv.ai_analysis or {}).get("risk_level")
        risk_score   = inv.risk_score
        org_id       = inv.organization_id

        if _is_infra(target_value):
            logger.debug("[GraphBuilder] Infra connue ignorée : %s", target_value)
            return

        # Upsert nœud root
        root_node = _upsert_node(
            db, target_value, target_type, risk_level, risk_score, inv.id, "seed",
            organization_id=org_id,
        )
        if root_node is None:
            return

        # Extraire relations + registrant
        relations, registrant_key = _extract_relations(
            target_value, target_type, scraper_results, db=db
        )

        # Stocker le registrant sur le nœud root (ne jamais écraser avec le marqueur propagated)
        if registrant_key and target_type == "domain":
            if not root_node.org or len(root_node.org) < 3:
                root_node.org = registrant_key

        # Traiter l'ASN meta
        asn_meta = None
        for r in relations:
            if r[0] == "__asn__" and r[4] == "__asn_meta__":
                asn_meta = (r[2], r[3])
                break

        if asn_meta and target_type == "ip":
            asn_value, org_value = asn_meta
            root_node.asn = asn_value
            if org_value and not root_node.org:
                root_node.org = org_value

        # Fallback ipwhois si l'ASN n'est pas fourni par Shodan
        if target_type == "ip" and not root_node.asn:
            asn_fb, org_fb = _ipwhois_lookup(target_value)
            if asn_fb:
                root_node.asn = asn_fb
                if org_fb and not root_node.org:
                    root_node.org = org_fb
                logger.info("[GraphBuilder] ipwhois fallback %s → asn=%s org=%s",
                            target_value, asn_fb, org_fb)

            # same_asn : relier aux IP pairs en base avec même ASN
            effective_asn = root_node.asn  # utiliser l'ASN résolu (Shodan ou ipwhois)
            if effective_asn:
                peer_ips = (
                    db.query(IocNode)
                    .filter(
                        IocNode.asn       == effective_asn,
                        IocNode.node_type == "ip",
                        IocNode.id        != root_node.id,
                    )
                    .limit(20)
                    .all()
                )
                for peer in peer_ips:
                    _upsert_edge(db, root_node, peer, "same_asn", "shodan", inv.id)
                    _upsert_edge(db, peer, root_node, "same_asn", "shodan", inv.id)

        # same_registrant : relier aux domaines en base avec même registrant
        if registrant_key and target_type == "domain":
            peer_domains = (
                db.query(IocNode)
                .filter(
                    IocNode.org       == registrant_key,
                    IocNode.node_type == "domain",
                    IocNode.id        != root_node.id,
                )
                .limit(20)
                .all()
            )
            for peer in peer_domains:
                _upsert_edge(db, root_node, peer, "same_registrant", "whois", inv.id)
                _upsert_edge(db, peer, root_node, "same_registrant", "whois", inv.id)

        # Filtrer les tuples __asn__ avant insertion
        relations = [r for r in relations if r[0] != "__asn__"]

        # Insérer les nœuds et arêtes
        for (src_val, src_type, tgt_val, tgt_type, rel_type, src_data) in relations:
            if tgt_type not in GRAPH_NODE_TYPES or not tgt_val or len(tgt_val) > 512:
                continue
            if _is_infra(tgt_val):
                continue

            tgt_node = _upsert_node(db, tgt_val, tgt_type, None, None, inv.id, "unknown")
            if tgt_node is None:
                continue

            norm_src = _normalize(src_val, src_type)
            norm_root = _normalize(target_value, target_type)
            if norm_src == norm_root:
                s_node = root_node
            else:
                s_node = _upsert_node(db, src_val, src_type, None, None, inv.id, "unknown")
                if s_node is None:
                    continue

            _upsert_edge(db, s_node, tgt_node, rel_type, src_data, inv.id)

        db.flush()

        # Propagation du risque (2 niveaux de cascade depuis root)
        _propagate_risk(db, root_node, depth=2)

        db.commit()
        logger.info(
            "[GraphBuilder] v3 — nœud=%s type=%s relations=%d registrant=%s asn=%s",
            target_value, target_type, len(relations),
            registrant_key, root_node.asn,
        )

    except Exception as exc:
        logger.error("[GraphBuilder] Erreur pour %s : %s", investigation_id, exc, exc_info=True)
        try:
            db.rollback()
        except Exception:
            pass
