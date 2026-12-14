"""
backend/api/routes/threat_intel.py

Endpoints Threat Intelligence CTI — version améliorée.

GET /threat-intel/geo          — Répartition géographique enrichie
GET /threat-intel/ioc/{value}  — Fiche détaillée IOC
GET /threat-intel/correlation  — Exposition de l'entreprise améliorée
GET /threat-intel/feed         — Feed IOC enrichi (filtres étendus)
GET /threat-intel/stats        — Statistiques globales CTI (IOC uniques, observations, tendances)
GET /threat-intel/timeline     — Évolution temporelle des IOC

Sources de données (en lecture seule) :
  investigations + collected_data → IOC analysés + sources OSINT
  ioc_nodes + ioc_edges           → graphe IOC (ne pas modifier)
  ioc_relations                   → relations textuelles entre IOC
  monitored_targets               → actifs surveillés
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.models.database import get_db
from backend.models.models import (
    Alert, CollectedData, Investigation,
    IocNode, IocEdge, IocRelation,
    MonitoredTarget,
)

router = APIRouter(prefix="/threat-intel", tags=["threat-intel"])

# ---------------------------------------------------------------------------
# Constantes partagées
# ---------------------------------------------------------------------------

COUNTRY_NAMES: Dict[str, str] = {
    "US": "United States", "CN": "China", "RU": "Russia", "DE": "Germany",
    "FR": "France", "GB": "United Kingdom", "NL": "Netherlands", "BR": "Brazil",
    "IN": "India", "JP": "Japan", "KR": "South Korea", "UA": "Ukraine",
    "CA": "Canada", "AU": "Australia", "SG": "Singapore", "PL": "Poland",
    "IT": "Italy", "ES": "Spain", "SE": "Sweden", "CH": "Switzerland",
    "TW": "Taiwan", "TR": "Turkey", "IR": "Iran", "HK": "Hong Kong",
    "IL": "Israel", "AE": "UAE", "ZA": "South Africa", "MX": "Mexico",
    "AR": "Argentina", "VN": "Vietnam", "ID": "Indonesia", "TH": "Thailand",
    "EG": "Egypt", "SA": "Saudi Arabia", "NG": "Nigeria", "TN": "Tunisia",
    "DZ": "Algeria", "MA": "Morocco", "PK": "Pakistan", "BE": "Belgium",
    "AT": "Austria", "CZ": "Czech Republic", "RO": "Romania", "HU": "Hungary",
    "BG": "Bulgaria", "HR": "Croatia", "SK": "Slovakia", "FI": "Finland",
    "NO": "Norway", "DK": "Denmark", "PT": "Portugal", "GR": "Greece",
    "LT": "Lithuania", "LV": "Latvia", "EE": "Estonia", "UA": "Ukraine",
    "PH": "Philippines", "MY": "Malaysia", "CL": "Chile", "CO": "Colombia",
    "QA": "Qatar", "KW": "Kuwait", "JO": "Jordan", "LB": "Lebanon",
    "GR": "Greece", "CY": "Cyprus",
}

def _confidence_level(n_sources: int) -> str:
    if n_sources >= 3: return "Élevé"
    if n_sources >= 2: return "Moyen"
    return "Faible"


# ---------------------------------------------------------------------------
# 1. Vue géographique
# ---------------------------------------------------------------------------

@router.get("/geo")
def get_geo_distribution(db: Session = Depends(get_db)) -> List[Dict]:
    """
    Répartition géographique enrichie :
    - Comptage IOC uniques par pays (DISTINCT target_value)
    - Comptage observations par pays (toutes investigations)
    - Corrélations cross-pays via ASN/registrant partagés
    """
    rows = db.execute(text("""
        WITH abuseipdb_countries AS (
            SELECT
                cd.processed_data->>'country'               AS country_code,
                COUNT(DISTINCT i.target_value)              AS total,
                COUNT(DISTINCT CASE WHEN i.risk_score >= 50
                      THEN i.target_value END)              AS malicious,
                COUNT(DISTINCT CASE WHEN i.risk_score >= 75
                      THEN i.target_value END)              AS critical,
                COUNT(*)                                    AS observations
            FROM collected_data cd
            JOIN investigations i ON i.id = cd.investigation_id
            WHERE cd.source = 'abuseipdb'
              AND i.target_type = 'ip'
              AND i.status = 'completed'
              AND cd.processed_data->>'country' IS NOT NULL
              AND cd.processed_data->>'country' != ''
            GROUP BY 1
        ),
        osint_ctx_countries AS (
            SELECT
                i.ai_analysis->'osint_context'->>'country'  AS country_code,
                COUNT(DISTINCT i.target_value)               AS total,
                COUNT(DISTINCT CASE WHEN i.risk_score >= 50
                      THEN i.target_value END)               AS malicious,
                COUNT(DISTINCT CASE WHEN i.risk_score >= 75
                      THEN i.target_value END)               AS critical,
                COUNT(*)                                     AS observations
            FROM investigations i
            WHERE i.target_type = 'ip'
              AND i.status = 'completed'
              AND i.ai_analysis->'osint_context'->>'country' IS NOT NULL
              AND i.ai_analysis->'osint_context'->>'country' != ''
              AND LENGTH(i.ai_analysis->'osint_context'->>'country') = 2
            GROUP BY 1
        ),
        combined AS (
            SELECT country_code, total, malicious, critical, observations
            FROM abuseipdb_countries
            UNION ALL
            SELECT country_code, total, malicious, critical, observations
            FROM osint_ctx_countries
        )
        SELECT
            country_code,
            SUM(total)        AS total,
            SUM(malicious)    AS malicious,
            SUM(critical)     AS critical,
            SUM(observations) AS observations
        FROM combined
        WHERE country_code IS NOT NULL AND LENGTH(country_code) = 2
        GROUP BY country_code
        ORDER BY SUM(malicious) DESC, SUM(total) DESC
    """)).fetchall()

    # Corrélations cross-pays via IocNode (same_asn / same_registrant)
    try:
        critical_ips = db.execute(text("""
            SELECT DISTINCT
                i.target_value,
                i.ai_analysis->'osint_context'->>'country' AS country,
                n.asn,
                n.org
            FROM investigations i
            LEFT JOIN ioc_nodes n ON n.value = i.target_value
            WHERE i.target_type = 'ip'
              AND i.status = 'completed'
              AND i.risk_score >= 75
              AND i.ai_analysis->'osint_context'->>'country' IS NOT NULL
        """)).fetchall()
    except Exception:
        critical_ips = []

    asn_to_countries: dict = defaultdict(set)
    org_to_countries: dict = defaultdict(set)
    country_to_asns:  dict = defaultdict(set)
    country_to_orgs:  dict = defaultdict(set)

    for row_ip in critical_ips:
        _ip, _country, _asn, _org = row_ip[0], row_ip[1], row_ip[2], row_ip[3]
        if not _country:
            continue
        cc = _country.strip().upper()
        if _asn:
            asn_to_countries[_asn].add(cc)
            country_to_asns[cc].add(_asn)
        if _org and len(_org) > 3:
            ok = _org.strip().lower()
            org_to_countries[ok].add(cc)
            country_to_orgs[cc].add(ok)

    all_country_codes = {r[0] for r in rows if r[0]}
    country_correlations: dict = {}
    for cc in all_country_codes:
        correlated: set = set()
        corr_type = None
        for asn in country_to_asns.get(cc, set()):
            peers = asn_to_countries[asn] - {cc}
            if peers:
                correlated |= peers
                corr_type = "same_asn"
        for org in country_to_orgs.get(cc, set()):
            peers = org_to_countries[org] - {cc}
            if peers:
                correlated |= peers
                if not corr_type:
                    corr_type = "same_registrant"
        if correlated:
            country_correlations[cc] = {
                "countries": sorted(correlated),
                "type": corr_type,
            }

    MIN_SAMPLE = 3

    return [
        {
            "country_code":         r[0],
            "country":              COUNTRY_NAMES.get(r[0], r[0]),
            "total":                int(r[1]),
            "malicious":            int(r[2]),
            "critical":             int(r[3]),
            "observations":         int(r[4]) if r[4] else int(r[1]),
            "critical_rate":        round(int(r[3]) / int(r[1]) * 100, 1)
                                    if int(r[1]) >= MIN_SAMPLE else None,
            "sample_sufficient":    int(r[1]) >= MIN_SAMPLE,
            "correlated_countries": country_correlations.get(r[0], {}).get("countries", []),
            "correlation_type":     country_correlations.get(r[0], {}).get("type"),
        }
        for r in rows
        if r[0] and len(r[0]) == 2
    ]


# ---------------------------------------------------------------------------
# 2. Fiche IOC (inchangé)
# ---------------------------------------------------------------------------

@router.get("/ioc/{value:path}")
def get_ioc_detail(value: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Fiche CTI complète d'un IOC depuis investigations, ioc_nodes, ioc_relations."""
    value = value.strip()

    invs = db.execute(text("""
        SELECT id::text, target_type, target_value, risk_score, risk_level,
               status, created_at::text, ai_analysis::text, target_normalized
        FROM investigations
        WHERE target_value = :v AND status = 'completed'
        ORDER BY created_at DESC LIMIT 10
    """), {"v": value}).fetchall()

    if not invs:
        invs = db.execute(text("""
            SELECT id::text, target_type, target_value, risk_score, risk_level,
                   status, created_at::text, ai_analysis::text, target_normalized
            FROM investigations
            WHERE target_value ILIKE :v AND status = 'completed'
            ORDER BY created_at DESC LIMIT 5
        """), {"v": f"%{value}%"}).fetchall()

    if not invs:
        return {"found": False, "value": value}

    latest = invs[0]
    inv_id = latest[0]
    import json as _json
    ai_analysis = _json.loads(latest[7]) if latest[7] else {}

    sources = db.execute(text("""
        SELECT DISTINCT source, data_type, risk_level,
               processed_data->>'risk_score' as score
        FROM collected_data WHERE investigation_id = :iid
    """), {"iid": inv_id}).fetchall()

    node = db.query(IocNode).filter(IocNode.value == value).first()

    relations = db.execute(text("""
        SELECT source_ioc, source_type, target_ioc, target_type,
               relation_type, osint_source, created_at::text
        FROM ioc_relations
        WHERE source_ioc = :v OR target_ioc = :v
        ORDER BY created_at DESC LIMIT 20
    """), {"v": value}).fetchall()

    related_invs = []
    if node:
        related_invs = db.execute(text("""
            SELECT DISTINCT i.target_value, i.target_type, i.risk_score,
                   i.risk_level, i.created_at::text
            FROM investigations i
            JOIN ioc_relations ir ON (ir.investigation_id = i.id
                AND (ir.source_ioc = :v OR ir.target_ioc = :v))
            WHERE i.status = 'completed' AND i.target_value != :v
            ORDER BY i.created_at DESC LIMIT 5
        """), {"v": value}).fetchall()

    osint_ctx    = ai_analysis.get("osint_context", {})
    llm_analysis = ai_analysis.get("llm_analysis") or {}
    ip_decision  = ai_analysis.get("ip_decision") or {}

    return {
        "found":      True,
        "value":      value,
        "type":       latest[1],
        "risk_score": latest[3],
        "risk_level": latest[4],
        "first_seen": min(str(r[6]) for r in invs),
        "last_seen":  str(latest[6]),
        "investigation_count": len(invs),
        "ioc_node": {
            "risk_level":    node.risk_level if node else None,
            "risk_score":    node.risk_score if node else None,
            "asn":           node.asn if node else None,
            "org":           node.org if node else None,
            "first_seen_at": str(node.first_seen_at) if node else None,
            "last_seen_at":  str(node.last_seen_at) if node else None,
        } if node else None,
        "osint_context": {
            "country":        osint_ctx.get("country"),
            "isp":            osint_ctx.get("isp"),
            "vt_malicious":   osint_ctx.get("vt_malicious"),
            "abuse_score":    osint_ctx.get("abuse_score"),
            "otx_pulses":     osint_ctx.get("otx_pulse_count"),
            "malware_family": osint_ctx.get("malware_family"),
            "is_tor":         osint_ctx.get("is_tor"),
        },
        "ip_decision":  ip_decision if ip_decision else None,
        "llm_summary":    llm_analysis.get("user_explanation") or llm_analysis.get("summary"),
        "recommendation": llm_analysis.get("recommendation"),
        "sources": [
            {"source": r[0], "data_type": r[1], "risk_level": r[2], "score": r[3]}
            for r in sources
        ],
        "relations": [
            {"source_ioc": r[0], "source_type": r[1], "target_ioc": r[2],
             "target_type": r[3], "relation_type": r[4], "osint_source": r[5], "date": r[6]}
            for r in relations
        ],
        "related_investigations": [
            {"target_value": r[0], "target_type": r[1], "risk_score": r[2],
             "risk_level": r[3], "date": r[4]}
            for r in related_invs
        ],
        "pipeline_version": ai_analysis.get("pipeline_version"),
    }


# ---------------------------------------------------------------------------
# 3. Corrélation / Exposition de l'entreprise — enrichie
# ---------------------------------------------------------------------------

@router.get("/correlation")
def get_environment_correlation(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Vue d'exposition de l'entreprise améliorée :
    - IOC uniques = DISTINCT target_value (pas observations)
    - Observations = COUNT total
    - Liens d'infrastructure = ioc_relations
    - Confirmés ≥2 sources = IOC vus par 2+ scrapers OSINT distincts
    - Actifs surveillés exposés = monitored_targets croisés avec IOC
    - Score de confiance par IOC
    """
    # ── Comptages exacts (IOC uniques vs observations) ──────────────────
    counts = db.execute(text("""
        SELECT
            COUNT(DISTINCT target_value)                    AS unique_ioc,
            COUNT(*)                                        AS observations,
            COUNT(DISTINCT CASE WHEN risk_score >= 75
                  THEN target_value END)                    AS critical_unique,
            COUNT(DISTINCT CASE WHEN risk_score >= 50
                  THEN target_value END)                    AS high_plus_unique
        FROM investigations
        WHERE status = 'completed'
    """)).fetchone()

    # IOC confirmés par 2+ sources distinctes (sur leur DERNIERE investigation)
    multi_source = db.execute(text("""
        SELECT
            i.target_value,
            i.target_type,
            i.risk_score,
            i.risk_level,
            COUNT(DISTINCT cd.source)               AS n_sources,
            ARRAY_AGG(DISTINCT cd.source)::text     AS sources,
            MAX(i.created_at)::text                 AS last_seen,
            MIN(i.created_at)::text                 AS first_seen
        FROM investigations i
        JOIN collected_data cd ON cd.investigation_id = i.id
        WHERE i.status = 'completed' AND i.risk_score >= 50
        GROUP BY i.target_value, i.target_type, i.risk_score, i.risk_level
        HAVING COUNT(DISTINCT cd.source) >= 2
        ORDER BY COUNT(DISTINCT cd.source) DESC, i.risk_score DESC
        LIMIT 30
    """)).fetchall()

    # Actifs surveillés avec leur score et exposition IOC
    monitored = db.execute(text("""
        SELECT
            mt.target_value,
            mt.target_type,
            mt.last_score,
            mt.status,
            mt.activated_at::text,
            (SELECT COUNT(*) FROM ioc_relations ir
             WHERE ir.source_ioc = mt.target_value
                OR ir.target_ioc = mt.target_value) AS ioc_links,
            (SELECT i.risk_level FROM investigations i
             WHERE i.target_value = mt.target_value
               AND i.status = 'completed'
             ORDER BY i.created_at DESC LIMIT 1) AS risk_level
        FROM monitored_targets mt
        WHERE mt.status = 'active'
        ORDER BY mt.last_score DESC NULLS LAST
    """)).fetchall()

    # IOC liés aux actifs surveillés
    monitored_values = [r[0] for r in monitored]
    exposed_assets = []
    for mv in monitored_values:
        links = db.execute(text("""
            SELECT ir.source_ioc, ir.source_type, ir.target_ioc, ir.target_type,
                   ir.relation_type, ir.osint_source,
                   i.risk_score, i.risk_level
            FROM ioc_relations ir
            LEFT JOIN investigations i ON i.target_value = ir.source_ioc
                AND i.status = 'completed'
            WHERE ir.source_ioc = :v OR ir.target_ioc = :v
            ORDER BY i.risk_score DESC NULLS LAST
            LIMIT 5
        """), {"v": mv}).fetchall()
        if links:
            exposed_assets.append({
                "asset": mv,
                "ioc_links": [
                    {
                        "ioc": r[0] if r[2] == mv else r[2],
                        "ioc_type": r[1] if r[2] == mv else r[3],
                        "relation": r[4],
                        "source": r[5],
                        "risk_score": float(r[6]) if r[6] else None,
                        "risk_level": r[7],
                    }
                    for r in links
                ],
            })

    # Malware families
    malware_families = db.execute(text("""
        SELECT
            i.ai_analysis->'osint_context'->>'malware_family' AS family,
            COUNT(DISTINCT i.target_value)  AS cnt,
            MAX(i.risk_score)               AS max_score
        FROM investigations i
        WHERE i.status = 'completed'
          AND i.ai_analysis->'osint_context'->>'malware_family' IS NOT NULL
          AND i.ai_analysis->'osint_context'->>'malware_family' != ''
        GROUP BY 1 ORDER BY cnt DESC LIMIT 10
    """)).fetchall()

    # Totaux infrastructure
    total_ioc_nodes   = db.query(IocNode).count()
    total_ioc_edges   = db.query(IocEdge).count()
    total_relations   = db.query(IocRelation).count()
    total_invs        = int(counts[1]) if counts else 0
    unique_ioc        = int(counts[0]) if counts else 0

    # IOC uniques enrichis = investigations + ioc_nodes + ioc_relations
    extra_nodes = db.execute(text("""
        SELECT COUNT(*) FROM (
            SELECT DISTINCT target_ioc AS v FROM ioc_relations
            UNION
            SELECT DISTINCT source_ioc AS v FROM ioc_relations
            UNION
            SELECT DISTINCT value FROM ioc_nodes
        ) sub
        WHERE sub.v NOT IN (
            SELECT DISTINCT target_value FROM investigations WHERE status='completed'
        )
    """)).scalar() or 0
    total_unique_enriched = unique_ioc + int(extra_nodes)

    return {
        "summary": {
            # Comptage corrigé
            "unique_ioc":                 unique_ioc,
            "unique_ioc_enriched":        total_unique_enriched,  # investigations + ioc_nodes
            "observations":               total_invs,
            "total_ioc_nodes":            total_ioc_nodes,
            "total_ioc_edges":            total_ioc_edges,
            "total_ioc_relations":        total_relations,
            "multi_source_confirmed":     len(multi_source),
            "monitored_targets_at_risk":  len([r for r in monitored if (r[2] or 0) >= 50]),
            "exposed_assets":             len(exposed_assets),
            "critical_unique":            int(counts[2]) if counts else 0,
        },
        "multi_source_ioc": [
            {
                "value":          r[0],
                "type":           r[1],
                "risk_score":     float(r[2]) if r[2] else None,
                "risk_level":     r[3],
                "n_sources":      int(r[4]),
                "sources":        r[5],
                "last_seen":      r[6],
                "first_seen":     r[7],
                "confidence":     _confidence_level(int(r[4])),
            }
            for r in multi_source
        ],
        "monitored_targets": [
            {
                "value":       r[0],
                "type":        r[1],
                "last_score":  float(r[2]) if r[2] else None,
                "status":      r[3],
                "activated_at": r[4],
                "ioc_links":   int(r[5]) if r[5] else 0,
                "risk_level":  r[6],
            }
            for r in monitored
        ],
        "exposed_assets":    exposed_assets,
        "malware_families": [
            {"family": r[0], "count": int(r[1]), "max_score": float(r[2]) if r[2] else None}
            for r in malware_families
        ],
    }


# ---------------------------------------------------------------------------
# 4. IOC Feed — enrichi avec filtres étendus
# ---------------------------------------------------------------------------

@router.get("/feed")
def get_ioc_feed(
    limit:       int            = Query(100, le=500),
    min_score:   float          = Query(0,   ge=0, le=100),
    target_type: Optional[str]  = Query(None),
    risk_level:  Optional[str]  = Query(None),
    country:     Optional[str]  = Query(None),
    min_sources: int            = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> List[Dict]:
    """
    Feed IOC enrichi :
    - IOC UNIQUES (DISTINCT target_value avec dernière observation)
    - Première + dernière observation
    - Nombre de sources + score de confiance
    - Filtres : type, niveau, pays, score, nombre de sources
    """
    type_clause    = "AND i.target_type = :ttype" if target_type else ""
    level_clause   = "AND i.risk_level = :rlevel" if risk_level else ""
    country_clause = (
        "AND (i.ai_analysis->'osint_context'->>'country' = :country "
        " OR cd2.processed_data->>'country' = :country)"
    ) if country else ""

    # Requête sur IOC uniques — dernière investigation par cible
    query = f"""
        WITH ranked AS (
            SELECT
                i.target_value,
                i.target_type,
                i.risk_score,
                i.risk_level,
                i.created_at                                        AS last_seen,
                i.ai_analysis->'osint_context'->>'malware_family'  AS malware_family,
                i.ai_analysis->'osint_context'->>'country'         AS country,
                i.ai_analysis->'osint_context'->>'isp'             AS isp,
                ROW_NUMBER() OVER (
                    PARTITION BY i.target_value
                    ORDER BY i.created_at DESC
                ) AS rn
            FROM investigations i
            WHERE i.status = 'completed'
              AND i.risk_score >= :min_score
              {type_clause}
              {level_clause}
        ),
        latest AS (
            SELECT * FROM ranked WHERE rn = 1
        ),
        src_counts AS (
            SELECT
                i2.target_value,
                COUNT(DISTINCT cd.source)           AS n_sources,
                ARRAY_AGG(DISTINCT cd.source)::text AS sources,
                MIN(i2.created_at)::text            AS first_seen
            FROM investigations i2
            LEFT JOIN collected_data cd ON cd.investigation_id = i2.id
            WHERE i2.status = 'completed'
            GROUP BY i2.target_value
        )
        SELECT
            l.target_value,
            l.target_type,
            l.risk_score,
            l.risk_level,
            l.last_seen::text,
            l.malware_family,
            l.country,
            l.isp,
            COALESCE(s.n_sources, 0) AS n_sources,
            s.sources,
            s.first_seen
        FROM latest l
        LEFT JOIN src_counts s ON s.target_value = l.target_value
        WHERE COALESCE(s.n_sources, 0) >= :min_sources
        ORDER BY l.risk_score DESC NULLS LAST, l.last_seen DESC
        LIMIT :lim
    """

    params: Dict = {
        "min_score":   min_score,
        "lim":         limit,
        "min_sources": min_sources,
    }
    if target_type: params["ttype"]   = target_type
    if risk_level:  params["rlevel"]  = risk_level.upper()

    rows = db.execute(text(query), params).fetchall()

    result = []
    for r in rows:
        # Filtre pays post-requête (évite la jointure complexe)
        if country and r[6] != country:
            continue
        n_src = int(r[8])
        result.append({
            "value":          r[0],
            "type":           r[1],
            "risk_score":     float(r[2]) if r[2] else None,
            "risk_level":     r[3],
            "date":           r[4],          # dernière observation
            "first_seen":     r[10],          # première observation
            "malware_family": r[5],
            "country":        r[6],
            "isp":            r[7],
            "n_sources":      n_src,
            "sources":        r[9],
            "confidence":     _confidence_level(n_src),
        })

    return result


# ---------------------------------------------------------------------------
# 5. Statistiques globales CTI (nouveau endpoint)
# ---------------------------------------------------------------------------

@router.get("/stats")
def get_cti_stats(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Statistiques globales CTI pour les KPIs du dashboard.
    Distingue IOC uniques / observations / liens / confirmés.
    """
    # IOC uniques = DISTINCT target_value dans investigations
    inv_stats = db.execute(text("""
        SELECT
            COUNT(DISTINCT target_value)                        AS unique_ioc,
            COUNT(*)                                            AS observations,
            COUNT(DISTINCT CASE WHEN risk_score >= 75
                  THEN target_value END)                        AS critical,
            COUNT(DISTINCT CASE WHEN risk_score >= 50
                  THEN target_value END)                        AS high_plus
        FROM investigations WHERE status = 'completed'
    """)).fetchone()

    # IOC nodes du graphe (peuvent contenir des IOC issus des relations)
    node_count = db.query(IocNode).count()
    edge_count = db.query(IocEdge).count()
    rel_count  = db.query(IocRelation).count()

    # IOC uniques enrichis : investigations + ioc_nodes + ioc_relations (source+target)
    extra = db.execute(text("""
        SELECT COUNT(*) FROM (
            SELECT DISTINCT target_ioc AS v FROM ioc_relations
            UNION
            SELECT DISTINCT source_ioc AS v FROM ioc_relations
            UNION
            SELECT DISTINCT value FROM ioc_nodes
        ) sub
        WHERE sub.v NOT IN (
            SELECT DISTINCT target_value FROM investigations WHERE status='completed'
        )
    """)).scalar() or 0

    unique_inv    = int(inv_stats[0]) if inv_stats else 0
    observations  = int(inv_stats[1]) if inv_stats else 0
    unique_enrich = unique_inv + int(extra)

    # IOC confirmés par 2+ sources
    multi = db.execute(text("""
        SELECT COUNT(*) FROM (
            SELECT i.target_value
            FROM investigations i
            JOIN collected_data cd ON cd.investigation_id = i.id
            WHERE i.status = 'completed' AND i.risk_score >= 50
            GROUP BY i.target_value
            HAVING COUNT(DISTINCT cd.source) >= 2
        ) sub
    """)).scalar() or 0

    # Pays uniques
    countries = db.execute(text("""
        SELECT COUNT(DISTINCT i.ai_analysis->'osint_context'->>'country')
        FROM investigations i
        WHERE i.status = 'completed'
          AND i.ai_analysis->'osint_context'->>'country' IS NOT NULL
    """)).scalar() or 0

    return {
        "unique_ioc":          unique_inv,       # investigations seulement
        "unique_ioc_enriched": unique_enrich,    # + ioc_nodes graphe
        "observations":        observations,      # toutes investigations
        "ioc_relations":       rel_count,         # liens d'infrastructure
        "ioc_edges":           edge_count,
        "multi_source_confirmed": int(multi),     # confirmés 2+ sources
        "geo_countries":       int(countries),
        "critical_unique":     int(inv_stats[2]) if inv_stats else 0,
        "high_plus_unique":    int(inv_stats[3]) if inv_stats else 0,
    }


# ---------------------------------------------------------------------------
# 6. Évolution temporelle (nouveau endpoint)
# ---------------------------------------------------------------------------

@router.get("/timeline")
def get_ioc_timeline(
    days: int = Query(30, ge=7, le=365),
    db: Session = Depends(get_db),
) -> List[Dict]:
    """
    Évolution quotidienne sur les N derniers jours :
    - Nouveaux IOC uniques (première observation de ce target_value)
    - IOC critiques
    - IOC confirmés 2+ sources
    - Observations totales
    """
    rows = db.execute(text("""
        WITH daily AS (
            SELECT
                DATE(created_at)                    AS day,
                COUNT(DISTINCT target_value)        AS new_observations,
                COUNT(DISTINCT CASE WHEN risk_score >= 75
                      THEN target_value END)        AS critical_ioc,
                COUNT(*)                            AS total_obs
            FROM investigations
            WHERE status = 'completed'
              AND created_at >= NOW() - INTERVAL ':days days'
            GROUP BY DATE(created_at)
            ORDER BY day ASC
        ),
        multi_daily AS (
            SELECT
                DATE(i.created_at)                  AS day,
                COUNT(DISTINCT i.target_value)      AS multi_confirmed
            FROM investigations i
            JOIN collected_data cd ON cd.investigation_id = i.id
            WHERE i.status = 'completed'
              AND i.risk_score >= 50
              AND i.created_at >= NOW() - INTERVAL ':days days'
            GROUP BY DATE(i.created_at), i.target_value
            HAVING COUNT(DISTINCT cd.source) >= 2
        ),
        multi_agg AS (
            SELECT day, COUNT(*) AS multi_confirmed
            FROM multi_daily GROUP BY day
        )
        SELECT
            d.day::text,
            d.new_observations,
            d.critical_ioc,
            COALESCE(m.multi_confirmed, 0) AS multi_confirmed,
            d.total_obs
        FROM daily d
        LEFT JOIN multi_agg m ON m.day = d.day
        ORDER BY d.day
    """.replace(":days days", f"{days} days")),
    ).fetchall()

    return [
        {
            "date":            r[0],
            "new_ioc":         int(r[1]),
            "critical_ioc":    int(r[2]),
            "multi_confirmed": int(r[3]),
            "observations":    int(r[4]),
        }
        for r in rows
    ]
