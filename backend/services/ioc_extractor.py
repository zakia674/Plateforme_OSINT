"""
backend/services/ioc_extractor.py

Extrait les relations IOC depuis les résultats bruts des scrapers OSINT.

Règle fondamentale : NE JAMAIS inventer une relation.
Une relation n'est créée que si une source OSINT fournit EXPLICITEMENT
un lien entre deux entités (IP, domaine, URL, malware, campagne).

Types de relations reconnus :
  - dns_resolution       : Whois/Shodan → domain résout vers IP
  - otx_co_occurrence    : AlienVault OTX → deux IOC dans le même pulse
  - urlhaus_co_occurrence: URLhaus → IOC associé à une URL malveillante
  - vt_co_detection      : VirusTotal → domaines/IPs liés à la cible
  - abuseipdb_common_report : AbuseIPDB → IP liée à un signalement commun
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Types d'IOC valides
IOC_TYPES = {"ip", "domain", "url", "malware", "campaign"}


def _detect_ioc_type(value: str) -> str:
    """Détecte le type d'un IOC à partir de sa valeur."""
    import re
    if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", value):
        return "ip"
    if re.match(r"^https?://", value, re.IGNORECASE):
        return "url"
    if re.match(r"^([a-zA-Z0-9]([a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$", value):
        return "domain"
    return "domain"  # fallback


def _extract_from_whois(target_value: str, data: Dict) -> List[Dict]:
    """
    Whois : extrait la résolution DNS domain → IP si disponible.
    Relation : dns_resolution
    """
    relations = []
    resolved_ip = data.get("resolved_ip") or data.get("ip")
    if resolved_ip and isinstance(resolved_ip, str):
        relations.append({
            "source_ioc": target_value,
            "source_type": "domain",
            "target_ioc": resolved_ip,
            "target_type": "ip",
            "relation_type": "dns_resolution",
            "osint_source": "whois",
        })
    return relations


def _extract_from_shodan(target_value: str, target_type: str, data: Dict) -> List[Dict]:
    """
    Shodan : extrait les domaines associés à une IP (reverse DNS, hostnames).
    Relation : dns_resolution (IP → domain)
    """
    relations = []
    if target_type != "ip":
        return relations

    hostnames = data.get("hostnames", [])
    domains = data.get("domains", [])
    all_domains = list({*hostnames, *domains})

    for domain in all_domains:
        if domain and domain != target_value:
            relations.append({
                "source_ioc": target_value,
                "source_type": "ip",
                "target_ioc": domain,
                "target_type": "domain",
                "relation_type": "dns_resolution",
                "osint_source": "shodan",
            })
    return relations


def _extract_from_otx(target_value: str, data: Dict) -> List[Dict]:
    """
    OTX : extrait les co-occurrences dans les pulses.
    - IOCs listés dans les mêmes pulses que la cible
    - Familles malware associées (si la source les fournit explicitement)
    Relation : otx_co_occurrence
    """
    relations = []

    # IOCs associés listés dans les pulses
    related_iocs: List[Dict] = data.get("related_iocs", []) or []
    for ioc in related_iocs:
        ioc_value = ioc.get("indicator") or ioc.get("value")
        ioc_type = ioc.get("type", "").lower()
        if not ioc_value or ioc_value == target_value:
            continue
        # Mapper les types OTX vers nos types
        mapped_type = "ip" if "ipv4" in ioc_type else \
                      "domain" if "domain" in ioc_type or "hostname" in ioc_type else \
                      "url" if "url" in ioc_type else \
                      "malware" if "filehash" in ioc_type or "malware" in ioc_type else None
        if mapped_type:
            relations.append({
                "source_ioc": target_value,
                "source_type": _detect_ioc_type(target_value),
                "target_ioc": ioc_value,
                "target_type": mapped_type,
                "relation_type": "otx_co_occurrence",
                "osint_source": "otx",
            })

    # Famille malware si explicitement fournie
    malware_family = data.get("malware_family")
    if malware_family:
        relations.append({
            "source_ioc": target_value,
            "source_type": _detect_ioc_type(target_value),
            "target_ioc": malware_family,
            "target_type": "malware",
            "relation_type": "otx_co_occurrence",
            "osint_source": "otx",
        })

    # Adversaires / campagnes si explicitement fournis
    for adversary in (data.get("otx_adversaries") or []):
        if adversary:
            relations.append({
                "source_ioc": target_value,
                "source_type": _detect_ioc_type(target_value),
                "target_ioc": adversary,
                "target_type": "campaign",
                "relation_type": "otx_co_occurrence",
                "osint_source": "otx",
            })

    return relations


def _extract_from_urlhaus(target_value: str, data: Dict) -> List[Dict]:
    """
    URLhaus : extrait les URLs malveillantes associées à la cible.
    Relation : urlhaus_co_occurrence
    """
    relations = []
    urls: List[Dict] = data.get("urls", []) or data.get("urlhaus_urls", []) or []
    for url_entry in urls:
        url_value = url_entry.get("url") if isinstance(url_entry, dict) else str(url_entry)
        if url_value and url_value != target_value:
            relations.append({
                "source_ioc": target_value,
                "source_type": _detect_ioc_type(target_value),
                "target_ioc": url_value,
                "target_type": "url",
                "relation_type": "urlhaus_co_occurrence",
                "osint_source": "urlhaus",
            })

        # Famille malware si disponible dans l'entrée
        if isinstance(url_entry, dict):
            mf = url_entry.get("malware_family") or url_entry.get("threat")
            if mf:
                relations.append({
                    "source_ioc": target_value,
                    "source_type": _detect_ioc_type(target_value),
                    "target_ioc": mf,
                    "target_type": "malware",
                    "relation_type": "urlhaus_co_occurrence",
                    "osint_source": "urlhaus",
                })
    return relations


def _extract_from_virustotal(target_value: str, data: Dict) -> List[Dict]:
    """
    VirusTotal : extrait les domaines/IPs liés détectés par VT.
    Relation : vt_co_detection
    """
    relations = []

    # Communicating files, contacted IPs/domains (si disponibles dans la réponse VT)
    contacted_ips: List[str] = data.get("contacted_ips", []) or []
    contacted_domains: List[str] = data.get("contacted_domains", []) or []
    related_urls: List[str] = data.get("related_urls", []) or []

    for ip in contacted_ips:
        if ip and ip != target_value:
            relations.append({
                "source_ioc": target_value,
                "source_type": _detect_ioc_type(target_value),
                "target_ioc": ip,
                "target_type": "ip",
                "relation_type": "vt_co_detection",
                "osint_source": "virustotal",
            })

    for domain in contacted_domains:
        if domain and domain != target_value:
            relations.append({
                "source_ioc": target_value,
                "source_type": _detect_ioc_type(target_value),
                "target_ioc": domain,
                "target_type": "domain",
                "relation_type": "vt_co_detection",
                "osint_source": "virustotal",
            })

    for url in related_urls:
        if url and url != target_value:
            relations.append({
                "source_ioc": target_value,
                "source_type": _detect_ioc_type(target_value),
                "target_ioc": url,
                "target_type": "url",
                "relation_type": "vt_co_detection",
                "osint_source": "virustotal",
            })

    return relations


def _extract_from_abuseipdb(target_value: str, data: Dict) -> List[Dict]:
    """
    AbuseIPDB : extrait les IPs signalées conjointement.
    Si le champ 'resolved_from' est présent, créer la relation domain→IP.
    Relation : abuseipdb_common_report
    """
    relations = []

    # IP résolue depuis un domaine (le domaine est la cible principale)
    resolved_from = data.get("resolved_from")
    if resolved_from:
        ip_value = data.get("ip") or target_value
        relations.append({
            "source_ioc": resolved_from,
            "source_type": "domain",
            "target_ioc": ip_value,
            "target_type": "ip",
            "relation_type": "abuseipdb_common_report",
            "osint_source": "abuseipdb",
        })

    # IPs co-signalées si disponibles
    related_ips: List[str] = data.get("related_ips", []) or []
    for ip in related_ips:
        if ip and ip != target_value:
            relations.append({
                "source_ioc": target_value,
                "source_type": "ip",
                "target_ioc": ip,
                "target_type": "ip",
                "relation_type": "abuseipdb_common_report",
                "osint_source": "abuseipdb",
            })

    return relations


def extract(
    target_value: str,
    target_type: str,
    scraper_results: List[Dict[str, Any]],
) -> List[Dict]:
    """
    Extrait toutes les relations IOC depuis les résultats scrapers.

    Returns:
        Liste de dicts avec les clés :
        source_ioc, source_type, target_ioc, target_type, relation_type, osint_source
        Liste vide si aucune source ne fournit de lien explicite.
    """
    all_relations: List[Dict] = []

    for item in scraper_results:
        source = item.get("source", "")
        result = item.get("result", {})
        if not isinstance(result, dict) or result.get("status") != "success":
            continue
        data = result.get("data", {})
        if not isinstance(data, dict):
            continue

        try:
            if source == "whois":
                all_relations.extend(_extract_from_whois(target_value, data))
            elif source == "shodan":
                all_relations.extend(_extract_from_shodan(target_value, target_type, data))
            elif source == "alienvault_otx":
                all_relations.extend(_extract_from_otx(target_value, data))
            elif source == "urlhaus":
                all_relations.extend(_extract_from_urlhaus(target_value, data))
            elif source == "virustotal":
                all_relations.extend(_extract_from_virustotal(target_value, data))
            elif source == "abuseipdb":
                all_relations.extend(_extract_from_abuseipdb(target_value, data))
        except Exception as exc:
            logger.warning("[IOC] Extraction échouée pour source=%s : %s", source, exc)

    # Déduplication par (source_ioc, target_ioc, relation_type)
    seen = set()
    unique_relations = []
    for r in all_relations:
        key = (r["source_ioc"], r["target_ioc"], r["relation_type"])
        if key not in seen:
            seen.add(key)
            unique_relations.append(r)

    logger.debug("[IOC] %d relations extraites pour %s", len(unique_relations), target_value)
    return unique_relations


def extract_and_persist_ioc(
    db,
    investigation_id: str,
    scraper_results: List[Dict[str, Any]],
) -> None:
    """
    Extrait les relations IOC et les persiste en base.
    Récupère la target depuis la DB via investigation_id.
    Ne lève jamais d'exception — les erreurs sont loguées.
    """
    try:
        from backend.models.models import Investigation, IocRelation
        import uuid

        inv = db.query(Investigation).filter(
            Investigation.id == uuid.UUID(investigation_id)
        ).first()
        if not inv:
            logger.warning("[IOC] Investigation %s introuvable.", investigation_id)
            return

        relations = extract(inv.target_value, inv.target_type, scraper_results)

        for r in relations:
            ioc_rel = IocRelation(
                investigation_id=inv.id,
                source_ioc=r["source_ioc"],
                source_type=r["source_type"],
                target_ioc=r["target_ioc"],
                target_type=r["target_type"],
                relation_type=r["relation_type"],
                osint_source=r["osint_source"],
            )
            db.add(ioc_rel)

        db.commit()
        logger.info(
            "[IOC] %d relations persistées pour investigation %s",
            len(relations),
            investigation_id,
        )

    except Exception as exc:
        logger.error("[IOC] Persistance échouée pour %s : %s", investigation_id, exc)
        db.rollback()
