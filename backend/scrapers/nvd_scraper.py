"""
NVD Scraper — National Vulnerability Database
API officielle : https://services.nvd.nist.gov/rest/json/cves/2.0
Clé optionnelle : NVD_API_KEY (sans clé : 5 req/30s, avec clé : 50 req/30s)

Usage : récupère les métadonnées CVSS pour une liste de CVE IDs.
Ne jamais inventer de correspondance CVE. Utiliser uniquement les CVEs
détectées par Shodan (champ vulnerabilities).
"""
import os
import asyncio
import logging
import httpx
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

NVD_API_BASE = "https://services.nvd.nist.gov/rest/json/cves/2.0"


class NvdScraper:
    """
    Enrichit une liste de CVE IDs avec les scores CVSS depuis NVD.
    - Respecte les rate limits NVD (sleep entre les requêtes)
    - Retourne None pour les CVEs non trouvées (jamais de valeur inventée)
    """

    def __init__(self):
        self.api_key = os.getenv("NVD_API_KEY")  # optionnel
        if self.api_key:
            logger.debug("NVD : clé API présente (50 req/30s)")
        else:
            logger.debug("NVD : mode public (5 req/30s)")

    def _headers(self) -> Dict[str, str]:
        h = {"Accept": "application/json"}
        if self.api_key:
            h["apiKey"] = self.api_key
        return h

    async def _fetch_cve(
        self, client: httpx.AsyncClient, cve_id: str
    ) -> Optional[Dict]:
        """Récupère les données d'un CVE depuis NVD avec retry sur 429."""
        for attempt in range(3):
            try:
                resp = await client.get(
                    NVD_API_BASE,
                    params={"cveId": cve_id},
                    headers=self._headers(),
                    timeout=15,
                )
                if resp.status_code == 404:
                    return None
                if resp.status_code == 429:
                    wait = 30 * (attempt + 1)
                    logger.warning(f"NVD rate limit (429) pour {cve_id} — attente {wait}s")
                    await asyncio.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                vulns = data.get("vulnerabilities", [])
                return vulns[0] if vulns else None
            except httpx.TimeoutException:
                logger.debug(f"NVD timeout pour {cve_id}")
                return None
            except Exception as e:
                logger.debug(f"NVD erreur pour {cve_id}: {type(e).__name__}")
                return None
        logger.warning(f"NVD : {cve_id} ignoré après 3 tentatives (rate limit)")
        return None

    def _extract_cvss(self, vuln_entry: Dict) -> Optional[Dict]:
        """
        Extrait le score CVSS v3.1 (ou v3.0, puis v2.0 en fallback).
        Retourne None si aucun score disponible.
        """
        try:
            metrics = vuln_entry.get("cve", {}).get("metrics", {})

            # Priorité CVSS v3.1 > v3.0 > v2.0
            for key in ("cvssMetricV31", "cvssMetricV30"):
                entries = metrics.get(key, [])
                if entries:
                    data = entries[0].get("cvssData", {})
                    return {
                        "score": data.get("baseScore"),
                        "severity": data.get("baseSeverity"),
                        "version": data.get("version", "3.x"),
                    }

            # Fallback v2
            v2_entries = metrics.get("cvssMetricV2", [])
            if v2_entries:
                data = v2_entries[0].get("cvssData", {})
                base_score = data.get("baseScore")
                # Mapper le score v2 sur une sévérité approximative
                severity = None
                if base_score is not None:
                    if base_score >= 9.0:   severity = "CRITICAL"
                    elif base_score >= 7.0: severity = "HIGH"
                    elif base_score >= 4.0: severity = "MEDIUM"
                    else:                   severity = "LOW"
                return {
                    "score": base_score,
                    "severity": severity,
                    "version": "2.0",
                }
        except Exception:
            pass
        return None

    async def enrich_cves(self, cve_list: List[str]) -> Dict[str, Any]:
        """
        Enrichit une liste de CVE IDs avec les scores CVSS depuis NVD.

        Args:
            cve_list: liste de CVE IDs (ex: ["CVE-2021-44228"])

        Returns:
            {
                "vulnerability_count": int | None,
                "critical_vulnerability_count": int | None,
                "high_vulnerability_count": int | None,
                "max_cvss": float | None,
                "average_cvss": float | None,
                "cvss_details": {cve_id: {"score": float, "severity": str}}
            }
        """
        if not cve_list:
            return {
                "vulnerability_count": None,
                "critical_vulnerability_count": None,
                "high_vulnerability_count": None,
                "max_cvss": None,
                "average_cvss": None,
                "cvss_details": {},
            }

        # Déduplication
        unique_cves = list(dict.fromkeys(
            c.strip().upper() for c in cve_list if c and c.strip()
        ))

        cvss_details: Dict[str, Dict] = {}
        delay = 0.7 if not self.api_key else 0.1  # respecter les rate limits

        async with httpx.AsyncClient() as client:
            for i, cve_id in enumerate(unique_cves):
                entry = await self._fetch_cve(client, cve_id)
                if entry:
                    cvss = self._extract_cvss(entry)
                    if cvss:
                        cvss_details[cve_id] = cvss
                if i < len(unique_cves) - 1:
                    await asyncio.sleep(delay)

        # Calcul des métriques agrégées
        scores = [
            d["score"] for d in cvss_details.values()
            if d.get("score") is not None
        ]
        severities = [
            d.get("severity", "").upper()
            for d in cvss_details.values()
        ]

        vuln_count = len(unique_cves)
        critical_count = severities.count("CRITICAL")
        high_count     = severities.count("HIGH")
        max_cvss       = max(scores) if scores else None
        avg_cvss       = round(sum(scores) / len(scores), 2) if scores else None

        return {
            "vulnerability_count":          vuln_count,
            "critical_vulnerability_count": critical_count if cvss_details else None,
            "high_vulnerability_count":     high_count if cvss_details else None,
            "max_cvss":                     max_cvss,
            "average_cvss":                 avg_cvss,
            "cvss_details":                 cvss_details,
        }
