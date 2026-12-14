"""
AbuseIPDB Scraper
Vérifie si une IP a été signalée pour activité malveillante.
API gratuite : 1000 req/jour — https://www.abuseipdb.com
"""
import os
import asyncio
import logging
import httpx
from typing import Dict, Any
from dotenv import load_dotenv
from backend.scrapers.base_scraper import BaseScraper

load_dotenv()

# Catégories AbuseIPDB
ABUSE_CATEGORIES = {
    1:  "DNS Compromise",
    2:  "DNS Poisoning",
    3:  "Fraud Orders",
    4:  "DDoS Attack",
    5:  "FTP Brute-Force",
    6:  "Ping of Death",
    7:  "Phishing",
    8:  "Fraud VoIP",
    9:  "Open Proxy",
    10: "Web Spam",
    11: "Email Spam",
    12: "Blog Spam",
    13: "VPN IP",
    14: "Port Scan",
    15: "Hacking",
    16: "SQL Injection",
    17: "Spoofing",
    18: "Brute-Force",
    19: "Bad Web Bot",
    20: "Exploited Host",
    21: "Web App Attack",
    22: "SSH",
    23: "IoT Targeted",
}


class AbuseIPDBScraper(BaseScraper):
    """Scraper pour AbuseIPDB — signalements d'IP malveillantes"""

    def __init__(self):
        super().__init__({'rate_limit': 1})
        self.api_key = os.getenv("ABUSEIPDB_API_KEY")
        if not self.api_key:
            raise ValueError("ABUSEIPDB_API_KEY manquante dans .env")

    async def scrape(self, ip_address: str) -> Dict[str, Any]:
        """Interroge l'API AbuseIPDB pour une IP."""
        await self.rate_limit_wait()
        headers = {
            "Key": self.api_key,
            "Accept": "application/json",
        }
        params = {
            "ipAddress": ip_address,
            "maxAgeInDays": 90,
            "verbose": True,
        }
        for attempt in range(3):
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    "https://api.abuseipdb.com/api/v2/check",
                    headers=headers,
                    params=params,
                )
            if resp.status_code == 429:
                wait = 30 * (attempt + 1)
                logger.warning(f"AbuseIPDB rate limit (429) — attente {wait}s")
                await asyncio.sleep(wait)
                continue
            if resp.status_code == 401:
                logger.error("AbuseIPDB : clé API invalide (401)")
                raise ValueError("ABUSEIPDB_API_KEY invalide")
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("AbuseIPDB : rate limit persistant après 3 tentatives")

    def parse(self, raw_data: Dict) -> Dict[str, Any]:
        """Parse la réponse AbuseIPDB."""
        data = raw_data.get("data", {})

        abuse_score    = data.get("abuseConfidenceScore", 0)   # 0–100
        total_reports  = data.get("totalReports", 0)
        num_reporters  = data.get("numDistinctUsers", 0)
        last_reported  = data.get("lastReportedAt")
        is_public      = data.get("isPublic", True)
        is_tor         = data.get("isTor", False)
        usage_type     = data.get("usageType", "Unknown")
        isp            = data.get("isp", "Unknown")
        domain         = data.get("domain", "")
        country        = data.get("countryCode", "Unknown")
        ip             = data.get("ipAddress", "")

        # Récupérer les catégories uniques signalées
        categories_ids = set()
        for report in data.get("reports", [])[:20]:
            for cat_id in report.get("categories", []):
                categories_ids.add(cat_id)
        categories = [ABUSE_CATEGORIES.get(c, f"Category {c}") for c in sorted(categories_ids)]

        # Derniers rapports
        recent_reports = [
            {
                "reported_at": r.get("reportedAt"),
                "comment": r.get("comment", "")[:200],
                "categories": [ABUSE_CATEGORIES.get(c, str(c)) for c in r.get("categories", [])],
                "reporter_country": r.get("reporterCountryCode"),
            }
            for r in data.get("reports", [])[:5]
        ]

        # Score de risque basé sur abuse_score + nombre de rapports
        risk_score = abuse_score
        if total_reports > 100:
            risk_score = min(risk_score + 10, 100)
        if is_tor:
            risk_score = min(risk_score + 20, 100)

        return {
            "ip": ip,
            "abuse_confidence_score": abuse_score,
            "total_reports": total_reports,
            "distinct_reporters": num_reporters,
            "last_reported_at": last_reported,
            "is_tor": is_tor,
            "is_public": is_public,
            "usage_type": usage_type,
            "isp": isp,
            "domain": domain,
            "country": country,
            "abuse_categories": categories,
            "recent_reports": recent_reports,
            "risk_score": round(risk_score),
            "risk_level": (
                "critical" if risk_score >= 75 else
                "high"     if risk_score >= 50 else
                "medium"   if risk_score >= 25 else
                "low"
            ),
        }
