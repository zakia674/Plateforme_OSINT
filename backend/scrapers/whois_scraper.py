"""
Whois Scraper — informations d'enregistrement de domaine
Utilise python-whois (gratuit, pas de clé API)
"""
import asyncio
import whois
from datetime import datetime, timezone
from typing import Dict, Any
from backend.scrapers.base_scraper import BaseScraper


class WhoisScraper(BaseScraper):
    """Scraper Whois pour domaines"""

    def __init__(self):
        super().__init__({'rate_limit': 1})

    async def scrape(self, domain: str) -> Dict[str, Any]:
        """Récupère les données Whois d'un domaine (non-bloquant)."""
        await self.rate_limit_wait()
        try:
            # whois.whois() est synchrone et peut bloquer plusieurs secondes.
            # On l'exécute dans un thread avec un timeout strict de 10s.
            w = await asyncio.wait_for(
                asyncio.to_thread(whois.whois, domain),
                timeout=10.0
            )
            return {"raw": w, "domain": domain}
        except Exception as e:
            return {"error": str(e), "domain": domain}

    def parse(self, raw_data: Dict) -> Dict[str, Any]:
        """Parse les données Whois et calcule un score de risque."""
        if "error" in raw_data:
            return {
                "error": raw_data["error"],
                "domain": raw_data.get("domain"),
                "risk_score": 0,
                "risk_level": "low",
            }

        w = raw_data.get("raw", {})
        domain = raw_data.get("domain")

        # Normaliser les champs (python-whois retourne parfois des listes)
        def first(val):
            if isinstance(val, list):
                return val[0] if val else None
            return val

        def to_str(val):
            v = first(val)
            if isinstance(v, datetime):
                return v.isoformat()
            return str(v) if v else None

        registrar       = first(w.get("registrar"))
        registrant_name = first(w.get("name"))
        registrant_org  = first(w.get("org"))
        country         = first(w.get("country"))
        creation_date   = first(w.get("creation_date"))
        expiration_date = first(w.get("expiration_date"))
        updated_date    = first(w.get("updated_date"))
        name_servers    = w.get("name_servers", [])
        status          = w.get("status", [])
        emails          = w.get("emails", [])
        dnssec          = w.get("dnssec")

        # Normaliser name_servers
        if isinstance(name_servers, str):
            name_servers = [name_servers]
        name_servers = list({str(ns).lower() for ns in (name_servers or [])})

        # Normaliser status
        if isinstance(status, str):
            status = [status]

        # Normaliser emails
        if isinstance(emails, str):
            emails = [emails]

        # Calcul de l'âge du domaine
        domain_age_days = None
        recently_created = False
        if isinstance(creation_date, datetime):
            now = datetime.now(timezone.utc)
            if creation_date.tzinfo is None:
                creation_date = creation_date.replace(tzinfo=timezone.utc)
            domain_age_days = (now - creation_date).days
            recently_created = domain_age_days < 30

        # Vérifier si le domaine expire bientôt
        expiring_soon = False
        if isinstance(expiration_date, datetime):
            now = datetime.now(timezone.utc)
            if expiration_date.tzinfo is None:
                expiration_date = expiration_date.replace(tzinfo=timezone.utc)
            days_until_expiry = (expiration_date - now).days
            expiring_soon = 0 < days_until_expiry < 30

        # Privacy protection (masquage des données registrant)
        privacy_protected = any(
            kw in str(registrant_name or "").lower() + str(registrant_org or "").lower()
            for kw in ["privacy", "proxy", "whoisguard", "protected", "redacted", "domains by proxy"]
        )

        # Score de risque
        risk_score = 0.0
        if recently_created:
            risk_score += 40   # domaine très récent = suspect
        if expiring_soon:
            risk_score += 15
        if not registrar:
            risk_score += 20
        if privacy_protected:
            risk_score += 10   # pas forcément malveillant mais notable
        if not name_servers:
            risk_score += 15

        risk_score = min(risk_score, 100)

        return {
            "domain": domain,
            "registrar": registrar,
            "registrant_name": registrant_name,
            "registrant_org": registrant_org,
            "country": country,
            "creation_date": to_str(creation_date),
            "expiration_date": to_str(expiration_date),
            "updated_date": to_str(updated_date),
            "domain_age_days": domain_age_days,
            "recently_created": recently_created,
            "expiring_soon": expiring_soon,
            "privacy_protected": privacy_protected,
            "name_servers": name_servers[:6],
            "status": status[:4] if isinstance(status, list) else [str(status)],
            "emails": list(set(emails or []))[:5],
            "dnssec": str(dnssec) if dnssec else "unsigned",
            "risk_score": round(risk_score),
            "risk_level": (
                "critical" if risk_score >= 75 else
                "high"     if risk_score >= 50 else
                "medium"   if risk_score >= 25 else
                "low"
            ),
        }
