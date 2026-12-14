"""
ThreatFox Scraper — IOC malveillants (IPs et domaines)
API officielle : https://threatfox.abuse.ch/api/
Clé gratuite sur : https://auth.abuse.ch/

Sans clé API : utilise le CSV public (mis à jour toutes les 5 min)
  https://threatfox.abuse.ch/export/csv/recent/
"""
import os
import re
import csv
import io
import httpx
import logging
from typing import Dict, Any, List
from dotenv import load_dotenv
from backend.scrapers.base_scraper import BaseScraper

load_dotenv()
logger = logging.getLogger(__name__)

THREATFOX_API = "https://threatfox-api.abuse.ch/api/v1/"
THREATFOX_CSV = "https://threatfox.abuse.ch/export/csv/recent/"

# Regex pour détecter une adresse IPv4
_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")

def _is_ip(value: str) -> bool:
    """Retourne True si la valeur ressemble à une IPv4."""
    return bool(_IP_RE.match(value.strip()))

def _looks_like_date(value: str) -> bool:
    """Retourne True si la valeur ressemble à une date (YYYY-MM-DD...)."""
    return bool(_DATE_RE.match(value.strip()))


class ThreatFoxScraper(BaseScraper):
    """Scraper pour récupérer les IOC malveillants depuis ThreatFox."""

    def __init__(self):
        super().__init__({'rate_limit': 1})
        self.api_key = os.getenv("THREATFOX_API_KEY")  # optionnel mais recommandé

    def _headers(self) -> Dict:
        h = {"Accept": "application/json"}
        if self.api_key:
            h["Auth-Key"] = self.api_key
        return h

    async def scrape(self, target: str = "iocs", limit: int = 1000) -> Dict[str, Any]:
        """
        Récupère les IOC depuis ThreatFox.
        Si une clé API est disponible → API JSON.
        Sinon → CSV public (pas de clé requise).
        """
        if self.api_key:
            return await self._fetch_api(limit)
        else:
            logger.info("Pas de THREATFOX_API_KEY — utilisation du CSV public")
            return await self._fetch_csv()

    async def _fetch_api(self, limit: int) -> Dict[str, Any]:
        """Appel API JSON avec Auth-Key. Fallback CSV si 403/401."""
        payload = {"query": "get_iocs", "limit": limit}
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                THREATFOX_API,
                json=payload,
                headers=self._headers()
            )
        if resp.status_code in (401, 403):
            logger.warning(f"ThreatFox API {resp.status_code} — fallback sur CSV public")
            return await self._fetch_csv()
        resp.raise_for_status()
        return resp.json()

    async def _fetch_csv(self) -> Dict[str, Any]:
        """
        Télécharge le CSV public ThreatFox (sans authentification).
        Format positionnel (pas d'en-tête) :
          0:dateadded, 1:id, 2:ioc, 3:ioc_type, 4:threat_type,
          5:fk_malware, 6:malware_alias, 7:malware_printable,
          8:last_seen, 9:confidence_level, 10:anonymous,
          11:reference, 12:tags, 13:nb_reports, 14:reporter

        ATTENTION : malware_alias (col 6) peut contenir des virgules entre guillemets.
        Le csv.reader gère les guillemets correctement mais on valide chaque champ.
        """
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                THREATFOX_CSV,
                headers={"User-Agent": "osint-platform/1.0"}
            )
        resp.raise_for_status()

        iocs = []
        reader = csv.reader(io.StringIO(resp.text))

        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            # Nettoyer les guillemets/espaces colonne par colonne
            row = [c.strip().strip('"').strip() for c in row]
            if len(row) < 4:
                continue

            ioc_value  = row[2]
            ioc_type   = row[3]
            first_seen = row[0]

            # Champs positionnels — lire avec fallback explicite
            threat_type       = row[4]  if len(row) > 4  else ""
            malware_alias     = row[6]  if len(row) > 6  else ""
            malware_printable = row[7]  if len(row) > 7  else ""
            confidence_raw    = row[9]  if len(row) > 9  else ""
            tags_raw          = row[12] if len(row) > 12 else ""

            # --- confidence_level : doit être un entier 0-100, sinon None ---
            try:
                cl = int(float(confidence_raw)) if confidence_raw.strip() else None
                confidence = cl if cl is not None and 0 <= cl <= 100 else None
                if cl is not None and confidence is None:
                    logger.debug(
                        f"ThreatFox CSV : confidence_level hors plage '{confidence_raw}' "
                        f"pour IOC {ioc_value} → None"
                    )
            except (ValueError, TypeError):
                logger.debug(
                    f"ThreatFox CSV : confidence_level invalide '{confidence_raw}' "
                    f"pour IOC {ioc_value} → None"
                )
                confidence = None

            # --- tags : liste propre ---
            tags = [t.strip() for t in tags_raw.split(",") if t.strip()]

            # --- malware_family : ne doit pas être une date ou un nombre ---
            # Si malware_printable ressemble à une date ou un entier, utiliser malware_alias
            malware = malware_printable or malware_alias
            if malware and (malware.isdigit() or _looks_like_date(malware)):
                malware = malware_alias or ""

            iocs.append({
                "ioc":              ioc_value,
                "ioc_type":         ioc_type,
                "threat_type":      threat_type,
                "malware":          malware,
                "malware_alias":    malware_alias,
                "confidence_level": confidence,
                "first_seen":       first_seen,
                "tags":             tags,
            })

        return {"query_status": "ok", "data": iocs}

    def parse(self, raw_data: Dict) -> Dict[str, Any]:
        """
        Parse la réponse ThreatFox et extrait IPs + domaines uniques.
        Retourne { ips: [...], domains: [...], total_iocs: N }
        """
        if raw_data.get("query_status") != "ok":
            return {
                "error": f"ThreatFox error: {raw_data.get('query_status')}",
                "ips": [], "domains": [], "total_iocs": 0
            }

        iocs = raw_data.get("data", []) or []
        ips     = {}   # ip -> metadata
        domains = {}   # domain -> metadata

        for ioc in iocs:
            ioc_value = ioc.get("ioc", "")
            ioc_type  = ioc.get("ioc_type", "")
            malware   = ioc.get("malware", "")
            malware_alias = ioc.get("malware_alias", "")
            first_seen = ioc.get("first_seen", "")
            tags       = ioc.get("tags") or []
            confidence = ioc.get("confidence_level")  # None si absent/invalide
            threat_type = ioc.get("threat_type", "")

            meta = {
                "malware_family": malware,
                "malware_alias": malware_alias,
                "first_seen": first_seen,
                "tags": tags,
                "confidence_level": confidence,
                "threat_type": threat_type,
                "source": "threatfox",
                "label": 1,  # tous les IOC ThreatFox = malicious
            }

            # IP (peut contenir port : "1.2.3.4:80")
            if ioc_type in ("ip:port", "ip"):
                ip = ioc_value.split(":")[0].strip()
                if ip and ip not in ips:
                    ips[ip] = {**meta, "ip": ip}

            # Domaine — on s'assure que ce n'est pas une IP déguisée
            elif ioc_type in ("domain", "url", "hostname"):
                domain = ioc_value.split("/")[2] if "://" in ioc_value else ioc_value.split("/")[0]
                domain = domain.split(":")[0].strip().lower()
                # Rejeter si c'est une IPv4 (ThreatFox met parfois des IPs en ioc_type=domain)
                if domain and not _is_ip(domain) and domain not in domains:
                    domains[domain] = {**meta, "domain": domain}
                elif domain and _is_ip(domain) and domain not in ips:
                    # Récupérer dans le bon bucket
                    ips[domain] = {**meta, "ip": domain}

        return {
            "ips":        list(ips.values()),
            "domains":    list(domains.values()),
            "total_iocs": len(iocs),
            "unique_ips": len(ips),
            "unique_domains": len(domains),
            "risk_score": 100,
            "risk_level": "critical",
        }

    async def get_iocs(self, limit: int = 1000) -> Dict[str, Any]:
        """Méthode de haut niveau : récupère + parse les IOC."""
        try:
            raw = await self.scrape(limit=limit)
            parsed = self.parse(raw)
            logger.info(
                f"ThreatFox: {parsed.get('unique_ips')} IPs, "
                f"{parsed.get('unique_domains')} domaines récupérés"
            )
            return {"status": "success", "data": parsed}
        except Exception as e:
            logger.error(f"ThreatFox error: {e}")
            return {"status": "error", "error": str(e)}
