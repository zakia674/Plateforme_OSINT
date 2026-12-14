"""
CISA KEV Scraper — Known Exploited Vulnerabilities Catalog
Source : https://www.cisa.gov/known-exploited-vulnerabilities-catalog
API    : https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json

Aucune clé API requise. Catalogue public mis à jour régulièrement.
Mis en cache localement pour éviter des requêtes répétées.
"""
import os
import json
import logging
import httpx
from typing import Set, Dict, Any, List, Optional
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

CISA_KEV_URL   = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
CACHE_PATH     = "data/raw/cisa_kev.json"
CACHE_MAX_AGE  = 86400  # 24h en secondes


class CisaKevScraper:
    """
    Charge le catalogue CISA KEV et permet de vérifier si des CVEs
    sont répertoriées comme exploitées activement.
    Cache local de 24h pour limiter les requêtes réseau.
    """

    def __init__(self):
        self._kev_set: Optional[Set[str]] = None  # CVE IDs indexés
        self._catalog: List[Dict] = []             # entrées complètes

    async def _load(self) -> bool:
        """
        Charge le catalogue KEV (cache local ou téléchargement).
        Retourne True si chargement réussi.
        """
        # Vérifier si le cache local est valide (< 24h)
        if os.path.exists(CACHE_PATH):
            age = (datetime.now(timezone.utc).timestamp()
                   - os.path.getmtime(CACHE_PATH))
            if age < CACHE_MAX_AGE:
                try:
                    with open(CACHE_PATH, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    self._catalog = data.get("vulnerabilities", [])
                    self._kev_set = {
                        v["cveID"].upper()
                        for v in self._catalog
                        if v.get("cveID")
                    }
                    logger.debug(f"CISA KEV : cache local ({len(self._kev_set)} entrées)")
                    return True
                except Exception as e:
                    logger.warning(f"CISA KEV cache corrompu : {e}")

        # Télécharger le catalogue
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(CISA_KEV_URL)
            resp.raise_for_status()
            data = resp.json()

            # Sauvegarder en cache
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            with open(CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f)

            self._catalog = data.get("vulnerabilities", [])
            self._kev_set = {
                v["cveID"].upper()
                for v in self._catalog
                if v.get("cveID")
            }
            logger.info(f"CISA KEV : {len(self._kev_set)} entrées téléchargées")
            return True

        except Exception as e:
            logger.warning(f"CISA KEV indisponible : {type(e).__name__} — {e}")
            self._kev_set = set()
            return False

    async def check_cves(self, cve_list: List[str]) -> Dict[str, Any]:
        """
        Vérifie une liste de CVE IDs contre le catalogue KEV.

        Args:
            cve_list: liste de chaînes CVE (ex: ["CVE-2021-44228", "CVE-2017-0144"])

        Returns:
            {
                "kev_count": int,
                "has_known_exploited_vulnerability": bool,
                "kev_cves": List[str]   # CVEs présentes dans KEV
            }
        """
        if not cve_list:
            return {
                "kev_count": None,
                "has_known_exploited_vulnerability": None,
                "kev_cves": [],
            }

        if self._kev_set is None:
            await self._load()

        normalized = [c.strip().upper() for c in cve_list if c and c.strip()]
        kev_matches = [c for c in normalized if c in self._kev_set]

        return {
            "kev_count": len(kev_matches),
            "has_known_exploited_vulnerability": len(kev_matches) > 0,
            "kev_cves": kev_matches,
        }
