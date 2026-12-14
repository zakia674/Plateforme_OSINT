"""
URLhaus Scraper — Malicious URLs & Domains
API officielle : https://urlhaus-api.abuse.ch/v1/
Clé optionnelle sur : https://auth.abuse.ch/ (même compte que ThreatFox)

Détection automatique du type de cible :
  - URL (http:// / https://) → POST /v1/url/ {"url": target}
  - Host/domaine/IP          → POST /v1/host/ {"host": target}

Aucune clé API requise pour les requêtes publiques.
"""
import os
import asyncio
import logging
import httpx
from typing import Dict, Any, List
from dotenv import load_dotenv
from backend.scrapers.base_scraper import BaseScraper

load_dotenv()
logger = logging.getLogger(__name__)

URLHAUS_API = "https://urlhaus-api.abuse.ch/v1/"


class URLhausScraper(BaseScraper):
    """
    Scraper URLhaus.
    Retourne un dict compatible avec le schéma ThreatFox/OTX/dataset OSINT.
    """

    def __init__(self):
        super().__init__({"rate_limit": 10})  # rate limit élevé, concurrence gérée par Semaphore
        self.api_key = os.getenv("URLHAUS_API_KEY")  # optionnel pour les requêtes publiques

    def _headers(self) -> Dict[str, str]:
        h = {}
        if self.api_key:
            h["Auth-Key"] = self.api_key
        return h

    def _resolve_endpoint(self, target: str):
        """Détecte automatiquement l'endpoint et le payload selon le type de cible."""
        if target.startswith("http://") or target.startswith("https://"):
            return URLHAUS_API + "url/", {"url": target}
        return URLHAUS_API + "host/", {"host": target}

    async def scrape(self, target: str) -> Dict[str, Any]:
        """Appelle l'endpoint URLhaus adapté au type de cible (URL ou host)."""
        await asyncio.sleep(0.1)  # petit délai poli, non bloquant
        endpoint, payload = self._resolve_endpoint(target)
        logger.debug(f"URLhaus endpoint={endpoint} payload={payload}")
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(
                    endpoint,
                    data=payload,
                    headers=self._headers()
                )
            logger.debug(f"URLhaus status_code={resp.status_code} response={resp.text[:500]}")
            if resp.status_code == 401:
                logger.warning("URLhaus : clé API invalide (401)")
                return {"query_status": "unauthorized"}
            if resp.status_code == 429:
                logger.warning("URLhaus : rate limit (429)")
                return {"query_status": "rate_limited"}
            resp.raise_for_status()
            return resp.json()
        except httpx.TimeoutException:
            logger.warning(f"URLhaus timeout pour {target}")
            return {"query_status": "timeout"}
        except Exception as e:
            logger.warning(f"URLhaus erreur pour {target}: {type(e).__name__}")
            return {"query_status": "error"}

    def parse(self, raw_data: Dict) -> Dict[str, Any]:
        """Parse la réponse URLhaus et retourne les champs compatibles dataset."""
        status = raw_data.get("query_status", "no_results")

        if status not in ("is_host", "is_url", "ok"):
            return self._empty_result()

        urls_data: List[Dict] = raw_data.get("urls", []) or []

        # Pour l'endpoint /url/, la réponse est l'URL elle-même (pas de liste "urls")
        if not urls_data and status in ("is_url", "ok") and raw_data.get("url"):
            urls_data = [raw_data]

        # -- Malware families --
        families = list({
            u.get("threat", "").lower()
            for u in urls_data
            if u.get("threat")
        } - {""})

        # -- Tags --
        all_tags: List[str] = []
        for u in urls_data:
            tags = u.get("tags") or []
            if isinstance(tags, list):
                all_tags.extend([t for t in tags if t and isinstance(t, str)])
        tags = list(set(all_tags))[:15]

        # -- URL statuses --
        statuses = list({u.get("url_status", "") for u in urls_data if u.get("url_status")} - {""})

        # -- Reporters --
        reporters = list({u.get("reporter", "") for u in urls_data if u.get("reporter")} - {""})

        # -- First seen --
        dates = [u.get("date_added", "") for u in urls_data if u.get("date_added")]
        first_seen = min(dates) if dates else ""

        # -- Payload info --
        payloads = []
        for u in urls_data[:5]:
            payload_info = u.get("payloads")
            if payload_info and isinstance(payload_info, list):
                for p in payload_info[:2]:
                    sig = p.get("signature") or p.get("filename") or ""
                    if sig:
                        payloads.append(sig)

        # -- Confidence score --
        online_count  = sum(1 for u in urls_data if u.get("url_status") == "online")
        offline_count = sum(1 for u in urls_data if u.get("url_status") == "offline")
        total         = len(urls_data)

        confidence = 0
        if total > 0:
            confidence = min(total * 15, 100)
            if online_count > 0:
                confidence = min(confidence + 20, 100)

        risk_score = confidence
        risk_level = (
            "critical" if risk_score >= 75 else
            "high"     if risk_score >= 50 else
            "medium"   if risk_score >= 25 else
            "low"
        )

        return {
            "urlhaus_url_count":  total,
            "urlhaus_online":     online_count,
            "urlhaus_offline":    offline_count,
            "url_statuses":       statuses,
            "reporters":          reporters[:5],
            "payloads":           payloads[:5],
            "malware_family":     ", ".join(families[:3]) if families else "",
            "threat_type":        families[0] if families else ("malware" if total > 0 else ""),
            "tags":               tags,
            "first_seen":         first_seen,
            "confidence_level":   confidence,
            "risk_score":         risk_score,
            "risk_level":         risk_level,
            "source_detail":      "urlhaus",
        }

    def _empty_result(self) -> Dict[str, Any]:
        return {
            "urlhaus_url_count":  0,
            "urlhaus_online":     0,
            "urlhaus_offline":    0,
            "url_statuses":       [],
            "reporters":          [],
            "payloads":           [],
            "malware_family":     "",
            "threat_type":        "",
            "tags":               [],
            "first_seen":         "",
            "confidence_level":   0,
            "risk_score":         0,
            "risk_level":         "low",
            "source_detail":      "urlhaus_no_result",
        }

    async def get_recent_urls(self, limit: int = 200) -> List[Dict[str, Any]]:
        """
        Récupère les URLs malveillantes récentes depuis URLhaus (endpoint /urls/recent/).
        Retourne une liste de dicts avec url, threat, tags, date_added, url_status.
        Aucune clé API requise.
        """
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(
                    URLHAUS_API + "urls/recent/",
                    headers=self._headers()
                )
            logger.debug(f"URLhaus recent urls status={resp.status_code}")
            resp.raise_for_status()
            data = resp.json()
            urls = data.get("urls", []) or []
            # Filtrer uniquement les URLs online (ou récemment détectées)
            result = []
            for u in urls[:limit]:
                url_val = u.get("url", "")
                if not url_val:
                    continue
                result.append({
                    "url":        url_val,
                    "threat":     u.get("threat", ""),
                    "tags":       u.get("tags") or [],
                    "date_added": u.get("date_added", ""),
                    "url_status": u.get("url_status", ""),
                    "host":       u.get("host", ""),
                    "payloads":   u.get("payloads") or [],
                })
            logger.info(f"URLhaus recent_urls : {len(result)} URLs récupérées")
            return result
        except Exception as e:
            logger.warning(f"URLhaus get_recent_urls: {type(e).__name__} — {e}")
            return []

    async def query(self, target: str) -> Dict[str, Any]:
        """Point d'entrée principal : scrape + parse avec protection totale."""
        try:
            raw  = await self.scrape(target)
            data = self.parse(raw)
            return data
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"URLhaus query {target}: {type(e).__name__}")
            return self._empty_result()

    def merge_with_meta(self, base_meta: Dict, urlhaus_data: Dict) -> Dict:
        """
        Fusionne les métadonnées existantes avec les données URLhaus.
        Respecte le schéma dataset sans créer de nouvelles colonnes.
        """
        merged = dict(base_meta)

        # malware_family : compléter si absent
        if not merged.get("malware_family") and urlhaus_data.get("malware_family"):
            merged["malware_family"] = urlhaus_data["malware_family"]

        # threat_type : compléter si absent
        if not merged.get("threat_type") and urlhaus_data.get("threat_type"):
            merged["threat_type"] = urlhaus_data["threat_type"]

        # tags : union sans doublons, sans chaînes vides, max 15
        base_tags = merged.get("tags") or []
        if isinstance(base_tags, str):
            base_tags = [t for t in base_tags.split("|") if t.strip()]
        uh_tags = [t for t in (urlhaus_data.get("tags") or []) if t and isinstance(t, str)]
        merged["tags"] = list(set(base_tags) | set(uh_tags))[:15]

        # first_seen : URLhaus seulement si absent
        if not merged.get("first_seen") and urlhaus_data.get("first_seen"):
            merged["first_seen"] = urlhaus_data["first_seen"]

        # confidence_level : max entre toutes les sources
        base_conf = int(merged.get("confidence_level") or 0)
        uh_conf   = int(urlhaus_data.get("confidence_level") or 0)
        merged["confidence_level"] = max(base_conf, uh_conf)

        return merged
