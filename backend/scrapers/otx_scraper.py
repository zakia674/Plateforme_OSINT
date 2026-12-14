"""
AlienVault OTX Scraper — Threat Intelligence
API officielle : https://otx.alienvault.com/api/v1/

Clé gratuite sur : https://otx.alienvault.com/ → Settings → API Key

Supporte : IP, domaine
Retourne les mêmes clés que ThreatFox :
  malware_family, threat_type, tags, first_seen, confidence_level

Gestion robuste des erreurs : un timeout/rate-limit OTX
n'interrompt pas la génération du dataset.
"""
import os
import asyncio
import logging
import httpx
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

OTX_BASE = "https://otx.alienvault.com/api/v1"

# Sections OTX disponibles par type de cible
OTX_SECTIONS = {
    "ip":     ["general", "malware", "reputation"],       # passive_dns retiré — trop lent
    "domain": ["general", "malware", "url_list"],         # passive_dns retiré — trop lent
}


class OTXScraper:
    """
    Scraper AlienVault OTX.
    Retourne un dict compatible avec le schéma ThreatFox/dataset OSINT.
    """

    def __init__(self):
        self.api_key = os.getenv("OTX_API_KEY")
        if not self.api_key:
            logger.warning("OTX_API_KEY manquante — OTX désactivé")

    def _headers(self) -> Dict[str, str]:
        return {"X-OTX-API-KEY": self.api_key} if self.api_key else {}

    async def _get(self, url: str, timeout: int = 5) -> Optional[Dict]:
        """Requête GET avec gestion complète des erreurs."""
        if not self.api_key:
            return None
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(url, headers=self._headers())
            if resp.status_code == 429:
                logger.warning(f"OTX rate limit — attente 5s")
                await asyncio.sleep(5)
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.get(url, headers=self._headers())
            if resp.status_code != 200:
                logger.warning(f"OTX HTTP {resp.status_code} pour {url}")
                return None
            return resp.json()
        except asyncio.CancelledError:
            raise  # laisser remonter l'annulation proprement
        except httpx.TimeoutException:
            logger.warning(f"OTX timeout pour {url}")
            return None
        except Exception as e:
            logger.warning(f"OTX erreur pour {url}: {type(e).__name__}")
            return None

    async def _fetch_sections(self, target_type: str, target: str) -> Dict[str, Any]:
        """Récupère toutes les sections OTX pour une cible — séquentiellement."""
        sections = OTX_SECTIONS.get(target_type, ["general"])
        endpoint = "IPv4" if target_type == "ip" else "domain"
        results  = {}
        for section in sections:
            try:
                url = f"{OTX_BASE}/indicators/{endpoint}/{target}/{section}"
                results[section] = await self._get(url)
            except Exception as e:
                logger.debug(f"OTX {section} for {target}: {type(e).__name__}")
                results[section] = None
        return results

    def _parse_ip(self, sections: Dict) -> Dict[str, Any]:
        """Parse les données OTX pour une IP."""
        general    = sections.get("general") or {}
        malware    = sections.get("malware") or {}
        reputation = sections.get("reputation") or {}

        # Pulses (threat intel reports)
        pulses = general.get("pulse_info", {}).get("pulses", [])
        pulse_count = len(pulses)

        # Malware families
        malware_list = malware.get("data", [])
        families = list({
            m.get("detections", {}).get("avast") or
            m.get("detections", {}).get("microsoft") or
            m.get("hash", "")[:8]
            for m in malware_list[:10]
            if m.get("detections")
        } - {""})

        # Tags depuis les pulses
        all_tags = []
        for pulse in pulses[:5]:
            all_tags.extend(pulse.get("tags", []))
        tags = list(set(all_tags))[:10]

        # Threat types — extrait depuis le nom/description du pulse, pas les pays ciblés
        # "targeted_countries" contient des noms de pays (ex: "United Kingdom") → ne jamais
        # utiliser comme threat_type. Les catégories OTX réelles sont dans "name" ou "tags".
        threat_type_set = set()
        for pulse in pulses:
            # Source 1 : catégorie explicite du pulse si présente
            cat = pulse.get("malware_families")
            if isinstance(cat, list):
                for item in cat:
                    t = item.get("display_name") or item.get("id") or ""
                    if t:
                        threat_type_set.add(t)
            # Source 2 : tags signifiants (exclure les codes pays ISO 2 lettres)
            for tag in pulse.get("tags", []):
                if tag and len(tag) > 2 and tag.lower() not in (
                    "malware", "apt", "c2", "botnet", "phishing",
                    "ransomware", "trojan", "backdoor", "rat", "stealer"
                ):
                    pass  # tags trop génériques — on prend ceux ci-dessous
            # Source 3 : adversary peut indiquer le type de campagne
        # Fallback propre si aucune catégorie OTX disponible
        if not threat_type_set:
            if malware_list:
                threat_type_str = "malware"
            elif pulse_count > 0:
                threat_type_str = "threat_intelligence"
            else:
                threat_type_str = ""
        else:
            threat_type_str = ", ".join(sorted(threat_type_set)[:2])

        adversary = list({p.get("adversary", "") for p in pulses if p.get("adversary")})

        # Date première observation
        first_seen = ""
        if pulses:
            dates = [p.get("created", "") for p in pulses if p.get("created")]
            if dates:
                first_seen = min(dates)

        # Score de confiance basé sur le nombre de pulses
        confidence  = min(pulse_count * 10, 100) if pulse_count > 0 else 0

        # Score de risque OTX
        rep_data   = reputation.get("reputation") or {}
        otx_score  = rep_data.get("threat_score", 0) if isinstance(rep_data, dict) else 0
        risk_score = max(otx_score, confidence)

        return {
            "otx_pulse_count":  pulse_count,
            "otx_malware_count": len(malware_list),
            "otx_adversaries":  adversary[:3],
            "malware_family":   ", ".join(families[:3]) if families else "",
            "threat_type":      threat_type_str,
            "tags":             tags,
            "first_seen":       first_seen,
            "confidence_level": confidence,
            "otx_risk_score":   risk_score,
            "source_detail":    "otx",
        }

    def _parse_domain(self, sections: Dict) -> Dict[str, Any]:
        """Parse les données OTX pour un domaine."""
        general  = sections.get("general") or {}
        malware  = sections.get("malware") or {}
        url_list = sections.get("url_list") or {}

        pulses      = general.get("pulse_info", {}).get("pulses", [])
        malware_list = malware.get("data", [])
        urls        = url_list.get("url_list", [])

        # Malware depuis les URLs
        url_malware = list({
            u.get("result", {}).get("safebrowsing", {}).get("threat_type", "")
            for u in urls[:20]
            if u.get("result", {}).get("safebrowsing")
        } - {""})

        # Tags
        all_tags = []
        for pulse in pulses[:5]:
            all_tags.extend(pulse.get("tags", []))
        tags = list(set(all_tags))[:10]

        # Adversaires
        adversary = list({p.get("adversary", "") for p in pulses if p.get("adversary")})

        first_seen = ""
        if pulses:
            dates = [p.get("created", "") for p in pulses if p.get("created")]
            if dates:
                first_seen = min(dates)

        pulse_count = len(pulses)
        confidence  = min(pulse_count * 10, 100)

        return {
            "otx_pulse_count":   pulse_count,
            "otx_malware_count": len(malware_list),
            "otx_adversaries":   adversary[:3],
            "malware_family":    ", ".join(url_malware[:3]) if url_malware else "",
            "threat_type":       "phishing" if url_malware else ("malware" if malware_list else ""),
            "tags":              tags,
            "first_seen":        first_seen,
            "confidence_level":  confidence,
            "otx_risk_score":    confidence,
            "source_detail":     "otx",
        }

    async def query_ip(self, ip: str) -> Dict[str, Any]:
        """Interroge OTX pour une IP. Retourne dict compatible ThreatFox."""
        try:
            sections = await self._fetch_sections("ip", ip)
            return self._parse_ip(sections)
        except Exception as e:
            logger.warning(f"OTX query_ip {ip}: {e}")
            return self._empty_result()

    async def query_domain(self, domain: str) -> Dict[str, Any]:
        """Interroge OTX pour un domaine. Retourne dict compatible ThreatFox."""
        try:
            sections = await self._fetch_sections("domain", domain)
            return self._parse_domain(sections)
        except Exception as e:
            logger.warning(f"OTX query_domain {domain}: {e}")
            return self._empty_result()

    def _empty_result(self) -> Dict[str, Any]:
        """Résultat vide si OTX est indisponible."""
        return {
            "otx_pulse_count":   0,
            "otx_malware_count": 0,
            "otx_adversaries":   [],
            "malware_family":    "",
            "threat_type":       "",
            "tags":              [],
            "first_seen":        "",
            "confidence_level":  0,
            "otx_risk_score":    0,
            "source_detail":     "otx_unavailable",
        }

    def merge_with_meta(self, base_meta: Dict, otx_data: Dict) -> Dict:
        """
        Fusionne les métadonnées existantes avec les données OTX.
        Les champs OTX enrichissent sans écraser les données ThreatFox.
        Compatible avec le schéma dataset existant.
        """
        merged = dict(base_meta)

        # Enrichir malware_family si vide
        if not merged.get("malware_family") and otx_data.get("malware_family"):
            merged["malware_family"] = otx_data["malware_family"]

        # Enrichir threat_type si vide
        if not merged.get("threat_type") and otx_data.get("threat_type"):
            merged["threat_type"] = otx_data["threat_type"]

        # Fusionner les tags (union)
        base_tags = merged.get("tags") or []
        otx_tags  = otx_data.get("tags") or []
        if isinstance(base_tags, str):
            base_tags = [t for t in base_tags.split("|") if t]
        merged["tags"] = list(set(base_tags) | set(otx_tags))[:15]

        # Utiliser first_seen OTX si absent
        if not merged.get("first_seen") and otx_data.get("first_seen"):
            merged["first_seen"] = otx_data["first_seen"]

        # Prendre le confidence_level le plus élevé
        base_conf = int(merged.get("confidence_level") or 0)
        otx_conf  = int(otx_data.get("confidence_level") or 0)
        merged["confidence_level"] = max(base_conf, otx_conf)

        # Stocker le score OTX comme info supplémentaire
        merged["otx_pulse_count"]  = otx_data.get("otx_pulse_count", 0)
        merged["otx_risk_score"]   = otx_data.get("otx_risk_score", 0)

        return merged
