"""
VirusTotal Scraper — backend/scrapers/virustotal_scraper.py

Architecture robuste :
  - Cache local persistant (JSON) : évite les requêtes redondantes entre runs
  - Rate limiter global sérialisé : 1 requête toutes les 16s (free tier 4/min)
  - Gestion HTTP 429 avec Retry-After + backoff contrôlé
  - Circuit breaker : cooldown automatique après N 429 consécutifs
  - Timeout strict par requête
  - None strict si VT indisponible (jamais 0 par défaut sur erreur)
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from backend.scrapers.base_scraper import BaseScraper

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

_VT_MIN_INTERVAL: float = 16.0        # 60s / 4 req/min + marge
_VT_REQUEST_TIMEOUT: float = 20.0     # timeout strict par requête
_VT_MAX_RETRIES: int = 3              # tentatives max après 429
_VT_MAX_RETRY_WAIT: float = 120.0     # attente max totale sur retry (s)
_VT_CB_THRESHOLD: int = 4            # 429 consécutifs avant circuit open
_VT_CB_COOLDOWN: float = 300.0       # cooldown circuit breaker (5 min)
_VT_CACHE_PATH: Path = Path("data/processed/vt_cache.json")
_VT_BASE_URL = "https://www.virustotal.com/api/v3"

# ---------------------------------------------------------------------------
# État global partagé (singleton par process asyncio)
# ---------------------------------------------------------------------------

class _VTState:
    """Singleton d'état global pour le rate limiter et circuit breaker VT."""
    _instance: Optional["_VTState"] = None

    def __init__(self):
        self.lock: asyncio.Lock = None          # créé lazily dans la boucle courante
        self.last_call: float = 0.0
        self.consecutive_429: int = 0
        self.circuit_open_until: float = 0.0   # timestamp monotonic
        self._cache: Dict[str, Any] = {}
        self._cache_loaded: bool = False

    @classmethod
    def get(cls) -> "_VTState":
        if cls._instance is None:
            cls._instance = _VTState()
        return cls._instance

    def get_lock(self) -> asyncio.Lock:
        if self.lock is None:
            self.lock = asyncio.Lock()
        return self.lock

    # --- Cache ---

    def _load_cache(self) -> None:
        if self._cache_loaded:
            return
        if _VT_CACHE_PATH.exists():
            try:
                self._cache = json.loads(_VT_CACHE_PATH.read_text(encoding="utf-8"))
                logger.debug("[VT] Cache chargé : %d entrées", len(self._cache))
            except Exception as e:
                logger.warning("[VT] Cache illisible : %s — réinitialisé", e)
                self._cache = {}
        self._cache_loaded = True

    def cache_get(self, key: str) -> Optional[Dict]:
        self._load_cache()
        return self._cache.get(key)

    def cache_set(self, key: str, value: Dict) -> None:
        self._load_cache()
        self._cache[key] = value
        try:
            _VT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _VT_CACHE_PATH.write_text(
                json.dumps(self._cache, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
        except Exception as e:
            logger.warning("[VT] Impossible de sauvegarder le cache : %s", e)

    # --- Circuit breaker ---

    def is_circuit_open(self) -> bool:
        if self.circuit_open_until == 0.0:
            return False
        if time.monotonic() < self.circuit_open_until:
            return True
        # Cooldown terminé → circuit se referme
        logger.info("[VT] Circuit CLOSED — reprise des requêtes")
        self.circuit_open_until = 0.0
        self.consecutive_429 = 0
        return False

    def record_429(self) -> None:
        self.consecutive_429 += 1
        logger.warning("[VT] 429 -> %d consécutif(s)", self.consecutive_429)
        if self.consecutive_429 >= _VT_CB_THRESHOLD:
            self.circuit_open_until = time.monotonic() + _VT_CB_COOLDOWN
            logger.warning(
                "[VT] Circuit OPEN — cooldown %ds (jusqu'à +%.0fs)",
                int(_VT_CB_COOLDOWN), _VT_CB_COOLDOWN
            )

    def record_success(self) -> None:
        if self.consecutive_429 > 0:
            logger.info("[VT] Requête réussie — compteur 429 remis à zéro")
        self.consecutive_429 = 0


_state = _VTState.get()


# ---------------------------------------------------------------------------
# Rate limiter global
# ---------------------------------------------------------------------------

async def _vt_rate_limit() -> None:
    """Sérialise tous les appels VT : max 4/min via lock global."""
    async with _state.get_lock():
        now = time.monotonic()
        elapsed = now - _state.last_call
        if elapsed < _VT_MIN_INTERVAL:
            wait = _VT_MIN_INTERVAL - elapsed
            logger.debug("[VT] Rate limit : attente %.1fs", wait)
            await asyncio.sleep(wait)
        _state.last_call = time.monotonic()


# ---------------------------------------------------------------------------
# Requête HTTP avec retry + circuit breaker
# ---------------------------------------------------------------------------

async def _vt_get(url: str, api_key: str) -> Optional[Dict]:
    """
    GET VirusTotal avec :
      - Vérification circuit breaker avant toute requête
      - Rate limiting global
      - Timeout strict
      - Retry sur 429 avec lecture Retry-After
      - None si indisponible (jamais {} silencieux)
    """
    headers = {"x-apikey": api_key}

    for attempt in range(_VT_MAX_RETRIES + 1):
        # --- Circuit breaker ---
        if _state.is_circuit_open():
            logger.warning("[VT] Circuit OPEN — requête annulée")
            return None

        # --- Rate limiter ---
        await _vt_rate_limit()

        # --- Requête ---
        logger.debug("[VT] Request %s (tentative %d)", url, attempt + 1)
        try:
            async with httpx.AsyncClient(timeout=_VT_REQUEST_TIMEOUT) as client:
                resp = await client.get(url, headers=headers)
        except httpx.TimeoutException:
            logger.warning("[VT] Timeout sur %s", url)
            return None
        except Exception as e:
            logger.warning("[VT] Erreur réseau : %s", e)
            return None

        # --- 200 OK ---
        if resp.status_code == 200:
            _state.record_success()
            try:
                return resp.json()
            except Exception:
                logger.warning("[VT] Réponse non-JSON")
                return None

        # --- 404 : cible inconnue de VT (pas une erreur API) ---
        if resp.status_code == 404:
            logger.debug("[VT] 404 pour %s — cible inconnue", url)
            return {"data": {"attributes": {"last_analysis_stats": {
                "malicious": 0, "suspicious": 0, "harmless": 0, "undetected": 0
            }}}}

        # --- 429 : rate limit dépassé ---
        if resp.status_code == 429:
            _state.record_429()

            # Lire Retry-After si disponible
            retry_after_raw = resp.headers.get("Retry-After", "")
            try:
                retry_after = min(float(retry_after_raw), _VT_MAX_RETRY_WAIT)
            except (ValueError, TypeError):
                # Backoff exponentiel contrôlé si pas de Retry-After
                retry_after = min(30.0 * (2 ** attempt), _VT_MAX_RETRY_WAIT)

            if attempt < _VT_MAX_RETRIES and not _state.is_circuit_open():
                logger.warning(
                    "[VT] 429 -> cooldown %.0fs (tentative %d/%d)",
                    retry_after, attempt + 1, _VT_MAX_RETRIES
                )
                await asyncio.sleep(retry_after)
                continue

            logger.warning("[VT] Unavailable -> None (429 max retries atteint)")
            return None

        # --- Autres erreurs (401, 403, 5xx) ---
        logger.warning("[VT] HTTP %d pour %s — Unavailable -> None", resp.status_code, url)
        return None

    logger.warning("[VT] Unavailable -> None (toutes tentatives épuisées)")
    return None


# ---------------------------------------------------------------------------
# Parser — None strict si pas de données VT
# ---------------------------------------------------------------------------

def _parse_stats(raw: Optional[Dict]) -> Optional[Dict]:
    """
    Parse les stats VT.
    Retourne None si raw est None ou mal formé (pas de 0 par défaut sur erreur).
    Retourne un dict avec les valeurs réelles si VT a répondu.
    """
    if raw is None:
        return None
    try:
        stats = raw["data"]["attributes"]["last_analysis_stats"]
    except (KeyError, TypeError):
        return None

    malicious  = stats.get("malicious", 0)
    suspicious = stats.get("suspicious", 0)
    score      = min(malicious * 20 + suspicious * 10, 100)

    return {
        "malicious":  malicious,
        "suspicious": suspicious,
        "harmless":   stats.get("harmless", 0),
        "undetected": stats.get("undetected", 0),
        "risk_score": score,
        "risk_level": (
            "critical" if score >= 75 else
            "high"     if score >= 50 else
            "medium"   if score >= 25 else
            "low"
        ),
    }


def _parse_domain_stats(raw: Optional[Dict]) -> Optional[Dict]:
    """Parse les stats domaine VT. None si indisponible."""
    if raw is None:
        return None
    try:
        attrs = raw["data"]["attributes"]
        stats = attrs.get("last_analysis_stats", {})
    except (KeyError, TypeError):
        return None

    malicious  = stats.get("malicious", 0)
    suspicious = stats.get("suspicious", 0)
    score      = min(malicious * 20 + suspicious * 10, 100)

    return {
        "domain":        raw.get("data", {}).get("id"),
        "malicious":     malicious,
        "suspicious":    suspicious,
        "harmless":      stats.get("harmless", 0),
        "categories":    attrs.get("categories", {}),
        "reputation":    attrs.get("reputation", 0),
        "creation_date": attrs.get("creation_date"),
        "risk_score":    score,
        "risk_level": (
            "critical" if score >= 75 else
            "high"     if score >= 50 else
            "medium"   if score >= 25 else
            "low"
        ),
    }


# ---------------------------------------------------------------------------
# Scraper principal
# ---------------------------------------------------------------------------

class VirusTotalScraper(BaseScraper):

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("VIRUSTOTAL_API_KEY", "")

    def _no_key_result(self, target: str, source: str) -> Dict:
        return {
            "status": "error",
            "target": target,
            "source": source,
            "error": "VIRUSTOTAL_API_KEY manquante",
            "data": {"vt_malicious": None, "vt_suspicious": None},
        }

    # --- IP ---

    async def scrape(self, target: str) -> Optional[Dict]:
        """Scan une IP — avec cache."""
        if not self.api_key:
            return None
        cache_key = f"ip:{target}"
        cached = _state.cache_get(cache_key)
        if cached is not None:
            logger.info("[VT] Cache HIT ip:%s", target)
            return cached
        logger.info("[VT] Request ip:%s", target)
        raw = await _vt_get(f"{_VT_BASE_URL}/ip_addresses/{target}", self.api_key)
        if raw is not None:
            _state.cache_set(cache_key, raw)
        return raw

    def parse(self, raw_data: Optional[Dict]) -> Dict:
        parsed = _parse_stats(raw_data)
        if parsed is None:
            logger.info("[VT] Unavailable -> None (IP parse)")
            return {"vt_malicious": None, "vt_suspicious": None, "risk_score": None, "risk_level": None}
        return parsed

    async def process(self, target: str) -> Dict:
        if not self.api_key:
            return self._no_key_result(target, "VirusTotalScraper")
        try:
            raw    = await self.scrape(target)
            parsed = self.parse(raw)
            return {"status": "success", "target": target, "source": "VirusTotalScraper", "data": parsed}
        except Exception as e:
            logger.warning("[VT] process ip error: %s", e)
            return {"status": "error", "target": target, "source": "VirusTotalScraper", "error": str(e),
                    "data": {"vt_malicious": None, "vt_suspicious": None}}

    # --- Domain ---

    async def scrape_domain(self, domain: str) -> Optional[Dict]:
        if not self.api_key:
            return None
        cache_key = f"domain:{domain}"
        cached = _state.cache_get(cache_key)
        if cached is not None:
            logger.info("[VT] Cache HIT domain:%s", domain)
            return cached
        logger.info("[VT] Request domain:%s", domain)
        raw = await _vt_get(f"{_VT_BASE_URL}/domains/{domain}", self.api_key)
        if raw is not None:
            _state.cache_set(cache_key, raw)
        return raw

    def parse_domain(self, raw_data: Optional[Dict]) -> Dict:
        parsed = _parse_domain_stats(raw_data)
        if parsed is None:
            logger.info("[VT] Unavailable -> None (domain parse)")
            return {"vt_malicious": None, "vt_suspicious": None, "risk_score": None, "risk_level": None}
        return parsed

    async def process_domain(self, domain: str) -> Dict:
        if not self.api_key:
            return self._no_key_result(domain, "VirusTotalScraper")
        try:
            raw    = await self.scrape_domain(domain)
            parsed = self.parse_domain(raw)
            return {"status": "success", "target": domain, "source": "VirusTotalScraper", "data": parsed}
        except Exception as e:
            logger.warning("[VT] process domain error: %s", e)
            return {"status": "error", "target": domain, "source": "VirusTotalScraper", "error": str(e),
                    "data": {"vt_malicious": None, "vt_suspicious": None}}

    # --- URL ---

    async def scrape_url(self, url: str) -> Optional[Dict]:
        if not self.api_key:
            return None
        url_id = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
        cache_key = f"url:{url_id}"
        cached = _state.cache_get(cache_key)
        if cached is not None:
            logger.info("[VT] Cache HIT url:%s", url[:60])
            return cached
        logger.info("[VT] Request url:%s", url[:60])
        raw = await _vt_get(f"{_VT_BASE_URL}/urls/{url_id}", self.api_key)
        if raw is not None:
            _state.cache_set(cache_key, raw)
        return raw

    def parse_url(self, raw_data: Optional[Dict]) -> Dict:
        parsed = _parse_stats(raw_data)
        if parsed is None:
            logger.info("[VT] Unavailable -> None (url parse)")
            return {"vt_malicious": None, "vt_suspicious": None, "risk_score": None, "risk_level": None}
        return parsed

    async def process_url(self, url: str) -> Dict:
        if not self.api_key:
            return self._no_key_result(url, "VirusTotalScraper")
        try:
            raw    = await self.scrape_url(url)
            parsed = self.parse_url(raw)
            return {"status": "success", "target": url, "source": "VirusTotalScraper", "data": parsed}
        except Exception as e:
            logger.warning("[VT] process url error: %s", e)
            return {"status": "error", "target": url, "source": "VirusTotalScraper", "error": str(e),
                    "data": {"vt_malicious": None, "vt_suspicious": None}}

    # --- Hash (MD5 / SHA1 / SHA256) ---

    async def scrape_hash(self, file_hash: str) -> Optional[Dict]:
        """Interroge VT pour un hash de fichier (MD5/SHA1/SHA256)."""
        if not self.api_key:
            return None
        cache_key = f"hash:{file_hash.lower()}"
        cached = _state.cache_get(cache_key)
        if cached is not None:
            logger.info("[VT] Cache HIT hash:%s", file_hash[:16])
            return cached
        logger.info("[VT] Request hash:%s", file_hash[:16])
        raw = await _vt_get(f"{_VT_BASE_URL}/files/{file_hash}", self.api_key)
        if raw is not None:
            _state.cache_set(cache_key, raw)
        return raw

    def parse_hash(self, raw_data: Optional[Dict]) -> Dict:
        """
        Parse la réponse VT pour un hash.
        VT 404 (hash inconnu) → raw contient stats à 0 depuis _vt_get.
        raw None (API indisponible) → toutes les valeurs à None.
        On distingue les deux cas : inconnu ≠ bénin, indisponible ≠ bénin.
        """
        if raw_data is None:
            # API indisponible — données inconnues, pas bénin
            return {
                "vt_malicious": None, "vt_suspicious": None,
                "total_engines": None, "risk_score": None, "risk_level": None,
                "hash_found": False, "hash_status": "unavailable",
            }

        try:
            attrs = raw_data["data"]["attributes"]
            stats = attrs.get("last_analysis_stats", {})
        except (KeyError, TypeError):
            return {
                "vt_malicious": None, "vt_suspicious": None,
                "total_engines": None, "risk_score": None, "risk_level": None,
                "hash_found": False, "hash_status": "unavailable",
            }

        malicious  = stats.get("malicious", 0)
        suspicious = stats.get("suspicious", 0)
        harmless   = stats.get("harmless", 0)
        undetected = stats.get("undetected", 0)
        total      = malicious + suspicious + harmless + undetected

        # Hash connu de VT mais 0 détections ≠ bénin certifié — simplement non détecté
        hash_found = total > 0
        score  = min(malicious * 20 + suspicious * 10, 100) if hash_found else None
        status = "known" if hash_found else "unknown"

        # Pour un hash unknown (total=0, VT 404) :
        # les compteurs 0 sont un artefact du défaut .get("malicious", 0).
        # On les met explicitement à None pour éviter d'afficher "0 détections"
        # là où la vraie réponse est "non référencé".
        # Règle : known → les zéros sont de vraies valeurs
        #         unknown / unavailable → les compteurs sont None (pas mesurés)
        if not hash_found:
            vt_malicious_out  = None
            vt_suspicious_out = None
            total_engines_out = None
        else:
            vt_malicious_out  = malicious
            vt_suspicious_out = suspicious
            total_engines_out = total if total > 0 else None

        return {
            "vt_malicious":  vt_malicious_out,
            "vt_suspicious": vt_suspicious_out,
            "harmless":      harmless   if hash_found else None,
            "undetected":    undetected if hash_found else None,
            "total_engines": total_engines_out,
            "risk_score":    score,
            "risk_level": (
                "critical" if score is not None and score >= 75 else
                "high"     if score is not None and score >= 50 else
                "medium"   if score is not None and score >= 25 else
                "low"      if score is not None else None
            ),
            "hash_found":  hash_found,
            "hash_status": status,
            # Métadonnées fichier si disponibles
            "file_name":   attrs.get("names", [None])[0] if attrs.get("names") else None,
            "file_type":   attrs.get("type_description"),
            "file_size":   attrs.get("size"),
        }

    async def process_hash(self, file_hash: str) -> Dict:
        """Pipeline complet pour un hash — status success même si hash inconnu."""
        if not self.api_key:
            return self._no_key_result(file_hash, "VirusTotalScraper")
        try:
            raw    = await self.scrape_hash(file_hash)
            parsed = self.parse_hash(raw)
            return {
                "status": "success",
                "target": file_hash,
                "source": "VirusTotalScraper",
                "data":   parsed,
            }
        except Exception as e:
            logger.warning("[VT] process hash error: %s", e)
            return {
                "status": "error", "target": file_hash,
                "source": "VirusTotalScraper", "error": str(e),
                "data": {"vt_malicious": None, "vt_suspicious": None,
                         "hash_found": False, "hash_status": "unavailable"},
            }
