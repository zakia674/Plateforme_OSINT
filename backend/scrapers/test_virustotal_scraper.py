"""
Tests VirusTotal scraper — backend/scrapers/test_virustotal_scraper.py

Simule sans clé API réelle :
  - Réponse 200 normale
  - Réponse 200 avec 0 détection
  - 429 simple
  - Plusieurs 429 consécutifs (circuit breaker)
  - Timeout
  - Cache hit

Vérifie que le pipeline ne reste jamais bloqué.
"""

import asyncio
import json
import os
import time
from unittest.mock import AsyncMock, MagicMock, patch

# Forcer une fausse clé API pour les tests
os.environ.setdefault("VIRUSTOTAL_API_KEY", "test_fake_key")

from backend.scrapers.virustotal_scraper import (
    VirusTotalScraper,
    _VTState,
    _parse_stats,
    _parse_domain_stats,
    _VT_CB_THRESHOLD,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reset_state():
    """Réinitialise le singleton d'état entre chaque test."""
    state = _VTState.get()
    state.lock = None
    state.last_call = 0.0
    state.consecutive_429 = 0
    state.circuit_open_until = 0.0
    state._cache = {}
    state._cache_loaded = True  # éviter les I/O fichier


def _mock_response(status_code: int, body: dict = None, headers: dict = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json = MagicMock(return_value=body or {})
    return resp


VT_200_BODY = {
    "data": {
        "id": "8.8.8.8",
        "attributes": {
            "last_analysis_stats": {
                "malicious": 3,
                "suspicious": 1,
                "harmless": 70,
                "undetected": 10
            }
        }
    }
}

VT_200_ZERO_BODY = {
    "data": {
        "id": "1.1.1.1",
        "attributes": {
            "last_analysis_stats": {
                "malicious": 0,
                "suspicious": 0,
                "harmless": 80,
                "undetected": 5
            }
        }
    }
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestParseStats:
    """Tests unitaires du parser — sans I/O."""

    def test_normal_response(self):
        result = _parse_stats(VT_200_BODY)
        assert result is not None
        assert result["malicious"] == 3
        assert result["suspicious"] == 1
        assert result["risk_score"] == min(3 * 20 + 1 * 10, 100)

    def test_zero_detection(self):
        """0 détection VT = score 0, PAS None."""
        result = _parse_stats(VT_200_ZERO_BODY)
        assert result is not None
        assert result["malicious"] == 0
        assert result["suspicious"] == 0
        assert result["risk_score"] == 0

    def test_none_input_returns_none(self):
        """Si VT est indisponible, on retourne None — pas 0."""
        result = _parse_stats(None)
        assert result is None

    def test_malformed_body_returns_none(self):
        result = _parse_stats({"unexpected": "structure"})
        assert result is None


class TestCircuitBreaker:
    """Tests du circuit breaker."""

    def test_circuit_opens_after_threshold(self):
        _reset_state()
        state = _VTState.get()
        for _ in range(_VT_CB_THRESHOLD):
            state.record_429()
        assert state.is_circuit_open() is True

    def test_circuit_closes_after_cooldown(self):
        _reset_state()
        state = _VTState.get()
        # Forcer le circuit ouvert avec un cooldown très court
        state.circuit_open_until = time.monotonic() - 1.0
        assert state.is_circuit_open() is False
        assert state.consecutive_429 == 0

    def test_record_success_resets_counter(self):
        _reset_state()
        state = _VTState.get()
        state.consecutive_429 = 2
        state.record_success()
        assert state.consecutive_429 == 0


class TestCache:
    """Tests du cache."""

    def test_cache_hit_avoids_request(self):
        _reset_state()
        state = _VTState.get()
        state._cache["ip:8.8.8.8"] = VT_200_BODY

        scraper = VirusTotalScraper()
        result = asyncio.run(scraper.scrape("8.8.8.8"))
        # Doit retourner la valeur cachée sans requête réseau
        assert result == VT_200_BODY

    def test_cache_stores_after_200(self):
        _reset_state()

        mock_resp = _mock_response(200, VT_200_BODY)

        async def run():
            with patch("httpx.AsyncClient") as mock_client_cls:
                mock_client = AsyncMock()
                mock_client.get = AsyncMock(return_value=mock_resp)
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=False)
                mock_client_cls.return_value = mock_client

                scraper = VirusTotalScraper()
                await scraper.scrape("8.8.8.8")

            state = _VTState.get()
            assert "ip:8.8.8.8" in state._cache

        asyncio.run(run())


class TestHTTP429:
    """Tests de la gestion des 429."""

    def test_single_429_returns_none_after_retries(self):
        """Un 429 persistant doit retourner None après épuisement des retries."""
        _reset_state()

        mock_429 = _mock_response(429, headers={"Retry-After": "0"})

        async def instant_rate_limit():
            pass

        async def run():
            with patch("backend.scrapers.virustotal_scraper._vt_rate_limit", instant_rate_limit):
                with patch("httpx.AsyncClient") as mock_client_cls:
                    mock_client = AsyncMock()
                    mock_client.get = AsyncMock(return_value=mock_429)
                    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                    mock_client.__aexit__ = AsyncMock(return_value=False)
                    mock_client_cls.return_value = mock_client

                    scraper = VirusTotalScraper()
                    result = await scraper.process("1.2.3.4")
                    assert result["data"]["vt_malicious"] is None
                    assert result["data"]["vt_suspicious"] is None

        asyncio.run(run())

    def test_consecutive_429_opens_circuit(self):
        """N 429 consécutifs doivent ouvrir le circuit."""
        _reset_state()
        state = _VTState.get()

        mock_429 = _mock_response(429, headers={"Retry-After": "0"})

        async def instant_rate_limit():
            pass

        async def run():
            with patch("backend.scrapers.virustotal_scraper._vt_rate_limit", instant_rate_limit):
                with patch("httpx.AsyncClient") as mock_client_cls:
                    mock_client = AsyncMock()
                    mock_client.get = AsyncMock(return_value=mock_429)
                    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                    mock_client.__aexit__ = AsyncMock(return_value=False)
                    mock_client_cls.return_value = mock_client

                    scraper = VirusTotalScraper()
                    for _ in range(_VT_CB_THRESHOLD):
                        state.record_429()

                    assert state.is_circuit_open() is True

                    result = await scraper.process("5.6.7.8")
                    assert result["data"]["vt_malicious"] is None

        asyncio.run(run())


class TestTimeout:
    """Tests du timeout."""

    def test_timeout_returns_none_not_exception(self):
        """Un timeout VT ne doit jamais propager d'exception."""
        _reset_state()
        import httpx as _httpx

        async def instant_rate_limit():
            pass

        async def run():
            with patch("backend.scrapers.virustotal_scraper._vt_rate_limit", instant_rate_limit):
                with patch("httpx.AsyncClient") as mock_client_cls:
                    mock_client = AsyncMock()
                    mock_client.get = AsyncMock(side_effect=_httpx.TimeoutException("timeout"))
                    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                    mock_client.__aexit__ = AsyncMock(return_value=False)
                    mock_client_cls.return_value = mock_client

                    scraper = VirusTotalScraper()
                    result = await scraper.process("9.9.9.9")
                    assert result["data"]["vt_malicious"] is None
                    assert result["data"]["vt_suspicious"] is None

        asyncio.run(run())


class TestPipelineNeverBlocks:
    """Vérifie que le pipeline global ne se bloque jamais."""

    def test_pipeline_completes_with_mixed_responses(self):
        """Même avec des 429 et timeouts, le pipeline termine dans un délai raisonnable."""
        _reset_state()

        responses = [
            _mock_response(200, VT_200_BODY),
            _mock_response(200, VT_200_ZERO_BODY),
            _mock_response(429, headers={"Retry-After": "0"}),
        ]
        call_count = 0

        async def fake_get(*args, **kwargs):
            nonlocal call_count
            r = responses[call_count % len(responses)]
            call_count += 1
            return r

        async def run():
            # Bypasser le rate limiter pour ce test de pipeline
            async def instant_rate_limit():
                pass

            with patch("backend.scrapers.virustotal_scraper._vt_rate_limit", instant_rate_limit):
                with patch("httpx.AsyncClient") as mock_client_cls:
                    mock_client = AsyncMock()
                    mock_client.get = fake_get
                    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                    mock_client.__aexit__ = AsyncMock(return_value=False)
                    mock_client_cls.return_value = mock_client

                    scraper = VirusTotalScraper()
                    targets = ["8.8.8.8", "1.1.1.1", "1.2.3.4"]
                    start = time.monotonic()
                    results = await asyncio.gather(*[scraper.process(t) for t in targets])
                    elapsed = time.monotonic() - start

                    assert len(results) == 3
                    for r in results:
                        assert "data" in r
                    print(f"\nPipeline terminé en {elapsed:.2f}s pour {len(targets)} cibles")

        asyncio.run(run())


# ---------------------------------------------------------------------------
# Point d'entrée direct (sans pytest)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Tests VirusTotal Scraper ===\n")

    suites = [
        TestParseStats,
        TestCircuitBreaker,
        TestCache,
        TestHTTP429,
        TestTimeout,
        TestPipelineNeverBlocks,
    ]

    passed = 0
    failed = 0

    for suite_cls in suites:
        suite = suite_cls()
        methods = [m for m in dir(suite) if m.startswith("test_")]
        for method in methods:
            try:
                getattr(suite, method)()
                print(f"  PASS  {suite_cls.__name__}.{method}")
                passed += 1
            except Exception as e:
                print(f"  FAIL  {suite_cls.__name__}.{method} — {e}")
                failed += 1

    print(f"\n{passed} passed, {failed} failed")
