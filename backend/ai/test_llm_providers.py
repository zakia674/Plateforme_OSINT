"""
Tests pour la factory create_llm_provider() et OllamaLLMProvider.

Couvre :
  - LLM_PROVIDER=mock  → MockLLMProvider
  - LLM_PROVIDER absent → MockLLMProvider (défaut)
  - LLM_PROVIDER=ollama → OllamaLLMProvider créé avec le bon modèle/base_url
  - LLM_PROVIDER=openai sans clé → ValueError explicite
  - LLM_PROVIDER=inconnu → ValueError explicite
  - OllamaLLMProvider.generate() fonctionne (HTTP mocké)
  - Le pipeline run_ml_llm_pipeline fonctionne toujours avec MockLLMProvider
"""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _env(**kwargs):
    """Contexte qui surcharge os.environ uniquement pour la durée du test."""
    return patch.dict(os.environ, kwargs, clear=False)


def _env_without(*keys):
    """Contexte qui supprime des clés de os.environ."""
    overrides = {k: "" for k in keys}
    # On retire la clé plutôt que de mettre ""
    env_copy = {k: v for k, v in os.environ.items() if k not in keys}
    return patch.dict(os.environ, env_copy, clear=True)


# ---------------------------------------------------------------------------
# Tests create_llm_provider()
# ---------------------------------------------------------------------------

class TestCreateLLMProviderFactory:

    def test_mock_explicit(self):
        """LLM_PROVIDER=mock → MockLLMProvider."""
        from backend.ai.llm_recommender import MockLLMProvider, create_llm_provider
        with _env(LLM_PROVIDER="mock"):
            provider = create_llm_provider()
        assert isinstance(provider, MockLLMProvider)

    def test_mock_default_when_absent(self):
        """LLM_PROVIDER absent → MockLLMProvider par défaut."""
        from backend.ai.llm_recommender import MockLLMProvider, create_llm_provider
        env_without_provider = {k: v for k, v in os.environ.items() if k != "LLM_PROVIDER"}
        with patch.dict(os.environ, env_without_provider, clear=True):
            provider = create_llm_provider()
        assert isinstance(provider, MockLLMProvider)

    def test_ollama_creates_correct_provider(self):
        """LLM_PROVIDER=ollama → OllamaLLMProvider avec le bon modèle et base_url."""
        from backend.ai.llm_recommender import OllamaLLMProvider, create_llm_provider

        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value = MagicMock()
            with _env(
                LLM_PROVIDER="ollama",
                OLLAMA_MODEL="mistral",
                OLLAMA_BASE_URL="http://localhost:11434/v1",
            ):
                provider = create_llm_provider()

        assert isinstance(provider, OllamaLLMProvider)
        assert provider._model == "mistral"
        assert "11434" in provider._base_url

    def test_ollama_default_model_and_url(self):
        """OllamaLLMProvider utilise llama3.2 et localhost:11434 par défaut."""
        from backend.ai.llm_recommender import OllamaLLMProvider, create_llm_provider

        env = {k: v for k, v in os.environ.items() if k not in ("OLLAMA_MODEL", "OLLAMA_BASE_URL")}
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value = MagicMock()
            with patch.dict(os.environ, {**env, "LLM_PROVIDER": "ollama"}, clear=True):
                provider = create_llm_provider()

        assert isinstance(provider, OllamaLLMProvider)
        assert provider._model == "llama3.2"
        assert "11434" in provider._base_url

    def test_openai_without_key_raises_error(self):
        """LLM_PROVIDER=openai sans OPENAI_API_KEY → ValueError explicite."""
        from backend.ai.llm_recommender import create_llm_provider

        # Mocker le package openai pour éviter ImportError (openai non installé)
        mock_openai_module = MagicMock()
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        with patch.dict(os.environ, {**env, "LLM_PROVIDER": "openai"}, clear=True):
            with patch.dict(__import__("sys").modules, {"openai": mock_openai_module}):
                with pytest.raises(ValueError, match="OPENAI_API_KEY"):
                    create_llm_provider()

    def test_unknown_provider_raises_error(self):
        """LLM_PROVIDER=inconnu → ValueError explicite."""
        from backend.ai.llm_recommender import create_llm_provider
        with _env(LLM_PROVIDER="gemini"):
            with pytest.raises(ValueError, match="gemini"):
                create_llm_provider()

    def test_unknown_provider_message_contains_accepted_values(self):
        """Le message d'erreur liste les valeurs acceptées."""
        from backend.ai.llm_recommender import create_llm_provider
        with _env(LLM_PROVIDER="foobar"):
            with pytest.raises(ValueError) as exc_info:
                create_llm_provider()
        assert "mock" in str(exc_info.value)
        assert "ollama" in str(exc_info.value)
        assert "openai" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Tests OllamaLLMProvider
# ---------------------------------------------------------------------------

class TestOllamaLLMProvider:

    def _make_provider(self, model="llama3.2", base_url="http://localhost:11434/v1"):
        """Crée un OllamaLLMProvider sans dépendance réseau réelle."""
        from backend.ai.llm_recommender import OllamaLLMProvider
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value = MagicMock()
            provider = OllamaLLMProvider(model=model, base_url=base_url)
        return provider

    def test_provider_attributes(self):
        """Le provider mémorise correctement modèle et base_url (sans /v1)."""
        provider = self._make_provider(model="phi3", base_url="http://localhost:11434/v1")
        assert provider._model == "phi3"
        assert "11434" in provider._base_url
        # /v1 est retiré de la base_url interne
        assert provider._base_url == "http://localhost:11434"

    def test_generate_returns_string(self):
        """generate() retourne bien la réponse textuelle du LLM."""
        fake_response_content = json.dumps({
            "summary": "Test OK",
            "risk_level": "LOW",
            "risk_score": 0.1,
            "key_findings": ["Aucun indicateur malveillant détecté."],
            "recommendations": [],
            "limitations": [],
        })

        provider = self._make_provider()

        # Simuler la réponse HTTP de l'API Ollama /api/chat
        fake_body = json.dumps({
            "message": {"role": "assistant", "content": fake_response_content}
        }).encode("utf-8")
        mock_response = MagicMock()
        mock_response.read.return_value = fake_body
        mock_response.__enter__ = lambda s: s
        mock_response.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=mock_response):
            result = provider.generate("sys prompt", "user prompt")

        assert result == fake_response_content

    def test_server_unavailable_raises_connection_error(self):
        """Si Ollama n'est pas démarré, une ConnectionError explicite est levée."""
        import urllib.error
        from backend.ai.llm_recommender import OllamaLLMProvider

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            with pytest.raises(ConnectionError, match="Ollama"):
                OllamaLLMProvider(model="llama3.2", base_url="http://localhost:11434/v1")

    def test_openai_import_missing_raises_import_error(self):
        """Si le package openai n'est pas installé, ImportError explicite."""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "openai":
                raise ImportError("No module named 'openai'")
            return real_import(name, *args, **kwargs)

        from backend.ai.llm_recommender import OpenAILLMProvider
        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(ImportError, match="openai"):
                OpenAILLMProvider.__new__(OpenAILLMProvider).__init__()


# ---------------------------------------------------------------------------
# Tests interface LLMProvider (MockLLMProvider)
# ---------------------------------------------------------------------------

class TestMockLLMProvider:

    def _minimal_data(self, risk_level="LOW", risk_score=0.1):
        return {
            "target": "192.168.1.1",
            "target_type": "ip",
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_label": 0,
            "indicators": {},
            "ml_context": {},
        }

    def test_mock_generates_valid_json(self):
        """MockLLMProvider.generate() retourne un JSON valide."""
        from backend.ai.llm_recommender import MockLLMProvider, _build_user_prompt
        provider = MockLLMProvider()
        data = self._minimal_data()
        user_prompt = _build_user_prompt(data)
        raw = provider.generate("", user_prompt)
        parsed = json.loads(raw)
        assert "summary" in parsed
        assert "risk_level" in parsed

    def test_mock_preserves_risk_score(self):
        """MockLLMProvider ne modifie pas le risk_score."""
        from backend.ai.llm_recommender import (
            MockLLMProvider,
            LLMRecommendationEngine,
        )
        engine = LLMRecommendationEngine(provider=MockLLMProvider())
        data = self._minimal_data(risk_level="HIGH", risk_score=0.85)
        result = engine.generate_recommendation(data)
        assert abs(result["risk_score"] - 0.85) < 1e-6
        assert result["risk_level"] == "HIGH"


# ---------------------------------------------------------------------------
# Tests pipeline complet avec MockLLMProvider
# ---------------------------------------------------------------------------

class TestPipelineWithMock:

    def test_engine_with_mock_no_error(self):
        """LLMRecommendationEngine fonctionne entièrement avec MockLLMProvider."""
        from backend.ai.llm_recommender import LLMRecommendationEngine, MockLLMProvider
        engine = LLMRecommendationEngine(provider=MockLLMProvider())
        data = {
            "target": "8.8.8.8",
            "target_type": "ip",
            "risk_score": 0.3,
            "risk_level": "LOW",
            "risk_label": 0,
            "indicators": {"vt_malicious": 0, "abuse_score": None},
            "ml_context": {"model": "MockModel", "feature_names": []},
        }
        result = engine.generate_recommendation(data)
        assert result.get("error") is not True
        assert "summary" in result
        assert "key_findings" in result

    def test_engine_default_provider_is_mock(self):
        """LLMRecommendationEngine() sans provider → MockLLMProvider par défaut."""
        from backend.ai.llm_recommender import LLMRecommendationEngine, MockLLMProvider
        engine = LLMRecommendationEngine()
        assert isinstance(engine._provider, MockLLMProvider)
