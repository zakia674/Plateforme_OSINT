"""
backend/ai — LLM Recommendation Engine

Expose le moteur principal et les providers disponibles.
"""

from backend.ai.llm_recommender import (
    LLMRecommendationEngine,
    LLMProvider,
    MockLLMProvider,
    OpenAILLMProvider,
    LLMResponseValidationError,
)

__all__ = [
    "LLMRecommendationEngine",
    "LLMProvider",
    "MockLLMProvider",
    "OpenAILLMProvider",
    "LLMResponseValidationError",
]
