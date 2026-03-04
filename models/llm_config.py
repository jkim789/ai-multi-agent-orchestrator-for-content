"""LLM configuration helpers for agent runtimes.

Primary provider preference:
- If OPENROUTER_API_KEY is set, use OpenRouter (auto-selected model by default).
- Otherwise, fall back to Groq's OpenAI-compatible API.
"""

import os

from crewai import LLM


def _build_openrouter_llm() -> LLM:
    """Create a CrewAI LLM client configured for OpenRouter."""
    return LLM(
        model=os.getenv("OPENROUTER_MODEL", "openrouter/auto"),
        provider="openai",
        api_key=os.getenv("OPENROUTER_API_KEY", ""),
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        max_tokens=int(os.getenv("CREW_MAX_TOKENS", "700")),
        temperature=float(os.getenv("CREW_TEMPERATURE", "0.2")),
    )


def _build_groq_llm() -> LLM:
    """Create a CrewAI LLM client configured for Groq's OpenAI-compatible API."""
    return LLM(
        model=os.getenv("CREW_LLM_MODEL", "openai/gpt-oss-120b"),
        provider="openai",
        api_key=os.getenv("GROQ_API_KEY", ""),
        base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        max_tokens=int(os.getenv("CREW_MAX_TOKENS", "700")),
        temperature=float(os.getenv("CREW_TEMPERATURE", "0.2")),
    )


def build_primary_llm() -> LLM:
    """Create a CrewAI LLM client with OpenRouter-first, Groq-fallback behavior.

    For local/demo usage where Groq quotas are tight, setting OPENROUTER_API_KEY
    lets agents use OpenRouter as the primary provider. When that is not set,
    the configuration defaults to the Groq-based setup using Groq's OpenAI-compatible API.
    """
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        return _build_openrouter_llm()
    return _build_groq_llm()
