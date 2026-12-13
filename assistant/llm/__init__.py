"""
LLM access for the app. Callers get a client with get_llm_client(provider)
and use the LLMClient interface; they never import a provider SDK.

To add a provider (e.g. OpenAI): write an adapter with a generate_json()
method like AnthropicClient, add it to _PROVIDERS, and add the name to
Provider. Then a RagConfig can use provider="openai".
"""
import functools
from typing import Literal

from assistant.llm.anthropic_client import AnthropicClient
from assistant.llm.base import (
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMUnavailableError,
)

Provider = Literal["anthropic"]

_PROVIDERS = {
    "anthropic": AnthropicClient,
}


@functools.cache
def get_llm_client(provider: Provider) -> LLMClient:
    """One shared client per provider per process, created on first use.

    Lazy, so importing this module doesn't need API keys.
    """
    try:
        return _PROVIDERS[provider]()
    except KeyError:
        raise ValueError(f"Unknown LLM provider {provider!r}; use one of {list(_PROVIDERS)}") from None


__all__ = [
    "LLMClient", "LLMError", "LLMRateLimitError", "LLMResponse",
    "LLMUnavailableError", "Provider", "get_llm_client",
]
