"""
The provider-neutral LLM interface. Application code (rag.py, evals) depends
only on these types, never on a provider SDK, so adding a provider means
writing one new adapter class and nothing else changes.
"""
from dataclasses import dataclass
from typing import Literal, Protocol

# Normalized across providers, e.g. Anthropic "end_turn" and OpenAI "stop"
# both become "complete"; "max_tokens" vs "length" both become "max_tokens".
StopReason = Literal["complete", "max_tokens", "refusal", "other"]


@dataclass(frozen=True)
class LLMResponse:
    data: dict | None        # parsed JSON matching the schema; None if incomplete or refused
    stop_reason: StopReason
    provider_stop_reason: str | None  # the provider's own value, for debugging
    input_tokens: int
    output_tokens: int
    model: str


class LLMError(RuntimeError):
    """Any failure calling the model that isn't one of the cases below."""


class LLMRateLimitError(LLMError):
    """The provider is rate limiting us. Callers may retry later (HTTP 429)."""


class LLMUnavailableError(LLMError):
    """Network error, timeout, or provider outage. Callers may retry (HTTP 502/503)."""


class LLMClient(Protocol):
    """What the app needs from a model provider."""

    def generate_json(
            self,
            *,
            model: str,
            system: str,
            prompt: str,
            schema: dict,
            max_tokens: int,
    ) -> LLMResponse:
        """Send one prompt and get a reply constrained to the JSON schema.

        Raises LLMRateLimitError / LLMUnavailableError / LLMError on failure.
        A reply cut off by max_tokens or a refusal is not an error: it comes
        back with data=None and the matching stop_reason.
        """
        ...
