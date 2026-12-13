"""
Anthropic adapter for the LLMClient interface. The only module that imports
the anthropic SDK: it translates requests, responses and errors to and from
the provider-neutral types in base.py.
"""
import json

import anthropic

from assistant.llm.base import (
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMUnavailableError,
    StopReason,
)

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "complete",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
}


class AnthropicClient:
    def __init__(self) -> None:
        # One SDK client per AnthropicClient: it holds a connection pool and is
        # thread-safe. Reads ANTHROPIC_API_KEY from the environment.
        self._client = anthropic.Anthropic()

    def generate_json(
            self,
            *,
            model: str,
            system: str,
            prompt: str,
            schema: dict,
            max_tokens: int,
    ) -> LLMResponse:
        try:
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
        except anthropic.RateLimitError as error:
            raise LLMRateLimitError(str(error)) from error
        except (anthropic.APIConnectionError, anthropic.InternalServerError) as error:
            # APIConnectionError includes timeouts; InternalServerError covers 5xx/overloaded.
            raise LLMUnavailableError(str(error)) from error
        except anthropic.APIError as error:
            raise LLMError(str(error)) from error

        stop_reason = _STOP_REASONS.get(response.stop_reason, "other")
        data = None
        if stop_reason == "complete":
            # The first block can be a thinking block, so find the text block.
            text = next((b.text for b in response.content if b.type == "text"), None)
            if text is not None:
                data = json.loads(text)

        return LLMResponse(
            data=data,
            stop_reason=stop_reason,
            provider_stop_reason=response.stop_reason,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
        )
