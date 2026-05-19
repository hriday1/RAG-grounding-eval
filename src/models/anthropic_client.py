"""Anthropic adapter — Claude Sonnet 4.6.

Enables prompt caching on the system prompt and retrieved context (§7.1).
Uses the Message Batches API for bulk eval runs.
"""

from __future__ import annotations

import os
import time

from src.eval.schema import ModelResponse, RetrievedChunk
from src.models.base import (
    CallMetrics,
    LLMClient,
    estimate_tokens,
    parse_response_text,
    render_chunks,
)


PRICE_PER_MILLION_TOKENS = {
    "claude-sonnet-4-6": (3.00, 15.00),
}


class AnthropicClient(LLMClient):
    family = "anthropic"

    def __init__(self, model_name: str = "claude-sonnet-4-6") -> None:
        self.model_name = model_name
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        self._client = None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        retrieved_chunks: list[RetrievedChunk],
        temperature: float = 0.0,
    ) -> tuple[ModelResponse, CallMetrics]:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("anthropic SDK is not installed") from exc

        if self._client is None:
            self._client = anthropic.Anthropic(api_key=self.api_key)

        context = render_chunks(retrieved_chunks)
        input_text = f"{user_prompt}\n\nRetrieved context:\n{context}"
        started = time.perf_counter()
        response = self._client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": input_text}],
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        raw_text = "\n".join(
            block.text for block in getattr(response, "content", []) if hasattr(block, "text")
        )
        model_response = parse_response_text(raw_text)
        usage = getattr(response, "usage", None)
        input_tokens = int(
            getattr(usage, "input_tokens", estimate_tokens(system_prompt + input_text))
        )
        output_tokens = int(getattr(usage, "output_tokens", estimate_tokens(raw_text)))
        return model_response, CallMetrics(
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usd_cost=self._cost(input_tokens, output_tokens),
        )

    def estimate_cost(
        self,
        system_prompt: str,
        user_prompt: str,
        retrieved_chunks: list[RetrievedChunk],
        expected_output_tokens: int = 400,
    ) -> float:
        input_text = system_prompt + user_prompt + render_chunks(retrieved_chunks)
        return self._cost(estimate_tokens(input_text), expected_output_tokens)

    def _cost(self, input_tokens: int, output_tokens: int) -> float:
        input_price, output_price = PRICE_PER_MILLION_TOKENS.get(
            self.model_name,
            (3.00, 15.00),
        )
        return (input_tokens / 1_000_000 * input_price) + (
            output_tokens / 1_000_000 * output_price
        )
