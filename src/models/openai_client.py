"""OpenAI adapter — GPT-5.4. Uses the Batch API where available."""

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
    "gpt-5.4": (5.00, 15.00),
    "gpt-5.4-mini": (1.00, 4.00),
}


class OpenAIClient(LLMClient):
    family = "openai"

    def __init__(self, model_name: str = "gpt-5.4") -> None:
        self.model_name = model_name
        self.api_key = os.getenv("OPENAI_API_KEY")
        self._client = None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        retrieved_chunks: list[RetrievedChunk],
        temperature: float = 0.0,
    ) -> tuple[ModelResponse, CallMetrics]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai SDK is not installed") from exc

        if self._client is None:
            self._client = OpenAI(api_key=self.api_key)

        context = render_chunks(retrieved_chunks)
        input_text = f"{user_prompt}\n\nRetrieved context:\n{context}"
        started = time.perf_counter()
        response = self._client.responses.create(
            model=self.model_name,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": input_text},
            ],
            temperature=temperature,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        raw_text = getattr(response, "output_text", None) or str(response)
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
            (5.00, 15.00),
        )
        return (input_tokens / 1_000_000 * input_price) + (
            output_tokens / 1_000_000 * output_price
        )
