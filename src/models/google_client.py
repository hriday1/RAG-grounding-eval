"""Google adapter — Gemini 3.1 Pro via the google-genai SDK."""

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
    "gemini-3.1-pro": (3.50, 10.50),
    "gemini-3.1-flash": (0.70, 2.10),
}


class GoogleClient(LLMClient):
    family = "google"

    def __init__(self, model_name: str = "gemini-3.1-pro") -> None:
        self.model_name = model_name
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self._client = None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        retrieved_chunks: list[RetrievedChunk],
        temperature: float = 0.0,
    ) -> tuple[ModelResponse, CallMetrics]:
        if not self.api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("google-genai SDK is not installed") from exc

        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)

        context = render_chunks(retrieved_chunks)
        input_text = f"{system_prompt}\n\n{user_prompt}\n\nRetrieved context:\n{context}"
        started = time.perf_counter()
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=input_text,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        raw_text = getattr(response, "text", None) or str(response)
        model_response = parse_response_text(raw_text)
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(
            getattr(usage, "prompt_token_count", estimate_tokens(input_text))
        )
        output_tokens = int(
            getattr(usage, "candidates_token_count", estimate_tokens(raw_text))
        )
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
            (3.50, 10.50),
        )
        return (input_tokens / 1_000_000 * input_price) + (
            output_tokens / 1_000_000 * output_price
        )
