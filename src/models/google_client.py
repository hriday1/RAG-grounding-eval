"""Google adapter — Gemini 3.1 Pro via the google-genai SDK."""

from __future__ import annotations

from src.eval.schema import ModelResponse, RetrievedChunk
from src.models.base import CallMetrics, LLMClient


class GoogleClient(LLMClient):
    family = "google"

    def __init__(self, model_name: str = "gemini-3.1-pro") -> None:
        raise NotImplementedError("Milestone 4")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        retrieved_chunks: list[RetrievedChunk],
        temperature: float = 0.0,
    ) -> tuple[ModelResponse, CallMetrics]:
        raise NotImplementedError("Milestone 4")

    def estimate_cost(
        self,
        system_prompt: str,
        user_prompt: str,
        retrieved_chunks: list[RetrievedChunk],
        expected_output_tokens: int = 400,
    ) -> float:
        raise NotImplementedError("Milestone 4")
