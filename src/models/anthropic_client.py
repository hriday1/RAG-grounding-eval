"""Anthropic adapter — Claude Sonnet 4.6.

Enables prompt caching on the system prompt and retrieved context (§7.1).
Uses the Message Batches API for bulk eval runs.
"""

from __future__ import annotations

from src.eval.schema import ModelResponse, RetrievedChunk
from src.models.base import CallMetrics, LLMClient


class AnthropicClient(LLMClient):
    family = "anthropic"

    def __init__(self, model_name: str = "claude-sonnet-4-6") -> None:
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
