"""Abstract LLM interface shared by Anthropic, OpenAI, and Google adapters.

Every concrete adapter must:
- accept a (system_prompt, user_prompt, retrieved_chunks) tuple
- return a ModelResponse with raw completion preserved
- report input/output token counts and computed USD cost
- support both synchronous and batch modes (where the provider offers Batch APIs)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.eval.schema import ModelResponse, RetrievedChunk


@dataclass(frozen=True)
class CallMetrics:
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usd_cost: float = 0.0


class LLMClient(ABC):
    model_name: str
    family: str              # "anthropic" | "openai" | "google"; used by judge cross-family check

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        retrieved_chunks: list[RetrievedChunk],
        temperature: float = 0.0,
    ) -> tuple[ModelResponse, CallMetrics]:
        ...

    @abstractmethod
    def estimate_cost(
        self,
        system_prompt: str,
        user_prompt: str,
        retrieved_chunks: list[RetrievedChunk],
        expected_output_tokens: int = 400,
    ) -> float:
        """Pre-flight cost estimate (USD). Used by --dry-run and budget gate."""
        ...
