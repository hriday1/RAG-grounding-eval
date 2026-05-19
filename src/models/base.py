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
import re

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


def estimate_tokens(text: str) -> int:
    """Approximate token count, using tiktoken when available."""
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, len(text) // 4)


def render_chunks(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(no retrieved context)"
    parts = []
    for chunk in chunks:
        page = f", page={chunk.page}" if chunk.page is not None else ""
        parts.append(
            f"[{chunk.chunk_id}] score={chunk.score:.4f}, source={chunk.source_doc}{page}\n"
            f"{chunk.text}"
        )
    return "\n\n".join(parts)


def parse_response_text(raw_text: str) -> ModelResponse:
    cited_chunk_ids = sorted(set(re.findall(r"\[([A-Za-z0-9_.:-]+)\]", raw_text)))
    abstained = bool(
        re.search(
            r"\b(cannot answer|can't answer|not in the context|not provided|"
            r"insufficient context)\b",
            raw_text,
            re.IGNORECASE,
        )
    )
    return ModelResponse(
        answer_text=raw_text.strip(),
        cited_chunk_ids=cited_chunk_ids,
        abstained=abstained,
        raw_completion=raw_text,
    )
