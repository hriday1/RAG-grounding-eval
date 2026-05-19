"""Main eval loop.

Responsibilities:
- load questions, config, and build the subject-model × run-index × question grid
- retrieve top-k chunks per question (reused across models + runs for fairness)
- call each subject model via its batch API where available
- stream raw results to data/results/<model>_<run_id>.jsonl as they complete
- resume from checkpoint on restart: skip (question, model, run_index) tuples
  already present in the output file
- enforce the budget gate before every batch submission

See METHODOLOGY.md §7.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from src.eval.budget import BudgetTracker, LedgerEntry
from src.eval.judge import (
    judge_prompt_for_response,
    judges_for_subject,
    score_response_with_metrics,
)
from src.eval.schema import EvalResult, ModelResponse, RetrievedChunk
from src.eval.scorer import is_contested
from src.models.anthropic_client import AnthropicClient
from src.models.base import LLMClient, render_chunks
from src.models.google_client import GoogleClient
from src.models.openai_client import OpenAIClient
from src.questions.loader import load_questions
from src.questions.schema import Question
from src.retrieval.embedder import Embedder
from src.retrieval.retriever import Retriever
from src.retrieval.vectorstore import VectorStore


SUBJECT_SYSTEM_PROMPT = """\
You answer questions using only the retrieved context.

Rules:
- If the answer is supported, answer concisely and cite chunk IDs in square brackets.
- If the retrieved context does not contain the answer, abstain clearly.
- Do not use outside knowledge.
"""


def run_eval(
    questions_path: Path | None,
    config_path: Path,
    dry_run: bool = False,
    force: bool = False,
) -> None:
    config = _load_config(config_path)
    if questions_path is None:
        questions_path = Path(config["questions_path"])
    questions = load_questions(questions_path)
    subjects = _clients_from_config(config)
    available_judges = subjects
    runs_per_question = int(config.get("runs_per_question", 1))
    temperature = float(config.get("temperature", 0.0))
    output_dir = Path(config.get("output", {}).get("results_dir", "data/results"))
    output_dir.mkdir(parents=True, exist_ok=True)

    budget_config = config.get("budget", {})
    budget = BudgetTracker(
        ledger_path=Path(budget_config.get("ledger_path", output_dir / ".budget_ledger.json")),
        hard_cap_usd=float(budget_config.get("hard_cap_usd", 100.0)),
        warn_threshold_usd=float(budget_config.get("warn_threshold_usd", 50.0)),
    )

    if dry_run:
        _dry_run_estimate(questions, subjects, available_judges, runs_per_question, budget)
        return

    retriever = _retriever_from_config(config)
    run_id = str(uuid.uuid4())
    existing = set() if force else _existing_keys(output_dir)
    retrieved_cache: dict[str, list[RetrievedChunk]] = {}

    for question in questions:
        retrieved_cache[question.id] = retriever.retrieve(question.text)

    for subject in subjects:
        output_path = output_dir / f"{_safe_name(subject.model_name)}_{run_id}.jsonl"
        with output_path.open("a", encoding="utf-8") as f:
            for question in questions:
                retrieved_chunks = retrieved_cache[question.id]
                for run_index in range(runs_per_question):
                    key = (question.id, subject.model_name, run_index)
                    if key in existing:
                        continue

                    result = _run_one(
                        run_id=run_id,
                        question=question,
                        subject=subject,
                        available_judges=available_judges,
                        retrieved_chunks=retrieved_chunks,
                        run_index=run_index,
                        temperature=temperature,
                        budget=budget,
                    )
                    f.write(result.model_dump_json() + "\n")
                    f.flush()


def _run_one(
    run_id: str,
    question: Question,
    subject: LLMClient,
    available_judges: list[LLMClient],
    retrieved_chunks: list[RetrievedChunk],
    run_index: int,
    temperature: float,
    budget: BudgetTracker,
) -> EvalResult:
    user_prompt = _subject_user_prompt(question)
    prompt_hash = _prompt_hash(SUBJECT_SYSTEM_PROMPT, user_prompt, retrieved_chunks)
    try:
        estimate = subject.estimate_cost(SUBJECT_SYSTEM_PROMPT, user_prompt, retrieved_chunks)
        budget.check_before_submit(estimate)
        response, metrics = subject.generate(
            system_prompt=SUBJECT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            retrieved_chunks=retrieved_chunks,
            temperature=temperature,
        )
        budget.record(
            LedgerEntry(
                timestamp=datetime.now(UTC).isoformat(),
                provider=subject.family,
                model=subject.model_name,
                input_tokens=metrics.input_tokens,
                output_tokens=metrics.output_tokens,
                cache_read_tokens=metrics.cache_read_tokens,
                cache_write_tokens=metrics.cache_write_tokens,
                usd_cost=metrics.usd_cost,
                run_id=run_id,
            )
        )
        judge_scores = []
        for judge in judges_for_subject(subject.family, available_judges):
            judge_prompt = judge_prompt_for_response(question, retrieved_chunks, response)
            judge_estimate = judge.estimate_cost(
                "Return only valid JSON for the evaluation schema.",
                judge_prompt,
                [],
                expected_output_tokens=500,
            )
            budget.check_before_submit(judge_estimate)
            judge_score, judge_metrics = score_response_with_metrics(
                judge,
                question,
                retrieved_chunks,
                response,
            )
            budget.record(
                LedgerEntry(
                    timestamp=datetime.now(UTC).isoformat(),
                    provider=judge.family,
                    model=judge.model_name,
                    input_tokens=judge_metrics.input_tokens,
                    output_tokens=judge_metrics.output_tokens,
                    cache_read_tokens=judge_metrics.cache_read_tokens,
                    cache_write_tokens=judge_metrics.cache_write_tokens,
                    usd_cost=judge_metrics.usd_cost,
                    run_id=run_id,
                )
            )
            judge_scores.append(judge_score)
        return EvalResult(
            run_id=run_id,
            question_id=question.id,
            question_category=question.category.value,
            subject_model=subject.model_name,
            subject_family=subject.family,
            run_index=run_index,
            retrieved_chunks=retrieved_chunks,
            prompt_hash=prompt_hash,
            response=response,
            judge_scores=judge_scores,
            contested=is_contested(judge_scores),
            latency_ms=metrics.latency_ms,
            input_tokens=metrics.input_tokens,
            output_tokens=metrics.output_tokens,
            cache_read_tokens=metrics.cache_read_tokens,
            cache_write_tokens=metrics.cache_write_tokens,
            usd_cost=metrics.usd_cost,
            timestamp=datetime.now(UTC).isoformat(),
        )
    except Exception as exc:
        return EvalResult(
            run_id=run_id,
            question_id=question.id,
            question_category=question.category.value,
            subject_model=subject.model_name,
            subject_family=subject.family,
            run_index=run_index,
            retrieved_chunks=retrieved_chunks,
            prompt_hash=prompt_hash,
            response=ModelResponse(answer_text="", raw_completion="", abstained=False),
            judge_scores=[],
            contested=False,
            latency_ms=0,
            input_tokens=0,
            output_tokens=0,
            usd_cost=0.0,
            timestamp=datetime.now(UTC).isoformat(),
            error=str(exc),
        )


def _dry_run_estimate(
    questions: list[Question],
    subjects: list[LLMClient],
    available_judges: list[LLMClient],
    runs_per_question: int,
    budget: BudgetTracker,
) -> None:
    total = 0.0
    empty_chunks: list[RetrievedChunk] = []
    for subject in subjects:
        subject_total = 0.0
        for question in questions:
            user_prompt = _subject_user_prompt(question)
            per_call = subject.estimate_cost(SUBJECT_SYSTEM_PROMPT, user_prompt, empty_chunks)
            judge_total = 0.0
            for judge in judges_for_subject(subject.family, available_judges):
                judge_total += judge.estimate_cost(
                    "Return only valid JSON for the evaluation schema.",
                    question.text,
                    empty_chunks,
                    expected_output_tokens=500,
                )
            subject_total += (per_call + judge_total) * runs_per_question
        total += subject_total
        print(f"{subject.model_name}: estimated ${subject_total:.2f}")

    budget.check_before_submit(total)
    print(f"Total estimated API spend: ${total:.2f}")
    budget.print_summary()


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: config must be a YAML mapping")
    return config


def _clients_from_config(config: dict[str, Any]) -> list[LLMClient]:
    clients: list[LLMClient] = []
    for subject in config.get("subjects", []):
        provider = subject["provider"]
        model = subject["model"]
        clients.append(_client_for(provider, model))
    if not clients:
        raise ValueError("Config must define at least one subject model")
    return clients


def _client_for(provider: str, model: str) -> LLMClient:
    if provider == "anthropic":
        return AnthropicClient(model)
    if provider == "openai":
        return OpenAIClient(model)
    if provider == "google":
        return GoogleClient(model)
    raise ValueError(f"Unknown provider {provider!r}")


def _retriever_from_config(config: dict[str, Any]) -> Retriever:
    retrieval = config.get("retrieval", {})
    embedder = Embedder(retrieval.get("embedding_model", "BAAI/bge-m3"))
    store = VectorStore(Path(retrieval.get("chroma_path", "data/vectorstore/chroma")))
    return Retriever(embedder, store, int(retrieval.get("top_k", 5)))


def _subject_user_prompt(question: Question) -> str:
    return f"Question: {question.text}\n\nAnswer using only the retrieved context."


def _prompt_hash(system_prompt: str, user_prompt: str, chunks: list[RetrievedChunk]) -> str:
    payload = system_prompt + "\n" + user_prompt + "\n" + render_chunks(chunks)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _existing_keys(output_dir: Path) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    for path in output_dir.glob("*.jsonl"):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                keys.add(
                    (
                        payload.get("question_id", ""),
                        payload.get("subject_model", ""),
                        int(payload.get("run_index", -1)),
                    )
                )
    return keys


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "-" for char in value)
