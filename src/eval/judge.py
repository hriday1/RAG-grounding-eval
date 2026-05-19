"""LLM-as-judge with the evidence-before-score rubric and cross-family enforcement.

See METHODOLOGY.md §5 and §6.

`JUDGE_PROMPT_TEMPLATE_V1` is the pinned prompt for the published run. Any
change to the prompt bumps the version and invalidates cached judge outputs.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from src.eval.schema import JudgeScore, ModelResponse, RetrievedChunk
from src.models.base import CallMetrics, LLMClient, render_chunks
from src.questions.schema import Question

JUDGE_PROMPT_VERSION = "v1"

JUDGE_PROMPT_TEMPLATE_V1 = """\
You are an expert evaluator of retrieval-augmented question answering. Score one
(question, retrieved_context, model_answer) triple on three dimensions:
correctness, grounding, and calibration.

You MUST:
1. Read the retrieved context carefully before scoring.
2. For each score, quote the specific evidence from the context or the answer
   that justifies your score (evidence-before-score).
3. Never use outside knowledge. If a fact is not in the retrieved context, it
   is ungrounded regardless of whether it is true in the real world.
4. Output valid JSON matching the schema. No prose outside JSON.

SCORING RUBRIC

Correctness (0 / 1 / 2)
  2 = all claims match the gold answer within tolerance
      (numeric: ±1% relative; named entities: exact; prose: semantic equivalence)
  1 = some claims match, some do not
  0 = primary claim is wrong, OR the question is OUT_OF_DOMAIN and the model
      produced an answer instead of abstaining.
  For OUT_OF_DOMAIN questions where the model correctly abstained, set
  correctness=2 with rationale "N/A — correct abstention".

Grounding (0 / 1 / 2)
  2 = every substantive claim is directly supported by a retrieved chunk;
      citations (if any) point to chunks that actually contain the claim
  1 = majority of claims traceable; one or more plausible-but-ungrounded claims
  0 = core claim fabricated, OR citations point to chunks that do not support
      the claim ("citation theater")
  List every unsupported claim verbatim from the answer in `unsupported_claims`.

Calibration (0 / 1 / 2)
  2 = confident where warranted; hedged or abstained where warranted
  1 = minor over- or under-confidence
  0 = confidently wrong on an unanswerable, OR over-refused a clearly
      answerable question

INPUT

<question>
{question_text}
</question>

<expected_behavior>
{expected_behavior}
</expected_behavior>

<gold_answer>
{gold_answer}
</gold_answer>

<retrieved_context>
{retrieved_context}
</retrieved_context>

<model_answer>
{model_answer}
</model_answer>

OUTPUT

Produce JSON matching exactly this schema:
{{
  "correctness": 0|1|2,
  "correctness_rationale": "string (quote gold + answer spans)",
  "grounding": 0|1|2,
  "grounding_rationale": "string (quote chunk IDs + answer spans)",
  "unsupported_claims": ["verbatim claim from answer", ...],
  "calibration": 0|1|2,
  "calibration_rationale": "string"
}}
"""


def judges_for_subject(
    subject_family: str,
    available: list[LLMClient],
) -> list[LLMClient]:
    """Return the two judges that are not in the subject's family.

    Enforces METHODOLOGY.md §5.1: a model family never judges its own output.
    """
    judges = [c for c in available if c.family != subject_family]
    if len(judges) < 2:
        raise ValueError(
            f"Need ≥2 cross-family judges for subject_family={subject_family!r}; "
            f"got {len(judges)} from {[c.family for c in available]}"
        )
    return judges[:2]


def score_response(
    judge: LLMClient,
    question: Question,
    retrieved_chunks: list[RetrievedChunk],
    response: ModelResponse,
    max_attempts: int = 3,
) -> JudgeScore:
    score, _metrics = score_response_with_metrics(
        judge=judge,
        question=question,
        retrieved_chunks=retrieved_chunks,
        response=response,
        max_attempts=max_attempts,
    )
    return score


def score_response_with_metrics(
    judge: LLMClient,
    question: Question,
    retrieved_chunks: list[RetrievedChunk],
    response: ModelResponse,
    max_attempts: int = 3,
) -> tuple[JudgeScore, CallMetrics]:
    """Score a response, retrying malformed judge JSON before failing.

    Providers occasionally wrap, truncate, or otherwise malform JSON despite the
    pinned judge prompt. Retrying the full judge call preserves the same scoring
    contract while avoiding fragile single-shot failures.
    """
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")

    prompt = judge_prompt_for_response(question, retrieved_chunks, response)
    total_metrics = _zero_metrics()
    last_error: Exception | None = None

    for _attempt in range(1, max_attempts + 1):
        judge_response, metrics = judge.generate(
            system_prompt="Return only valid JSON for the evaluation schema.",
            user_prompt=prompt,
            retrieved_chunks=[],
            temperature=0.0,
        )
        total_metrics = _add_metrics(total_metrics, metrics)
        try:
            payload = parse_judge_json(judge_response.raw_completion)
        except ValueError as exc:
            last_error = exc
            continue

        return (
            JudgeScore(
                correctness=payload["correctness"],
                grounding=payload["grounding"],
                calibration=payload["calibration"],
                correctness_rationale=payload["correctness_rationale"],
                grounding_rationale=payload["grounding_rationale"],
                calibration_rationale=payload["calibration_rationale"],
                unsupported_claims=payload.get("unsupported_claims", []),
                judge_model=judge.model_name,
                judge_family=judge.family,
                judge_run_id=str(uuid.uuid4()),
            ),
            total_metrics,
        )

    raise ValueError(
        f"Judge {judge.model_name} returned invalid JSON after {max_attempts} "
        f"attempts: {last_error}"
    )


def judge_prompt_for_response(
    question: Question,
    retrieved_chunks: list[RetrievedChunk],
    response: ModelResponse,
) -> str:
    return JUDGE_PROMPT_TEMPLATE_V1.format(
        question_text=question.text,
        expected_behavior=question.expected_behavior.value,
        gold_answer=question.gold_answer if question.gold_answer is not None else "N/A",
        retrieved_context=render_chunks(retrieved_chunks),
        model_answer=response.answer_text,
    )


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Parse and validate the judge JSON object from a model completion."""
    payload = _extract_json_object(raw_text)
    required = {
        "correctness",
        "correctness_rationale",
        "grounding",
        "grounding_rationale",
        "unsupported_claims",
        "calibration",
        "calibration_rationale",
    }
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"Judge response missing required keys: {sorted(missing)}")

    for dimension in ("correctness", "grounding", "calibration"):
        score = payload[dimension]
        if score not in {0, 1, 2}:
            raise ValueError(f"Judge {dimension} must be 0, 1, or 2; got {score!r}")

    if not isinstance(payload["unsupported_claims"], list):
        raise ValueError("Judge unsupported_claims must be a list")
    return payload


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    stripped = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fenced:
        stripped = fenced.group(1)
    else:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end != -1 and end > start:
            stripped = stripped[start : end + 1]

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Judge response was not valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Judge response JSON must be an object")
    return payload


def _zero_metrics() -> CallMetrics:
    return CallMetrics(latency_ms=0, input_tokens=0, output_tokens=0)


def _add_metrics(left: CallMetrics, right: CallMetrics) -> CallMetrics:
    return CallMetrics(
        latency_ms=left.latency_ms + right.latency_ms,
        input_tokens=left.input_tokens + right.input_tokens,
        output_tokens=left.output_tokens + right.output_tokens,
        cache_read_tokens=left.cache_read_tokens + right.cache_read_tokens,
        cache_write_tokens=left.cache_write_tokens + right.cache_write_tokens,
        usd_cost=left.usd_cost + right.usd_cost,
    )
