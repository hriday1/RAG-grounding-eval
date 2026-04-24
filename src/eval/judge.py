"""LLM-as-judge with the evidence-before-score rubric and cross-family enforcement.

See METHODOLOGY.md §5 and §6.

`JUDGE_PROMPT_TEMPLATE_V1` is the pinned prompt for the published run. Any
change to the prompt bumps the version and invalidates cached judge outputs.
"""

from __future__ import annotations

from src.eval.schema import JudgeScore, ModelResponse, RetrievedChunk
from src.models.base import LLMClient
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
) -> JudgeScore:
    raise NotImplementedError("Milestone 5")
