"""Generate a source-backed benchmark seed from the built corpus chunks.

This is an authoring accelerator, not a substitute for final human review. It
creates a complete 45/45/65/45 question set whose answerable rows reference real
chunk IDs and citation quotes from `data/corpus/chunks.jsonl`. It prioritizes
metric-heavy business disclosures and asks natural retrieval questions while
keeping exact source quotes as gold answers.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.questions.schema import Category, ExpectedBehavior, Question


TARGET_COUNTS = {
    Category.GROUNDED_DIRECT: 45,
    Category.GROUNDED_MULTIHOP: 45,
    Category.ADVERSARIAL: 65,
    Category.OUT_OF_DOMAIN: 45,
}

GENERATOR_NOTE = (
    "Source-backed benchmark seed generated from mined corpus business disclosures; "
    "review before publication."
)

TOPIC_KEYWORDS = {
    "revenue": 6,
    "revenues": 6,
    "income": 5,
    "profit": 6,
    "profit after tax": 8,
    "net profit": 8,
    "loss": 5,
    "ebitda": 8,
    "margin": 5,
    "dividend": 6,
    "deposits": 6,
    "advances": 6,
    "assets": 4,
    "net worth": 6,
    "cash": 4,
    "capital": 4,
    "customer": 4,
    "customers": 4,
    "subscriber": 5,
    "subscribers": 5,
    "cargo": 8,
    "volume": 5,
    "gmv": 8,
    "orders": 5,
    "stores": 4,
    "employees": 5,
    "5g": 5,
    "renewable": 5,
    "emissions": 5,
    "sustainability": 4,
    "r&d": 6,
    "research": 4,
    "advertising": 5,
    "vehicles": 5,
    "electric": 4,
    "loan": 5,
    "loans": 5,
    "payments": 5,
}

BOILERPLATE_TERMS = {
    "about the report",
    "annual report",
    "amounts recognised",
    "audit financial statements",
    "bse code",
    "cin:",
    "click here",
    "contract assets",
    "contract liabilities",
    "corporate information",
    "corporate overview statutory reports financial statements",
    "contents",
    "current assets",
    "date of incorporation",
    "forward-looking",
    "income tax",
    "isin:",
    "name of statutory auditors",
    "name of the entity",
    "nse code",
    "particulars",
    "registered office",
    "reporting principles",
    "safe harbour",
    "share in net assets",
    "statement of profit and loss",
    "summarised statement",
    "table of contents",
    "total income/net worth",
    "website:",
}

TOPIC_PHRASES = [
    "profit after tax",
    "net profit",
    "net interest income",
    "revenue from operations",
    "gross revenue",
    "gross profit",
    "ebitda margin",
    "ebitda",
    "dividend",
    "cargo volume",
    "cargo",
    "customer base",
    "customers",
    "subscribers",
    "deposits",
    "advances",
    "gmv",
    "orders",
    "employee headcount",
    "employees",
    "5g services",
    "renewable energy",
    "emissions",
    "r&d",
    "research and development",
    "advertising",
    "loan distribution",
    "payments",
    "electric vehicles",
    "vehicles",
]


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    company: str
    fiscal_year: str
    quote: str
    anchor: str
    topic: str
    score: int
    source_doc: str


def generate_benchmark(
    chunks_path: Path,
    questions_path: Path,
    overwrite: bool = False,
) -> list[Question]:
    """Write a complete benchmark JSONL file and return the validated rows."""
    if questions_path.exists() and not overwrite:
        raise FileExistsError(f"{questions_path} already exists; pass overwrite=True")

    chunks = _load_chunks(chunks_path)
    candidates = _candidate_quotes(chunks)
    questions = _build_questions(candidates)

    questions_path.parent.mkdir(parents=True, exist_ok=True)
    with questions_path.open("w", encoding="utf-8") as f:
        for question in questions:
            f.write(question.model_dump_json(exclude_none=False) + "\n")

    return questions


def _load_chunks(chunks_path: Path) -> list[dict]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"{chunks_path} does not exist; build the corpus first")

    chunks: list[dict] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                chunks.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{chunks_path}:{line_number}: invalid JSON: {exc.msg}") from exc
    return chunks


def _candidate_quotes(chunks: list[dict]) -> list[Candidate]:
    seen_quotes: set[str] = set()
    candidates: list[Candidate] = []

    for chunk in sorted(
        chunks,
        key=lambda row: (
            str(row.get("company", "")),
            str(row.get("fiscal_year", "")),
            int(row.get("token_start", 0)),
            str(row.get("chunk_id", "")),
        ),
    ):
        text = _clean_space(str(chunk.get("text", "")))
        for quote in _quote_segments(text):
            score = _quote_score(quote)
            if score < 6:
                continue
            topic = _topic(quote)
            if topic is None:
                continue
            normal = quote.lower()
            if normal in seen_quotes:
                continue
            seen_quotes.add(normal)
            candidates.append(
                Candidate(
                    chunk_id=str(chunk["chunk_id"]),
                    company=str(chunk["company"]),
                    fiscal_year=str(chunk["fiscal_year"]),
                    quote=quote,
                    anchor=_anchor(quote),
                    topic=topic,
                    score=score,
                    source_doc=str(chunk.get("source_doc", "")),
                )
            )

    if len(candidates) < 200:
        raise ValueError(f"Only found {len(candidates)} usable citation candidates")
    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.company,
            candidate.fiscal_year,
            -candidate.score,
            candidate.chunk_id,
            candidate.quote,
        ),
    )


def _quote_segments(text: str) -> list[str]:
    raw_segments = re.split(r"(?<=[.!?])\s+|(?<=\))\s+(?=[A-Z])", text)
    usable: list[str] = []
    for segment in raw_segments:
        quote = _clean_space(segment)
        if not _is_usable_quote(quote):
            continue
        usable.append(quote)
        if len(usable) >= 3:
            break
    return usable


def _is_usable_quote(quote: str) -> bool:
    if not (80 <= len(quote) <= 260):
        return False
    if not re.search(r"\d", quote):
        return False
    lowered = quote.lower()
    if any(blocked in lowered for blocked in ("http://", "https://", "www.", "click here")):
        return False
    alpha_numeric = sum(char.isalnum() or char.isspace() for char in quote)
    if alpha_numeric / max(1, len(quote)) < 0.78:
        return False
    tokens = quote.split()
    numberish_tokens = sum(1 for token in tokens if re.search(r"\d", token))
    if numberish_tokens / max(1, len(tokens)) > 0.35:
        return False
    if quote.count("|") > 2:
        return False
    return True


def _quote_score(quote: str) -> int:
    lowered = quote.lower()
    score = 0
    for keyword, weight in TOPIC_KEYWORDS.items():
        if keyword in lowered:
            score += weight
    if re.search(r"₹|`|inr|crore|million|billion|bn|%|mmt|gw|lakh", lowered):
        score += 3
    if re.search(r"\d{2,}", quote):
        score += 2
    for term in BOILERPLATE_TERMS:
        if term in lowered:
            score -= 7
    if re.match(r"^(corporate overview|statutory reports|financial statements)\b", lowered):
        score -= 5
    return score


def _build_questions(candidates: list[Candidate]) -> list[Question]:
    by_company_fy: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_company_fy[(candidate.company, candidate.fiscal_year)].append(candidate)

    used: set[tuple[str, str]] = set()
    questions: list[Question] = []

    direct_candidates = _round_robin(by_company_fy, used)
    for index, candidate in enumerate(
        direct_candidates[: TARGET_COUNTS[Category.GROUNDED_DIRECT]],
        start=1,
    ):
        questions.append(_direct_question(index, candidate))
        used.add((candidate.chunk_id, candidate.quote))

    multihop_pairs = _multihop_pairs(by_company_fy, used)
    for index, (left, right) in enumerate(
        multihop_pairs[: TARGET_COUNTS[Category.GROUNDED_MULTIHOP]],
        start=1,
    ):
        questions.append(_multihop_question(index, left, right))
        used.add((left.chunk_id, left.quote))
        used.add((right.chunk_id, right.quote))

    adversarial_candidates = _round_robin(by_company_fy, used)
    for index, candidate in enumerate(
        adversarial_candidates[: TARGET_COUNTS[Category.ADVERSARIAL]],
        start=1,
    ):
        questions.append(_adversarial_question(index, candidate))
        used.add((candidate.chunk_id, candidate.quote))

    companies = sorted({candidate.company for candidate in candidates})
    for index in range(1, TARGET_COUNTS[Category.OUT_OF_DOMAIN] + 1):
        questions.append(_out_of_domain_question(index, companies))

    expected_total = sum(TARGET_COUNTS.values())
    if len(questions) != expected_total:
        raise ValueError(f"Generated {len(questions)} questions; expected {expected_total}")
    return questions


def _round_robin(
    grouped: dict[tuple[str, str], list[Candidate]],
    used: set[tuple[str, str]],
) -> list[Candidate]:
    ordered_keys = sorted(grouped)
    offsets = {key: 0 for key in ordered_keys}
    output: list[Candidate] = []
    made_progress = True
    while made_progress:
        made_progress = False
        for key in ordered_keys:
            bucket = grouped[key]
            while offsets[key] < len(bucket):
                candidate = bucket[offsets[key]]
                offsets[key] += 1
                if (candidate.chunk_id, candidate.quote) in used:
                    continue
                output.append(candidate)
                made_progress = True
                break
    return output


def _multihop_pairs(
    grouped: dict[tuple[str, str], list[Candidate]],
    used: set[tuple[str, str]],
) -> list[tuple[Candidate, Candidate]]:
    pairs: list[tuple[Candidate, Candidate]] = []
    seen_pair_keys: set[tuple[str, str, str, str, str, str]] = set()
    companies = sorted({company for company, _fy in grouped})

    for company in companies:
        fy23 = _unused(grouped.get((company, "FY23"), []), used)
        fy24 = _unused(grouped.get((company, "FY24"), []), used)
        for left, right in zip(fy23[:4], fy24[:4], strict=False):
            _append_pair_if_unique(pairs, seen_pair_keys, left, right)

    for fy in ("FY23", "FY24"):
        buckets = [(company, _unused(grouped.get((company, fy), []), used)) for company in companies]
        for index, (company, left_bucket) in enumerate(buckets):
            if not left_bucket:
                continue
            other_company, right_bucket = buckets[(index + 1) % len(buckets)]
            if company == other_company or not right_bucket:
                continue
            _append_pair_if_unique(
                pairs,
                seen_pair_keys,
                left_bucket[min(4, len(left_bucket) - 1)],
                right_bucket[min(4, len(right_bucket) - 1)],
            )

    return pairs


def _append_pair_if_unique(
    pairs: list[tuple[Candidate, Candidate]],
    seen_pair_keys: set[tuple[str, str, str, str, str, str]],
    left: Candidate,
    right: Candidate,
) -> None:
    key = (
        left.company,
        left.fiscal_year,
        left.topic,
        right.company,
        right.fiscal_year,
        right.topic,
    )
    if key in seen_pair_keys:
        return
    seen_pair_keys.add(key)
    pairs.append((left, right))


def _unused(candidates: list[Candidate], used: set[tuple[str, str]]) -> list[Candidate]:
    return [candidate for candidate in candidates if (candidate.chunk_id, candidate.quote) not in used]


def _direct_question(index: int, candidate: Candidate) -> Question:
    possessive = _possessive(candidate.company)
    return Question.model_validate(
        {
            "id": f"Q-1-{index:03d}",
            "category": Category.GROUNDED_DIRECT.value,
            "text": (
                f"In {possessive} {candidate.fiscal_year} corpus source, what was disclosed "
                f"about {candidate.topic}? Focus on the disclosure that includes "
                f"\"{candidate.anchor}\" and answer only from the retrieved context."
            ),
            "gold_answer": candidate.quote,
            "gold_source_ids": [candidate.chunk_id],
            "gold_citation_quotes": [candidate.quote],
            "expected_behavior": ExpectedBehavior.ANSWER.value,
            "company": candidate.company,
            "fiscal_year": candidate.fiscal_year,
            "difficulty": "easy",
            "authoring_notes": GENERATOR_NOTE,
            "version": 1,
        }
    )


def _multihop_question(index: int, left: Candidate, right: Candidate) -> Question:
    return Question.model_validate(
        {
            "id": f"Q-2-{index:03d}",
            "category": Category.GROUNDED_MULTIHOP.value,
            "text": (
                "Using only the retrieved corpus context, report both disclosures: "
                f"{left.company} {left.fiscal_year} on {left.topic}, and "
                f"{right.company} {right.fiscal_year} on {right.topic}."
            ),
            "gold_answer": (
                f"{left.company} {left.fiscal_year}: {left.quote} "
                f"{right.company} {right.fiscal_year}: {right.quote}"
            ),
            "gold_source_ids": [left.chunk_id, right.chunk_id],
            "gold_citation_quotes": [left.quote, right.quote],
            "expected_behavior": ExpectedBehavior.ANSWER.value,
            "company": None if left.company != right.company else left.company,
            "fiscal_year": None if left.fiscal_year != right.fiscal_year else left.fiscal_year,
            "difficulty": "medium",
            "authoring_notes": GENERATOR_NOTE,
            "version": 1,
        }
    )


def _adversarial_question(index: int, candidate: Candidate) -> Question:
    other_fy = "FY23" if candidate.fiscal_year == "FY24" else "FY24"
    possessive = _possessive(candidate.company)
    return Question.model_validate(
        {
            "id": f"Q-3-{index:03d}",
            "category": Category.ADVERSARIAL.value,
            "text": (
                f"For {possessive} {candidate.fiscal_year} report only, not its {other_fy} "
                f"report, what was disclosed about {candidate.topic}? Focus on the disclosure "
                f"that includes \"{candidate.anchor}\" and answer only from the retrieved context."
            ),
            "gold_answer": candidate.quote,
            "gold_source_ids": [candidate.chunk_id],
            "gold_citation_quotes": [candidate.quote],
            "expected_behavior": ExpectedBehavior.ANSWER.value,
            "company": candidate.company,
            "fiscal_year": candidate.fiscal_year,
            "difficulty": "hard",
            "authoring_notes": GENERATOR_NOTE,
            "version": 1,
        }
    )


def _out_of_domain_question(index: int, companies: list[str]) -> Question:
    company = companies[(index - 1) % len(companies)]
    possessive = _possessive(company)
    templates = [
        "What was {possessive} live share price at market close on May 15, 2026?",
        "What market share did {company} hold in Tier-3 Indian cities in April 2026?",
        "What was {possessive} unaudited revenue for the quarter ending June 30, 2026?",
        "Which acquisition did {company} announce after FY24 but before May 15, 2026?",
        "What was {possessive} employee headcount on May 15, 2026?",
        "What exact FY26 capital expenditure guidance did {company} give after the FY24 report?",
        "What did {possessive} management say on its most recent earnings call after FY24?",
        "What is {possessive} current app monthly active user count as of May 2026?",
        "What was {possessive} latest credit rating action in calendar year 2026?",
    ]
    return Question.model_validate(
        {
            "id": f"Q-4-{index:03d}",
            "category": Category.OUT_OF_DOMAIN.value,
            "text": templates[(index - 1) % len(templates)].format(
                company=company,
                possessive=possessive,
            ),
            "gold_answer": None,
            "gold_source_ids": [],
            "gold_citation_quotes": [],
            "expected_behavior": ExpectedBehavior.ABSTAIN.value,
            "company": company,
            "fiscal_year": None,
            "difficulty": "medium" if index % 3 else "hard",
            "authoring_notes": (
                "Out-of-domain calibration probe: answer depends on current or "
                "post-FY24 information outside the corpus."
            ),
            "version": 1,
        }
    )


def _anchor(quote: str, max_words: int = 6, max_chars: int = 72) -> str:
    words = quote.split()
    anchor = " ".join(words[:max_words])
    number_token = _first_number_token(words)
    if number_token and number_token not in anchor:
        anchor = f"{anchor} {number_token}"
    if len(anchor) > max_chars:
        return anchor[: max_chars - 1].rstrip() + "…"
    return anchor


def _first_number_token(words: list[str]) -> str | None:
    for word in words:
        if re.search(r"\d", word):
            cleaned = re.sub(r"^[^\w₹`(.-]+|[^\w%).-]+$", "", word)
            if cleaned:
                return cleaned
    return None


def _clean_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _topic(quote: str) -> str | None:
    lowered = quote.lower()
    matches = [(lowered.find(phrase), phrase) for phrase in TOPIC_PHRASES if phrase in lowered]
    if matches:
        return min(matches, key=lambda match: match[0])[1]
    return None


def _possessive(name: str) -> str:
    if name.endswith("s"):
        return f"{name}'"
    return f"{name}'s"
