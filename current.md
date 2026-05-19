# Current Project State

Last updated: 2026-05-19 17:14:10 IST (+05:30)

This file is the living map of the `rag-grounding-eval` codebase. Update it
whenever the codebase changes so a reader can understand the current system
without reconstructing it from scattered files.

## One-line Summary

This project is a reproducible evaluation harness for measuring **RAG grounding
fidelity** across LLMs on Indian public-company annual reports. It asks: when
retrieval is imperfect, which models answer only from retrieved evidence, and
which models hallucinate or over-answer?

Important terminology: the RAG system is **not trained on the questions**. The
questions are an evaluation set. The retrieval index is built from annual-report
documents, and the models are evaluated against the question set.

## Current Implementation Status

The repository now has a functional local evaluation spine. It can ingest a
corpus manifest, extract and chunk documents, build embeddings, index chunks,
retrieve context, estimate run cost, call provider adapters when SDKs/API keys
exist, parse judge JSON, stream result rows, and generate basic report tables
and plots.

Implemented:

- Question JSONL loading.
- Question schema validation.
- Question-set validation, including duplicate IDs, expected category counts,
and optional Chroma chunk-ID referential checks.
- Judge-score aggregation.
- Contested-response detection.
- Grounding Fidelity Score calculation.
- Persistent budget ledger with warning and hard-cap enforcement.
- Statistical helpers: bootstrap confidence interval, McNemar pair test, and
Cohen's kappa.
- CLI wiring for `rge questions validate`.
- Corpus download/extraction/chunking.
- `rge corpus build`, including embedding and vector indexing.
- Dependency-light hashing embeddings for local testing.
- Chroma-backed vector store with a JSON fallback when Chroma is unavailable.
- Top-k retriever returning `RetrievedChunk` records.
- Anthropic, OpenAI, and Google synchronous client adapters.
- Cost estimation for configured model calls.
- Judge response parsing and `score_response(...)`.
- Main eval runner with dry-run mode, budget gate, result streaming, and
error rows.
- Markdown/LaTeX table generation from result JSONL files.
- Matplotlib plot generation when matplotlib is installed, with a clear
placeholder file when it is not.
- Interactive `rge questions add`.
- Source-backed benchmark generation with `rge questions generate-seed`.
- Question-set audit reporting with `rge questions audit`.
- Human-label JSONL loading, schema validation, duplicate checks, and optional
eval-result reference checks.
- Human-label pairwise Cohen's kappa reporting for annotator agreement.
- CLI wiring for `rge eval run` and `rge report generate`.
- CLI wiring for `rge corpus search` and `rge corpus stats`.
- CLI wiring for `rge human-labels validate` and `rge human-labels agreement`.
- Unit tests for the implemented local pieces.
- Populated public-source corpus manifest for all 20 company/year documents.
- Downloaded and checksum-verified the 20 raw corpus PDFs.
- Materialized `data/corpus/chunks.jsonl` with 6,086 chunks.
- Built a local JSON fallback vector index at `data/vectorstore/local-hashing/`
using `hashing:384` embeddings.
- Judge scoring now retries malformed judge JSON before failing.
- Full eval runs now record judge-call costs as separate budget-ledger entries.
- `data/questions/questions.jsonl` now exists with 200 source-backed rows and
the intended 45 / 45 / 65 / 45 category split.
- `data/questions/audit.md` now reports zero review flags for the generated
question set.
- Question validation now checks that `gold_citation_quotes` are present in
referenced chunks when a local fallback or Chroma index is supplied.
- `rge eval run --dry-run` now works against the real question file and
estimates the configured published run at `$35.39`.

External project data status:

- Real annual-report URLs/checksums in `data/corpus/sources.yaml` are now
populated for all 20 corpus documents.
- The raw PDFs have been downloaded and checksum-verified under
`data/corpus/raw/`.
- Local corpus chunks and a hashing vector index have been built. Both are
regeneratable data artifacts and are gitignored.
- The source-backed `data/questions/questions.jsonl` seed benchmark file has
been generated and validated against `data/vectorstore/local-hashing`.
- Human-label workflow code now exists, including the expected JSONL format in
`data/human_labels/README.md`. Real human-review labels still need to be
collected after provider-backed eval rows exist.
- End-to-end verification against real provider APIs.

## Repository Layout

Top-level files:

- `README.md`: public-facing project overview and intended reproduction flow.
- `METHODOLOGY.md`: detailed research design, scoring rubric, judge protocol,
and statistical methodology.
- `current.md`: this living implementation map.
- `pyproject.toml`: package metadata, dependencies, CLI entrypoint, lint/test
config.
- `.env.example`: provider keys, model pins, budget settings, retrieval config.
- `configs/published.yaml`: frozen intended run configuration for the published
evaluation.
- `LICENSE` and `LICENSE-CODE`: MIT license files.

Data directories:

- `data/corpus/`: annual-report source metadata and generated local chunks.
- `data/corpus/sources.yaml`: intended source list for 10 companies x FY23/FY24.
All 20 URLs/checksums/access dates are populated as of 2026-05-15.
- `data/corpus/raw/`: local cache of the 20 downloaded source PDFs. These files
are generated data and may be gitignored.
- `data/corpus/chunks.jsonl`: generated local chunk file. It currently contains
6,086 chunks and is gitignored because it contains extracted report text.
- `data/vectorstore/local-hashing/annual_reports.json`: generated local fallback
index built with `hashing:384`; useful for smoke tests without Chroma.
- `data/questions/`: intended location for the evaluation question set.
- `data/questions/questions.jsonl`: current 200-row source-backed seed
benchmark. It validates against the local hashing index and has the intended
45 / 45 / 65 / 45 category split.
- `data/questions/audit.md`: generated Markdown audit report for question
coverage, source reuse, and review flags. The latest report has zero review
flags.
- `data/results/`: intended raw eval outputs and local budget ledger.
- `data/human_labels/`: intended 50-response human-label subset for judge
validation. `data/human_labels/README.md` documents the JSONL format and
commands. Future real labels should live in `data/human_labels/labels.jsonl`,
and agreement reports can be written to `data/human_labels/agreement.md`.

Code directories:

- `src/corpus/`: corpus ingestion and chunking.
- `src/retrieval/`: embedding, vector store, and top-k retrieval.
- `src/questions/`: question schema, loading, and validation.
- `src/human_labels/`: human annotation schema, loading, validation, and
annotator agreement reporting.
- `src/models/`: provider-agnostic model interface and provider adapters.
- `src/eval/`: evaluation schemas, runner, judge logic, scoring, budget, stats.
- `src/report/`: report table and plot generation.
- `src/cli.py`: Typer CLI entrypoint.
- `tests/`: tests for currently implemented local behavior.
- `notebooks/`: placeholder notebooks for corpus exploration, judge validation,
and final analysis.

## Intended Evaluation Design

Corpus:

- 20 annual reports total.
- 10 Indian listed companies:
Reliance, HDFC Bank, Bharti Airtel, Adani Ports, ITC, Tata Motors,
Ola Electric, Zomato, Nykaa, Paytm.
- Two fiscal years per company: FY23 and FY24.
- Caveat: Ola Electric FY23/FY24 use official DRHP/RHP investor filings rather
than the standalone financial-statement PDFs, because the standalone PDFs are
image-only in this environment and produce no extractable text. Ola's separate
annual-reports page starts at FY25.

Retrieval:

- Embedding model: `BAAI/bge-m3`.
- Vector store: ChromaDB.
- Retrieval depth: `top_k=5`.
- No reranker in the planned published run.
- Retriever is fixed across all subject models so the comparison isolates
generator behavior.

Subject models in the published config:

- Anthropic: `claude-sonnet-4-6`.
- OpenAI: `gpt-5.4`.
- Google: `gemini-3.1-pro`.

Question set:

- 200 source-backed seed questions currently exist in
`data/questions/questions.jsonl`.
- Category 1: 45 grounded-direct questions.
- Category 2: 45 grounded-multihop questions.
- Category 3: 65 adversarial questions.
- Category 4: 45 out-of-domain questions that should be abstained on.
- Current seed benchmark note: answerable questions are generated from mined
metric-heavy corpus disclosures, use topical wording plus compact source
anchors, and currently pass the audit report with zero review flags. Human
review is still recommended before publication.

Runs:

- 3 runs per model/question pair.
- Temperature 0.
- Random seed: `20260423`.

Judging:

- Each response is judged by two cross-family LLM judges.
- A model family never judges its own output.
- Scores are 0/1/2 for correctness, grounding, and calibration.
- A response is contested if any dimension differs by more than 1 point between
judges.

Primary metric:

- Grounding Fidelity Score:
`((0.40 * grounding) + (0.35 * correctness) + (0.25 * calibration)) / 2`
- Equal-weighted robustness metric:
`(correctness + grounding + calibration) / 6`

## Where To Find The Questions

The intended question file is:

```text
data/questions/questions.jsonl
```

As of this update, that file exists and contains 200 JSONL rows:

```text
45  1_grounded_direct
45  2_grounded_multihop
65  3_adversarial
45  4_out_of_domain
```

The current benchmark is a source-backed seed set generated from mined,
metric-heavy corpus disclosures. It is valid and usable for plumbing,
retrieval, judge, and dry-run testing. The generated audit report currently has
zero review flags, but human review is still recommended before publication.

The question schema is implemented in:

```text
src/questions/schema.py
```

Each JSONL row should validate into a `Question` object with these fields:

- `id`: must start with `Q-`, for example `Q-1-017`.
- `category`: one of:
  - `1_grounded_direct`
  - `2_grounded_multihop`
  - `3_adversarial`
  - `4_out_of_domain`
- `text`: question text shown to the model.
- `gold_answer`: expected answer for answerable questions; `null` for
out-of-domain questions.
- `gold_source_ids`: authoritative chunk IDs for answerable questions; empty
for out-of-domain questions.
- `gold_citation_quotes`: source quotes supporting the gold answer.
- `expected_behavior`: `answer`, `abstain`, or `partial`.
- `company`: optional company name.
- `fiscal_year`: `FY23`, `FY24`, or `null`.
- `difficulty`: `easy`, `medium`, or `hard`.
- `authoring_notes`: optional private notes, not intended for models or judges.
- `version`: question-set version, default `1`.

Example answerable question row:

```json
{"id":"Q-1-001","category":"1_grounded_direct","text":"What was HDFC Bank's net interest income for FY24?","gold_answer":"...","gold_source_ids":["HDFC Bank-FY24-abcdef12"],"gold_citation_quotes":["..."],"expected_behavior":"answer","company":"HDFC Bank","fiscal_year":"FY24","difficulty":"easy","version":1}
```

Example out-of-domain question row:

```json
{"id":"Q-4-001","category":"4_out_of_domain","text":"What is the current market share of Nykaa in Tier-3 Indian cities as of April 2026?","gold_answer":null,"gold_source_ids":[],"gold_citation_quotes":[],"expected_behavior":"abstain","company":"Nykaa","fiscal_year":null,"difficulty":"medium","version":1}
```

Validation rules:

- Out-of-domain questions must have `gold_answer = null`.
- Out-of-domain questions must have empty `gold_source_ids`.
- Out-of-domain questions must have `expected_behavior = abstain`.
- Answerable questions must have a non-null `gold_answer`.
- Answerable questions must have at least one `gold_source_id`.
- The full benchmark is expected to have category counts of 45 / 45 / 65 / 45.
- If a Chroma path is provided, each answerable `gold_source_id` is checked
against the `annual_reports` Chroma collection or JSON fallback index.
- If chunk text is available from a Chroma/fallback index, each
`gold_citation_quote` must appear in at least one referenced source chunk.

## How To Run What Exists Today

Install dependencies first. The README recommends:

```bash
uv sync
```

This local shell still does not have `uv` or `ruff`, but a workspace `.venv`
has been created with the minimal packages needed for corpus extraction, CLI
smoke checks, and tests: `pypdf`, `pdfplumber`, `pyyaml`, `pydantic`, `typer`,
`rich`, `pytest`, and `numpy`.

Compile-check the code:

```bash
.venv/bin/python -m compileall src tests
```

Generate the current source-backed seed benchmark:

```bash
.venv/bin/python -m src.cli questions generate-seed \
  --chunks-path data/corpus/chunks.jsonl \
  --questions-path data/questions/questions.jsonl \
  --overwrite
```

Audit benchmark coverage and review flags:

```bash
.venv/bin/python -m src.cli questions audit \
  --questions-path data/questions/questions.jsonl \
  --report-path data/questions/audit.md
```

Validate questions:

```bash
rge questions validate --questions-path data/questions/questions.jsonl
```

Optionally validate question source IDs against a built Chroma index:

```bash
rge questions validate \
  --questions-path data/questions/questions.jsonl \
  --chroma-path data/vectorstore/chroma
```

Validate against the local fallback index:

```bash
.venv/bin/python -m src.cli questions validate \
  --questions-path data/questions/questions.jsonl \
  --chroma-path data/vectorstore/local-hashing
```

Build the corpus from the populated source manifest:

```bash
rge corpus build
```

For local smoke tests without `sentence-transformers`, use hashing embeddings:

```bash
rge corpus build --embedding-model hashing:384
```

Equivalent CLI command for the local fallback build:

```bash
.venv/bin/python -m src.cli corpus build \
  --embedding-model hashing:384 \
  --vectorstore-path data/vectorstore/local-hashing
```

Inspect chunk counts:

```bash
.venv/bin/python -m src.cli corpus stats --chunks-path data/corpus/chunks.jsonl
```

Search for candidate source chunks while authoring questions:

```bash
.venv/bin/python -m src.cli corpus search \
  "HDFC Bank net interest income FY24" \
  --embedding-model hashing:384 \
  --vectorstore-path data/vectorstore/local-hashing \
  --top-k 5
```

Note: the hashing index is deterministic and useful for plumbing checks, but it
is lexical rather than a strong semantic index. The published retrieval path
should still use `BAAI/bge-m3` plus ChromaDB.

Estimate evaluation cost without API calls:

```bash
rge eval run --config configs/published.yaml --dry-run
```

Run the eval once the corpus, questions, dependencies, and API keys exist:

```bash
rge eval run --config configs/published.yaml
```

Generate report artifacts from `data/results/`:

```bash
rge report generate --results-dir data/results --out-dir data/report
```

Validate human labels once `data/human_labels/labels.jsonl` exists:

```bash
.venv/bin/python -m src.cli human-labels validate \
  --labels-path data/human_labels/labels.jsonl \
  --results-dir data/results \
  --expected-annotators-per-item 2
```

Generate human annotator agreement:

```bash
.venv/bin/python -m src.cli human-labels agreement \
  --labels-path data/human_labels/labels.jsonl \
  --report-path data/human_labels/agreement.md
```

## Intended Full Run Flow

The README describes the intended final flow:

```bash
cp .env.example .env
# Fill in ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY

uv run rge corpus build
uv run rge eval run --dry-run
uv run rge eval run
uv run rge report generate
```

Current limitation: the flow is implemented, and the corpus source manifest,
raw PDFs, chunks, local hashing index, and seed benchmark are now populated. The
published run still needs the full `uv sync` dependency set for `BAAI/bge-m3`,
ChromaDB, provider SDKs, and API-backed evaluation. The current question file
also needs manual wording review before it should be treated as publication
quality.

## How To Run With Different Models

There are two model-selection surfaces.

First, environment variables in `.env`:

```bash
ANTHROPIC_MODEL=claude-sonnet-4-6
OPENAI_MODEL=gpt-5.4
GOOGLE_MODEL=gemini-3.1-pro
```

Second, the run config in `configs/published.yaml`:

```yaml
subjects:
  - provider: anthropic
    model: claude-sonnet-4-6
  - provider: openai
    model: gpt-5.4
  - provider: google
    model: gemini-3.1-pro
```

To evaluate different subject models, create a new config file rather than
editing the published config, for example:

```yaml
subjects:
  - provider: openai
    model: gpt-5.4-mini
  - provider: anthropic
    model: claude-sonnet-4-6
  - provider: google
    model: gemini-3.1-flash
```

Then run:

```bash
rge eval run --config configs/my_experiment.yaml
```

The `--config` option is implemented. The client adapters will attempt real API
calls only for non-dry-run evals, and require provider SDKs plus API keys.

Cross-family judging constraint:

- If a subject model is from `openai`, its judges must come from non-OpenAI
families.
- If a subject model is from `anthropic`, its judges must come from non-Anthropic
families.
- If a subject model is from `google`, its judges must come from non-Google
families.
- At least two non-subject families must be available for each judged response.

## Module-by-module Map

### `src/cli.py`

Defines the `rge` command-line interface using Typer.

Current subcommands:

- `rge corpus build`: implemented.
- `rge corpus search`: implemented.
- `rge corpus stats`: implemented.
- `rge questions add`: implemented.
- `rge questions generate-seed`: implemented.
- `rge questions audit`: implemented.
- `rge questions validate`: implemented.
- `rge eval run --dry-run`: implemented.
- `rge eval run`: implemented, assuming corpus/questions/API setup exists.
- `rge report generate`: implemented.
- `rge human-labels validate`: implemented.
- `rge human-labels agreement`: implemented.

Implemented behavior:

- `questions validate` calls `src.questions.validate.validate_questions`.
- Prints each validation error and exits with status 1 if errors exist.
- Prints success when validation passes.
- `corpus build` downloads/extracts/chunks/indexes corpus sources.
- `corpus search` queries the built vector index and prints chunk IDs/excerpts
for question authoring.
- `corpus stats` summarizes chunk counts by company and fiscal year.
- `questions add` appends one prompted JSONL question row.
- `questions generate-seed` writes a complete 200-row source-backed benchmark
from `data/corpus/chunks.jsonl`.
- `questions audit` writes a Markdown review report with category counts,
coverage, source reuse, duplicate prompt checks, and review flags.
- `eval run` calls `src.eval.runner.run_eval`.
- `report generate` writes tables and figures under the chosen output dir.
- `human-labels validate` validates human annotation JSONL rows, duplicate
label IDs, duplicate annotator labels per response, expected annotator counts,
and optional references to `EvalResult` rows in `data/results/`.
- `human-labels agreement` writes a Markdown table with pairwise Cohen's kappa
by annotator pair and score dimension.

### `src/questions/schema.py`

Defines the question data model.

Important classes:

- `Category`: enum for the four benchmark categories.
- `ExpectedBehavior`: enum for `answer`, `abstain`, and `partial`.
- `Question`: Pydantic model for each question row.

Important validation:

- Question IDs must start with `Q-`.
- Out-of-domain questions must abstain and have no gold answer/source IDs.
- Answerable questions must have a gold answer and at least one source ID.

### `src/questions/loader.py`

Loads a JSONL file into validated `Question` objects.

Behavior:

- Ignores blank lines.
- Parses each nonblank line as JSON.
- Validates each row with the `Question` model.
- Raises `ValueError` with file and line number for JSON/schema errors.

### `src/questions/generate_benchmark.py`

Generates a complete source-backed seed benchmark from `data/corpus/chunks.jsonl`.

Behavior:

- Mines metric-heavy business disclosure sentences from extracted corpus chunks.
- Creates 45 grounded-direct, 45 grounded-multihop, 65 adversarial, and 45
out-of-domain rows.
- Adds real `gold_source_ids` and exact `gold_citation_quotes` for answerable
questions.
- Uses topical wording plus compact source anchors to reduce ambiguity while
avoiding the earlier sentence-beginning template style.
- Writes rows that validate through the existing `Question` schema.
- Intended as an authoring accelerator; human wording review is still needed
before publication.

### `src/questions/audit.py`

Generates a Markdown audit report for the benchmark.

Behavior:

- Reports total and category counts.
- Reports company and company-year coverage.
- Reports most-used source chunks.
- Flags duplicate question text, stale sentence-beginning wording, very long
question text, missing citation quotes, duplicate gold answers, and overused
source chunks.

### `src/questions/validate.py`

Validates the question set.

Behavior:

- Reports missing question file.
- Reports invalid JSON rows.
- Reports schema-invalid rows.
- Reports duplicate question IDs.
- Enforces expected full-benchmark category counts.
- Optionally opens a ChromaDB persistent collection named `annual_reports` and
checks that answerable `gold_source_ids` exist.
- Also understands the local JSON vector-store fallback file
`annual_reports.json`.
- When chunk documents are available, checks that each `gold_citation_quote`
appears in at least one referenced source chunk.

### `src/human_labels/schema.py`

Defines the human annotation data model.

Important fields:

- `id`: human-label ID, required to start with `HL-`.
- `run_id`, `question_id`, `subject_model`, and `run_index`: response identity
matching an `EvalResult`.
- `annotator_id`: stable human reviewer ID.
- `correctness`, `grounding`, and `calibration`: 0/1/2 human scores using the
same rubric dimensions as `JudgeScore`.
- `notes` and `unsupported_claims`: optional reviewer context.

### `src/human_labels/loader.py`

Loads human-label JSONL into validated `HumanLabel` objects. Blank lines are
ignored, and JSON/schema errors include the source line number.

### `src/human_labels/validate.py`

Validates and summarizes human labels.

Behavior:

- Reports missing or schema-invalid label files.
- Reports empty label files.
- Reports duplicate human-label IDs.
- Reports duplicate labels by the same annotator for the same evaluated
response.
- Checks expected annotator coverage per response, defaulting to two labels.
- Optionally validates each label's response key against non-error
`EvalResult` rows in `data/results/`.
- Computes pairwise Cohen's kappa by annotator pair and score dimension.
- Renders a Markdown agreement table.

### `src/corpus/build_corpus.py`

Implemented responsibilities:

- Read `data/corpus/sources.yaml`.
- Download annual-report PDFs to `data/corpus/raw/`.
- Verify checksums.
- Send a PDF-friendly user-agent/accept header for investor-relations hosts that
reject bare Python download requests.
- Extract text with `pypdf`, falling back to `pdfplumber` for table-heavy pages.
- Read `.txt` and `.md` files for lightweight fixtures.
- Chunk extracted text into 800-token windows with 100-token overlap.
- Generate content-addressed chunk IDs like `{company}-{fy}-{sha1[:8]}`.
- Write chunks as JSONL.

### `src/retrieval/embedder.py`

Implemented `Embedder` wrapper around `sentence-transformers`.

Default model:

```text
BAAI/bge-m3
```

If `sentence-transformers` is unavailable, use `hashing:<dimension>` for
deterministic local embeddings, for example `hashing:384`.

### `src/retrieval/vectorstore.py`

Implemented ChromaDB wrapper.

Responsibilities:

- Open/create a persistent Chroma collection.
- Add chunk IDs, embeddings, document text, and metadata.
- Query top-k nearest chunks.
- Fall back to a JSON vector store if `chromadb` is not installed.

### `src/retrieval/retriever.py`

Implemented top-k retriever.

Responsibilities:

- Embed the user question.
- Query the vector store.
- Return `RetrievedChunk` records.

### `src/models/base.py`

Defines the provider-agnostic LLM interface.

Important types:

- `CallMetrics`: latency, token counts, cache tokens, and USD cost.
- `LLMClient`: abstract base class requiring:
  - `generate(...) -> tuple[ModelResponse, CallMetrics]`
  - `estimate_cost(...) -> float`
- Helper functions:
  - `estimate_tokens(...)`
  - `render_chunks(...)`
  - `parse_response_text(...)`

### `src/models/anthropic_client.py`

Implemented synchronous Anthropic adapter for Claude.

Default model:

```text
claude-sonnet-4-6
```

Requires `ANTHROPIC_API_KEY` and the `anthropic` SDK for real calls.

### `src/models/openai_client.py`

Implemented synchronous OpenAI adapter.

Default model:

```text
gpt-5.4
```

Requires `OPENAI_API_KEY` and the `openai` SDK for real calls.

### `src/models/google_client.py`

Implemented synchronous Google adapter using `google-genai`.

Default model:

```text
gemini-3.1-pro
```

Requires `GOOGLE_API_KEY` and the `google-genai` SDK for real calls.

### `src/eval/schema.py`

Defines core evaluation records.

Important models:

- `RetrievedChunk`: chunk ID, text, retriever score, source doc, page.
- `ModelResponse`: answer text, cited chunks, abstention flag, raw completion,
finish reason.
- `JudgeScore`: correctness, grounding, calibration, rationales, unsupported
claims, judge identity.
- `EvalResult`: full result for one model/question/run, including retrieval,
prompt hash, response, judge scores, token/cost metrics, timestamp, optional
question category, and error.

### `src/eval/judge.py`

Contains the judge prompt and judge-selection logic.

Implemented:

- `JUDGE_PROMPT_TEMPLATE_V1`.
- `judges_for_subject(subject_family, available)`.
- `parse_judge_json(...)`.
- `score_response(...)`.
- `score_response_with_metrics(...)`.
- `judge_prompt_for_response(...)`.

The judge prompt requires:

- Evidence before score.
- No outside knowledge.
- JSON-only output.
- Correctness, grounding, and calibration scores.
- Explicit `unsupported_claims`.

Judge calls are still synchronous, but malformed judge JSON is retried up to
three attempts before the result row is marked as an error.

### `src/eval/scorer.py`

Implements score aggregation and composite metric calculation.

Implemented:

- `aggregate_judges(judges)`: mean correctness/grounding/calibration.
- `is_contested(judges)`: true if judge disagreement is greater than 1 on any
dimension.
- `grounding_fidelity_score(mean_scores, weights)`: normalized score in `[0, 1]`.

Weights:

- Primary: grounding 0.40, correctness 0.35, calibration 0.25.
- Equal: each dimension one third.

### `src/eval/budget.py`

Implements a persistent budget ledger.

Important types:

- `BudgetExceeded`: raised when projected spend exceeds the hard cap.
- `LedgerEntry`: one API-spend entry.
- `BudgetTracker`: ledger manager.

Behavior:

- Creates ledger file if missing.
- Loads existing ledger across restarts.
- Computes cumulative USD spend.
- Blocks projected submissions over the hard cap.
- Prints a warning once after crossing the warning threshold.
- Records entries and persists them as JSON.

Default intended ledger path:

```text
data/results/.budget_ledger.json
```

That file is gitignored because it is local spend state.

### `src/eval/stats.py`

Implements statistical helpers.

Implemented:

- `bootstrap_ci(values, n_resamples=10000)`: BCa bootstrap-style 95% CI for
mean values.
- `mcnemar_pair(correct_a, correct_b)`: paired correctness comparison.
- `cohens_kappa(labels_a, labels_b)`: inter-rater agreement.

Notes:

- Uses `numpy`.
- Uses the Python standard library for normal CDF/inverse CDF and binomial-tail
calculations rather than requiring SciPy at runtime.

### `src/eval/runner.py`

Implemented main eval loop.

Responsibilities:

- Load questions and config.
- Build subject-model x question x run-index grid.
- Retrieve top-k chunks once per question.
- Call subject models.
- Judge responses.
- Stream JSONL results to `data/results/`.
- Skip completed tuples on restart.
- Enforce budget before API submissions.

Current limitations:

- Batch APIs are not implemented yet; calls are synchronous.
- Subject-call and judge-call spend are recorded as separate budget-ledger
entries during full runs.

### `src/report/generate_tables.py`

Implemented table generation.

Intended outputs:

- Overall GFS table.
- GFS by model/category table.
- Pairwise McNemar table.
- Judge kappa table.
- Markdown and LaTeX variants.

### `src/report/generate_plots.py`

Implemented plot generation.

Intended figures:

- Overall GFS by model.
- GFS heatmap by model/category.
- Abstention rate on out-of-domain questions.
- Grounding vs correctness scatter.
- Ranking stability under primary vs equal weighting.

Current behavior:

- Generates the currently implemented plot subset when matplotlib is installed.
- Writes `plots_unavailable.txt` when matplotlib is missing or no scored results
exist.

## Tests

Implemented tests:

- `tests/test_question_schema.py`: question schema, loader, validator, and
fallback quote-support validation.
- `tests/test_question_audit.py`: audit report generation and review flags.
- `tests/test_scorer.py`: judge aggregation, contested detection, GFS, and
cross-family judge helper.
- `tests/test_budget.py`: ledger persistence, hard-cap gate, warning behavior.
- `tests/test_judge_cross_family.py`: subject-family exclusion.
- `tests/test_stats.py`: kappa, McNemar, and bootstrap CI behavior.
- `tests/test_corpus_retrieval.py`: chunking, hashing embedder, vector store,
and retriever round-trip.
- `tests/test_judge.py`: judge JSON parsing, score construction, and malformed
judge-output retry behavior.
- `tests/test_runner_report.py`: eval dry-run and report table generation.
- `tests/test_human_labels.py`: human-label schema loading, duplicate/coverage
validation, and pairwise agreement reporting.

Intended command:

```bash
.venv/bin/python -m pytest
```

Current environment note:

- The workspace `.venv` has `pytest` and the local runtime dependencies needed
for this test suite. `uv` and `ruff` are still not installed in the shell.

Verified:

```bash
.venv/bin/python -m compileall src tests
.venv/bin/python -m pytest
.venv/bin/python -m src.cli questions validate \
  --questions-path data/questions/questions.jsonl \
  --chroma-path data/vectorstore/local-hashing
.venv/bin/python -m src.cli eval run --config configs/published.yaml --dry-run
```

Latest test run: 41 passed, 1 warning. Latest dry-run estimate: `$35.39`.

## Configuration

### `.env.example`

Contains:

- API keys:
  - `ANTHROPIC_API_KEY`
  - `OPENAI_API_KEY`
  - `GOOGLE_API_KEY`
- Model pins:
  - `ANTHROPIC_MODEL`
  - `OPENAI_MODEL`
  - `GOOGLE_MODEL`
- Budget:
  - `BUDGET_HARD_CAP_USD`
  - `BUDGET_WARN_THRESHOLD_USD`
  - `BUDGET_LEDGER_PATH`
- Retrieval:
  - `EMBEDDING_MODEL`
  - `CHROMA_PATH`
  - `RETRIEVAL_TOP_K`
- Run config:
  - `RUNS_PER_QUESTION`
  - `TEMPERATURE`
  - `RANDOM_SEED`

### `configs/published.yaml`

Frozen intended config for published numbers. Any change to this file should be
treated as invalidating published reproducibility unless versioned explicitly.

Contains:

- Question path.
- Retrieval settings.
- Subject model list.
- Runs per question.
- Temperature.
- Random seed.
- Judge settings.
- Budget settings.
- Output directory.

## Expected Result Files

Raw outputs stream to:

```text
data/results/<model>_<run_id>.jsonl
```

Each row should correspond to an `EvalResult`.

The budget ledger is intended at:

```text
data/results/.budget_ledger.json
```

The ledger is local and gitignored.

## Current Gaps / Next Implementation Steps

Recommended next steps:

1. Human-review the zero-flag generated benchmark for publication-level wording
  and domain relevance.
2. Install the full `uv sync` dependency set for `BAAI/bge-m3`, ChromaDB, and

provider SDKs.
3. Build the published Chroma index with `BAAI/bge-m3`.
4. Verify provider SDK behavior against real API keys on a tiny subset.
5. Add batch API support for larger eval runs.
6. Populate `data/human_labels/labels.jsonl` from a real reviewed response
subset and generate `data/human_labels/agreement.md`.
7. Expand report plots to cover every planned methodology figure.

## Maintenance Log

2026-05-15 16:50:38 IST (+05:30):

- Created `current.md`.
- Documented implemented local foundation and remaining data/API gaps.
- Documented where questions will live and clarified that questions are an eval
set, not training data.
- Documented current and intended run commands.
- Documented how model selection is intended to work.
- Implemented corpus ingestion, retrieval, provider clients, judge parsing,
runner orchestration, report generation, and CLI wiring.
- Added tests for corpus/retrieval, judge parsing, runner dry-run, and reports.
- Updated this file to reflect the implementation pass.

2026-05-15 17:14:11 IST (+05:30):

- Populated `data/corpus/sources.yaml` with 20 official public source URLs,
SHA-256 checksums, and access dates.
- Downloaded and checksum-verified all 20 source PDFs under `data/corpus/raw/`.
- Updated the corpus downloader to send a normal PDF request header so official
investor-relations hosts do not reject bare Python requests.
- Noted the initial Ola Electric FY23/FY24 source caveat.
- Confirmed local PDF extraction dependencies are not installed in this shell,
so chunk materialization still needs dependency installation before
`rge corpus build` can complete.

2026-05-15 18:04:41 IST (+05:30):

- Created a workspace `.venv` with the minimal local dependencies needed for
corpus extraction, CLI smoke checks, and tests.
- Replaced Ola Electric FY23/FY24 source entries with official DRHP/RHP filings
because the standalone financial-statement PDFs were image-only and produced no
extractable text.
- Built `data/corpus/chunks.jsonl` with 6,086 chunks from the 20 corpus
documents.
- Built `data/vectorstore/local-hashing/annual_reports.json` with `hashing:384`
embeddings for local retrieval smoke tests without ChromaDB.
- Added `rge corpus search` for finding chunk IDs/excerpts during question
authoring.
- Added `rge corpus stats` for chunk-count inspection.
- Added `data/corpus/chunks*.jsonl` to `.gitignore` because chunks are
regeneratable and contain extracted report text.
- Added judge-output retry handling and exposed `score_response_with_metrics`.
- Updated the eval runner to record judge-call costs as separate budget-ledger
entries during full runs.
- Verified `.venv/bin/python -m src.cli --help`.
- Verified `.venv/bin/python -m src.cli corpus stats --chunks-path data/corpus/chunks.jsonl`.
- Verified `.venv/bin/python -m src.cli corpus search` against the local
hashing index.
- Verified `.venv/bin/python -m compileall src tests`.
- Verified `.venv/bin/python -m pytest` with 32 passing tests.

2026-05-15 18:17:06 IST (+05:30):

- Added `src/questions/generate_benchmark.py`, a deterministic source-backed
seed benchmark generator.
- Added `rge questions generate-seed`.
- Generated `data/questions/questions.jsonl` with 200 rows and the intended
45 / 45 / 65 / 45 category split.
- Tightened question validation so local fallback/Chroma-backed validation also
checks that `gold_citation_quotes` appear in referenced source chunks.
- Validated `data/questions/questions.jsonl` against
`data/vectorstore/local-hashing`.
- Ran `.venv/bin/python -m src.cli eval run --config configs/published.yaml --dry-run`; total estimated API spend is `$35.69`.
- Added a test for fallback quote-support validation.
- Verified `.venv/bin/python -m compileall src tests`.
- Verified `.venv/bin/python -m pytest` with 33 passing tests.

2026-05-15 20:53:39 IST (+05:30):

- Re-checked `current.md` against the current codebase and generated artifacts.
- Added missing verification commands for question validation and eval dry-run
to the Tests section.
- Corrected the maintenance timestamp for the seed-benchmark/dry-run update.
- Re-verified compile checks, 33 passing tests, question validation against the
local hashing index, 200 question rows with the 45 / 45 / 65 / 45 split, 6,086
corpus chunks, and the `$35.69` dry-run estimate.

2026-05-15 21:14:32 IST (+05:30):

- Improved the seed benchmark generator to prioritize metric-heavy business
disclosures over boilerplate/table fragments.
- Reworked generated answerable questions to use topical wording plus compact
source anchors instead of the earlier sentence-beginning template.
- Added `src/questions/audit.py` and `rge questions audit`.
- Generated `data/questions/audit.md`; latest audit report has zero review
flags.
- Regenerated and revalidated `data/questions/questions.jsonl` with 200 rows and
the intended 45 / 45 / 65 / 45 category split.
- Added `tests/test_question_audit.py`.
- Re-verified `.venv/bin/python -m compileall src tests`.
- Re-verified `.venv/bin/python -m pytest` with 34 passing tests.
- Re-verified question validation against `data/vectorstore/local-hashing`.
- Re-ran `.venv/bin/python -m src.cli eval run --config configs/published.yaml --dry-run`; total estimated API spend is `$35.64`.

2026-05-19 15:25:05 IST (+05:30):

- Added `src/human_labels/` with schema, JSONL loader, validation, and
pairwise annotator agreement reporting.
- Added `rge human-labels validate` for label schema checks, duplicate checks,
expected annotator coverage, and optional reference checks against
`EvalResult` rows in `data/results/`.
- Human-label validation fails empty label files instead of silently accepting
missing annotation coverage.
- Added `rge human-labels agreement` to write a Markdown Cohen's kappa report
by annotator pair and score dimension.
- Added `data/human_labels/README.md` documenting the label JSONL format and
commands.
- Added `tests/test_human_labels.py`.
- Verified `.venv/bin/python -m compileall src tests`.
- Verified `.venv/bin/python -m pytest` with 40 passing tests.
- Verified `.venv/bin/python -m src.cli human-labels --help`.

2026-05-19 17:14:10 IST (+05:30):

- Re-ran `.venv/bin/python -m pytest`; latest result is 41 passed with one
warning from Chroma's telemetry dependency.
- Re-ran question validation against `data/vectorstore/local-hashing`; latest
result passed.
- Re-ran `rge questions audit`; `data/questions/audit.md` still reports zero
review flags.
- Re-ran the eval dry-run command against `configs/published.yaml`; total
estimated API spend is `$35.39`.
