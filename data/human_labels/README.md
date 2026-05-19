# Human Labels

Human-label JSONL files live in this directory. These labels are used to audit
LLM judge scores against a human-reviewed subset of evaluated responses.

Each row labels one `EvalResult` response and uses the same 0/1/2 scoring
dimensions as the judge rubric:

```json
{"id":"HL-001","run_id":"eval-run-uuid","question_id":"Q-1-001","subject_model":"gpt-5.4","run_index":0,"annotator_id":"annotator-a","correctness":2,"grounding":2,"calibration":1,"notes":"Answer is correct but slightly overstates the source.","unsupported_claims":[],"version":1}
```

Required identity fields:

- `id`: unique human-label ID, starting with `HL-`.
- `run_id`: `EvalResult.run_id` for the evaluated response.
- `question_id`: `EvalResult.question_id`.
- `subject_model`: `EvalResult.subject_model`.
- `run_index`: `EvalResult.run_index`.
- `annotator_id`: stable ID for the human reviewer.

Run validation:

```bash
.venv/bin/python -m src.cli human-labels validate \
  --labels-path data/human_labels/labels.jsonl \
  --results-dir data/results \
  --expected-annotators-per-item 2
```

Generate annotator agreement:

```bash
.venv/bin/python -m src.cli human-labels agreement \
  --labels-path data/human_labels/labels.jsonl \
  --report-path data/human_labels/agreement.md
```

