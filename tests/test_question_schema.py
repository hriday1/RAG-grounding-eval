"""Unit tests for Question schema invariants (populated in Milestone 3).

Planned cases:
- OUT_OF_DOMAIN must have empty gold_source_ids and gold_answer=None
- OUT_OF_DOMAIN must have expected_behavior=ABSTAIN
- Answerable categories must have ≥1 gold_source_id and a non-None gold_answer
- id must start with 'Q-'
"""
