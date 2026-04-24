"""Unit tests for scoring logic (populated in Milestone 5).

Planned cases:
- aggregate_judges: mean of two judges per dimension
- is_contested: true iff any dim differs by >1 between judges
- grounding_fidelity_score: primary vs. equal weighting; bounds in [0, 1]
- judges_for_subject: cross-family enforcement (must never return same family)
"""
