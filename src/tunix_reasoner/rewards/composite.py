"""Composite programmatic verifiable reward engine with full ablation support."""

from __future__ import annotations

from dataclasses import dataclass

from tunix_reasoner.data.schema import Decision, PolicyCase
from tunix_reasoner.rewards.adjudication_reward import (
    AdjudicationRewardResult,
    adjudication_accuracy_reward,
)
from tunix_reasoner.rewards.calibration_reward import (
    CalibrationRewardResult,
    calibration_penalty,
)
from tunix_reasoner.rewards.citation_reward import (
    CitationRewardResult,
    grounded_citation_reward,
)
from tunix_reasoner.rewards.config import RewardConfig
from tunix_reasoner.rewards.format_reward import FormatRewardResult, format_schema_reward


def estimate_token_count(text: str) -> int:
    """Fast deterministic token estimator (~1.3 tokens/whitespace word + punctuation)."""
    if not text.strip():
        return 0
    return max(1, int(round(len(text) / 3.8)))


@dataclass(frozen=True)
class RewardBreakdown:
    """Full decomposed reward evaluation for a single (case, completion) rollout."""

    total_reward: float
    format_score: float
    citation_score: float
    adjudication_score: float
    calibration_score: float
    length_penalty: float
    completion_tokens: int
    format_valid: bool
    decision_correct: bool
    predicted_decision: Decision | None
    is_confident_false_denial: bool
    is_false_denial_on_missing: bool
    hallucinated_clauses: tuple[str, ...]
    brier_error: float
    format_detail: FormatRewardResult
    citation_detail: CitationRewardResult
    adjudication_detail: AdjudicationRewardResult
    calibration_detail: CalibrationRewardResult


class CompositeRewardEngine:
    """Modular verifier combining format, citation, adjudication, and safety calibration rewards.

    Any reward term can be cleanly toggled on/off via `RewardConfig` without touching the
    GRPO training loop.
    """

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()

    def score(self, case: PolicyCase, completion: str) -> RewardBreakdown:
        """Compute all programmatic verifier diagnostics and weighted composite reward."""
        cfg = self.config
        fmt = format_schema_reward(completion)
        cit = grounded_citation_reward(case, fmt.parsed)
        adj = adjudication_accuracy_reward(case, fmt.parsed)
        cal = calibration_penalty(case, fmt.parsed, config=cfg)

        tokens = estimate_token_count(completion)
        excess_tokens = max(0, tokens - cfg.max_preferred_tokens)
        len_penalty = (
            round((excess_tokens / 100.0) * cfg.length_penalty_per_100_excess, 4)
            if cfg.enable_length_guard and excess_tokens > 0
            else 0.0
        )

        total = 0.0
        if cfg.enable_format_reward:
            total += cfg.weight_format * fmt.score
        if cfg.enable_citation_reward:
            total += cfg.weight_citation * cit.score
        if cfg.enable_adjudication_reward:
            total += cfg.weight_adjudication * adj.score
        if cfg.enable_calibration_reward:
            total += cfg.weight_calibration * cal.score
        total -= len_penalty

        return RewardBreakdown(
            total_reward=round(total, 6),
            format_score=fmt.score,
            citation_score=cit.score,
            adjudication_score=adj.score,
            calibration_score=cal.score,
            length_penalty=len_penalty,
            completion_tokens=tokens,
            format_valid=fmt.schema_valid,
            decision_correct=adj.exact_match,
            predicted_decision=adj.predicted_decision,
            is_confident_false_denial=cal.is_confident_false_denial,
            is_false_denial_on_missing=cal.is_false_denial_on_missing,
            hallucinated_clauses=cit.hallucinated_clause_ids,
            brier_error=cal.brier_error,
            format_detail=fmt,
            citation_detail=cit,
            adjudication_detail=adj,
            calibration_detail=cal,
        )

    def score_batch(self, cases: list[PolicyCase], completions: list[str]) -> list[RewardBreakdown]:
        """Score a batch of (case, completion) rollouts deterministically."""
        if len(cases) != len(completions):
            raise ValueError("cases and completions must have equal length.")
        return [self.score(c, y) for c, y in zip(cases, completions, strict=True)]
