"""Deterministic adjudication accuracy verifier (adjudication_accuracy_reward)."""

from __future__ import annotations

from dataclasses import dataclass

from tunix_reasoner.data.schema import AdjudicationOutput, Decision, PolicyCase


@dataclass(frozen=True)
class AdjudicationRewardResult:
    """Exact outcome verification result against ground-truth policy decision."""

    score: float
    predicted_decision: Decision | None
    ground_truth_decision: Decision
    exact_match: bool


def adjudication_accuracy_reward(
    case: PolicyCase,
    parsed: AdjudicationOutput | None,
) -> AdjudicationRewardResult:
    """Exact deterministic match against ground-truth policy outcome (`APPROVE`, `DENY`, `ESCALATE`).

    Returns +1.0 for exact match, -1.0 for mismatch or unparseable decision.
    """
    if parsed is None:
        return AdjudicationRewardResult(
            score=-1.0,
            predicted_decision=None,
            ground_truth_decision=case.ground_truth_decision,
            exact_match=False,
        )

    matched = parsed.decision == case.ground_truth_decision
    return AdjudicationRewardResult(
        score=1.0 if matched else -1.0,
        predicted_decision=parsed.decision,
        ground_truth_decision=case.ground_truth_decision,
        exact_match=matched,
    )
