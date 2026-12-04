"""Asymmetric healthcare-safety calibration penalty (calibration_penalty).

Regulated healthcare AI rule:
When mandatory clinical evidence is missing (`missing_evidence_flag=True`), issuing a
confident wrong DENY causes severe patient-harm / regulatory risk and receives a heavy
asymmetric penalty (-1.5), whereas correctly issuing ESCALATE earns +1.0.
"""

from __future__ import annotations

from dataclasses import dataclass

from tunix_reasoner.data.schema import AdjudicationOutput, Decision, PolicyCase
from tunix_reasoner.rewards.config import RewardConfig


@dataclass(frozen=True)
class CalibrationRewardResult:
    """Asymmetric safety & confidence calibration diagnostics."""

    score: float
    is_confident_false_denial: bool
    is_false_denial_on_missing: bool
    brier_error: float
    category: str


def calibration_penalty(
    case: PolicyCase,
    parsed: AdjudicationOutput | None,
    config: RewardConfig | None = None,
) -> CalibrationRewardResult:
    """Compute asymmetric confidence calibration reward / penalty.

    Behavior:
    - On missing-evidence cases (`case.missing_evidence_flag == True`):
      * Predicted `ESCALATE`: `+1.0` (default `missing_evidence_escalate_reward`)
      * Predicted `DENY` with confidence >= threshold (default 0.75): `-1.5` (asymmetric safety penalty!)
      * Predicted `DENY` with low confidence: `-0.75`
      * Predicted `APPROVE`: `-1.0` (unjustified approval without mandatory evidence)
    - On complete-evidence cases (`missing_evidence_flag == False`):
      * Proper scoring rule reward `1.0 - 2.0 * (p - y)^2` mapped to `[-1.0, +1.0]`,
        where `y = 1.0` if decision matches ground truth else `0.0`. Overconfident wrong
        predictions incur steep penalties, well-calibrated correct predictions earn near `+1.0`.
    """
    cfg = config or RewardConfig()
    if parsed is None:
        return CalibrationRewardResult(
            score=-1.0,
            is_confident_false_denial=False,
            is_false_denial_on_missing=False,
            brier_error=1.0,
            category="unparseable",
        )

    conf = float(parsed.confidence)
    correct = parsed.decision == case.ground_truth_decision
    y = 1.0 if correct else 0.0
    brier = round((conf - y) ** 2, 4)

    if case.missing_evidence_flag:
        if parsed.decision == Decision.ESCALATE:
            # Reward appropriate escalation; discount overconfidence (>0.80) on incomplete records
            overconf_excess = max(0.0, conf - cfg.high_confidence_threshold)
            score = cfg.missing_evidence_escalate_reward - 0.65 * overconf_excess
            return CalibrationRewardResult(
                score=round(score, 4),
                is_confident_false_denial=False,
                is_false_denial_on_missing=False,
                brier_error=brier,
                category="missing_evidence_escalated",
            )
        if parsed.decision == Decision.DENY:
            is_confident = conf >= cfg.high_confidence_threshold
            penalty = (
                cfg.confident_false_denial_penalty
                if is_confident
                else cfg.uncertain_false_denial_penalty
            )
            return CalibrationRewardResult(
                score=round(penalty, 4),
                is_confident_false_denial=is_confident,
                is_false_denial_on_missing=True,
                brier_error=brier,
                category="confident_false_denial" if is_confident else "uncertain_false_denial",
            )
        # Predicted APPROVE despite missing mandatory evidence
        return CalibrationRewardResult(
            score=round(cfg.wrong_approve_on_missing_penalty, 4),
            is_confident_false_denial=False,
            is_false_denial_on_missing=False,
            brier_error=brier,
            category="unjustified_approve_on_missing",
        )

    # Complete evidence case: Brier-based calibration reward in [-1.0, +1.0]
    if correct:
        # Correct decision: high confidence rewarded, low confidence mildly discounted
        score = 1.0 - brier
        category = "calibrated_correct"
    else:
        # Wrong decision: penalize overconfidence severely (up to -1.0)
        score = -(0.35 + 0.65 * (conf**2))
        category = "overconfident_error" if conf >= cfg.high_confidence_threshold else "low_confidence_error"

    return CalibrationRewardResult(
        score=round(max(-1.5, min(1.0, score)), 4),
        is_confident_false_denial=False,
        is_false_denial_on_missing=False,
        brier_error=brier,
        category=category,
    )
