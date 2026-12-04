"""Declarative RewardConfig enabling clean YAML/CLI reward ablations."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RewardConfig(BaseModel):
    """Configuration for toggling and weighting programmatic RLVR reward components."""

    enable_format_reward: bool = True
    enable_citation_reward: bool = True
    enable_adjudication_reward: bool = True
    enable_calibration_reward: bool = True
    enable_length_guard: bool = True

    weight_format: float = Field(default=0.25, ge=0.0)
    weight_citation: float = Field(default=0.30, ge=0.0)
    weight_adjudication: float = Field(default=0.45, ge=0.0)
    weight_calibration: float = Field(default=0.50, ge=0.0)

    # Asymmetric clinical safety calibration thresholds
    high_confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    confident_false_denial_penalty: float = Field(default=-1.5, le=0.0)
    uncertain_false_denial_penalty: float = Field(default=-0.75, le=0.0)
    missing_evidence_escalate_reward: float = Field(default=1.0, ge=0.0)
    wrong_approve_on_missing_penalty: float = Field(default=-1.0, le=0.0)

    # Length-hacking guard
    max_preferred_tokens: int = Field(default=320, ge=64)
    length_penalty_per_100_excess: float = Field(default=0.18, ge=0.0)

    def active_terms(self) -> list[str]:
        terms: list[str] = []
        if self.enable_format_reward:
            terms.append("format_schema")
        if self.enable_citation_reward:
            terms.append("grounded_citation")
        if self.enable_adjudication_reward:
            terms.append("adjudication_accuracy")
        if self.enable_calibration_reward:
            terms.append("calibration_penalty")
        if self.enable_length_guard:
            terms.append("length_guard")
        return terms
