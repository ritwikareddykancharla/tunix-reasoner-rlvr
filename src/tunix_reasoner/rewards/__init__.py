"""Composite programmatic verifiable reward suite (RLVR) for clinical policy reasoning."""

from tunix_reasoner.rewards.adjudication_reward import adjudication_accuracy_reward
from tunix_reasoner.rewards.calibration_reward import calibration_penalty
from tunix_reasoner.rewards.citation_reward import grounded_citation_reward
from tunix_reasoner.rewards.composite import CompositeRewardEngine, RewardBreakdown
from tunix_reasoner.rewards.config import RewardConfig
from tunix_reasoner.rewards.format_reward import extract_json_payload, format_schema_reward

__all__ = [
    "CompositeRewardEngine",
    "RewardBreakdown",
    "RewardConfig",
    "adjudication_accuracy_reward",
    "calibration_penalty",
    "extract_json_payload",
    "format_schema_reward",
    "grounded_citation_reward",
]
