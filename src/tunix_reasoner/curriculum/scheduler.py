"""Dynamic multi-domain curriculum scheduler for GRPO/RLVR post-training.

Paces exposure across 4 synthetic clinical-policy difficulty tiers based on rolling
format compliance, KL divergence against the reference policy, and completion-length
drift to prevent format collapse and length-hacking.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from pydantic import BaseModel, Field

from tunix_reasoner.data.dataset import PolicyDataset
from tunix_reasoner.data.schema import CurriculumTier, PolicyCase

TIER_ORDER: tuple[CurriculumTier, ...] = (
    CurriculumTier.TIER1_SINGLE_CLAUSE,
    CurriculumTier.TIER2_MULTI_CRITERIA,
    CurriculumTier.TIER3_AMENDED_POLICY,
    CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION,
)

# Progressive stage distributions over (tier1, tier2, tier3, tier4)
STAGE_DISTRIBUTIONS: tuple[dict[CurriculumTier, float], ...] = (
    {
        CurriculumTier.TIER1_SINGLE_CLAUSE: 0.65,
        CurriculumTier.TIER2_MULTI_CRITERIA: 0.25,
        CurriculumTier.TIER3_AMENDED_POLICY: 0.05,
        CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION: 0.05,
    },
    {
        CurriculumTier.TIER1_SINGLE_CLAUSE: 0.25,
        CurriculumTier.TIER2_MULTI_CRITERIA: 0.40,
        CurriculumTier.TIER3_AMENDED_POLICY: 0.20,
        CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION: 0.15,
    },
    {
        CurriculumTier.TIER1_SINGLE_CLAUSE: 0.15,
        CurriculumTier.TIER2_MULTI_CRITERIA: 0.20,
        CurriculumTier.TIER3_AMENDED_POLICY: 0.35,
        CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION: 0.30,
    },
    {
        CurriculumTier.TIER1_SINGLE_CLAUSE: 0.10,
        CurriculumTier.TIER2_MULTI_CRITERIA: 0.20,
        CurriculumTier.TIER3_AMENDED_POLICY: 0.35,
        CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION: 0.35,
    },
)

UNIFORM_DISTRIBUTION: dict[CurriculumTier, float] = {
    tier: 0.25 for tier in TIER_ORDER
}


class CurriculumConfig(BaseModel):
    """Hyperparameters governing curriculum progression and safety guards."""

    enabled: bool = True
    window_size: int = Field(default=6, ge=2)
    min_steps_per_stage: int = Field(default=6, ge=1)
    format_advance_threshold: float = Field(default=0.86, ge=0.0, le=1.0)
    format_backoff_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    kl_advance_ceiling: float = Field(default=0.35, gt=0.0)
    kl_backoff_threshold: float = Field(default=0.65, gt=0.0)
    max_mean_tokens: float = Field(default=340.0, gt=50.0)
    adaptive_kl_scale_on_backoff: float = Field(default=1.35, ge=1.0)


@dataclass(frozen=True)
class CurriculumState:
    """Observable telemetry snapshot of the curriculum scheduler at a training step."""

    stage: int
    stage_name: str
    tier_weights: dict[str, float]
    rolling_format_compliance: float
    rolling_kl: float
    rolling_mean_tokens: float
    length_hack_alert: bool
    recommended_kl_multiplier: float
    last_transition: str


class MultiDomainCurriculumScheduler:
    """Dynamically adjusts tier sampling probabilities using rolling RLVR stability signals."""

    STAGE_NAMES: tuple[str, ...] = (
        "stage0_schema_foundation",
        "stage1_multi_criteria",
        "stage2_amendments_and_escalation",
        "stage3_full_regulated_mix",
    )

    def __init__(self, config: CurriculumConfig | None = None, seed: int = 42) -> None:
        self.config = config or CurriculumConfig()
        self._rng = random.Random(seed)
        self._stage: int = 0
        self._steps_in_stage: int = 0
        self._format_window: deque[float] = deque(maxlen=self.config.window_size)
        self._kl_window: deque[float] = deque(maxlen=self.config.window_size)
        self._token_window: deque[float] = deque(maxlen=self.config.window_size)
        self._last_transition: str = "init"
        self._kl_multiplier: float = 1.0

    @property
    def stage(self) -> int:
        return self._stage

    def current_weights(self) -> dict[CurriculumTier, float]:
        if not self.config.enabled:
            return dict(UNIFORM_DISTRIBUTION)
        return dict(STAGE_DISTRIBUTIONS[self._stage])

    def update(
        self,
        format_compliance: float,
        kl_divergence: float,
        mean_completion_tokens: float,
    ) -> CurriculumState:
        """Ingest step telemetry and advance/hold/backoff curriculum stage accordingly."""
        self._format_window.append(float(format_compliance))
        self._kl_window.append(float(kl_divergence))
        self._token_window.append(float(mean_completion_tokens))
        self._steps_in_stage += 1

        avg_fmt = sum(self._format_window) / len(self._format_window)
        avg_kl = sum(self._kl_window) / len(self._kl_window)
        avg_tokens = sum(self._token_window) / len(self._token_window)
        length_hack_alert = avg_tokens > self.config.max_mean_tokens

        if not self.config.enabled:
            self._last_transition = "disabled_uniform"
            return self.state()

        # Guard 1: Format collapse or KL explosion triggers immediate backoff & KL penalty boost
        if (
            len(self._format_window) >= max(2, self.config.window_size // 2)
            and (
                avg_fmt < self.config.format_backoff_threshold
                or avg_kl > self.config.kl_backoff_threshold
            )
        ):
            if self._stage > 0:
                self._stage -= 1
                self._steps_in_stage = 0
                self._last_transition = (
                    f"backoff_to_stage{self._stage}(fmt={avg_fmt:.2f},kl={avg_kl:.3f})"
                )
            else:
                self._last_transition = f"hold_stage0_guard(fmt={avg_fmt:.2f},kl={avg_kl:.3f})"
            self._kl_multiplier = min(2.5, self._kl_multiplier * self.config.adaptive_kl_scale_on_backoff)
            return self.state()

        # Guard 2: Length-hacking pauses difficulty advancement until verbosity normalizes
        if length_hack_alert:
            self._last_transition = f"hold_length_guard(tokens={avg_tokens:.1f})"
            return self.state()

        # Smoothly decay KL multiplier back toward 1.0 when stable
        self._kl_multiplier = max(1.0, self._kl_multiplier * 0.92)

        # Progression: advance stage once minimum residency + format/KL gates are met
        if (
            self._stage < len(STAGE_DISTRIBUTIONS) - 1
            and self._steps_in_stage >= self.config.min_steps_per_stage
            and avg_fmt >= self.config.format_advance_threshold
            and avg_kl <= self.config.kl_advance_ceiling
        ):
            self._stage += 1
            self._steps_in_stage = 0
            self._last_transition = f"advance_to_stage{self._stage}"
        else:
            self._last_transition = f"steady_stage{self._stage}"

        return self.state()

    def sample_batch(self, dataset: PolicyDataset, batch_size: int) -> list[PolicyCase]:
        """Sample a batch of PolicyCases according to the current curriculum tier mix."""
        weights_map = self.current_weights()
        available_tiers = [t for t in TIER_ORDER if dataset.by_tier(t)]
        if not available_tiers:
            raise ValueError("PolicyDataset contains no cases.")

        tier_probs = [weights_map.get(t, 0.0) for t in available_tiers]
        if sum(tier_probs) <= 0.0:
            tier_probs = [1.0 / len(available_tiers)] * len(available_tiers)

        batch: list[PolicyCase] = []
        chosen_tiers = self._rng.choices(available_tiers, weights=tier_probs, k=batch_size)
        for tier in chosen_tiers:
            pool = dataset.by_tier(tier)
            batch.append(self._rng.choice(pool))
        return batch

    def state(self) -> CurriculumState:
        avg_fmt = (
            sum(self._format_window) / len(self._format_window) if self._format_window else 0.0
        )
        avg_kl = sum(self._kl_window) / len(self._kl_window) if self._kl_window else 0.0
        avg_tokens = (
            sum(self._token_window) / len(self._token_window) if self._token_window else 0.0
        )
        weights = {t.value: round(w, 4) for t, w in self.current_weights().items()}
        stage_label = (
            self.STAGE_NAMES[self._stage] if self.config.enabled else "uniform_no_curriculum"
        )
        return CurriculumState(
            stage=self._stage if self.config.enabled else -1,
            stage_name=stage_label,
            tier_weights=weights,
            rolling_format_compliance=round(avg_fmt, 4),
            rolling_kl=round(avg_kl, 5),
            rolling_mean_tokens=round(avg_tokens, 2),
            length_hack_alert=avg_tokens > self.config.max_mean_tokens,
            recommended_kl_multiplier=round(self._kl_multiplier, 4),
            last_transition=self._last_transition,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self._stage,
            "steps_in_stage": self._steps_in_stage,
            "format_window": list(self._format_window),
            "kl_window": list(self._kl_window),
            "token_window": list(self._token_window),
            "kl_multiplier": self._kl_multiplier,
            "last_transition": self._last_transition,
        }

    def load_dict(self, payload: dict[str, object]) -> None:
        self._stage = int(payload.get("stage", 0))
        self._steps_in_stage = int(payload.get("steps_in_stage", 0))
        self._format_window = deque(
            [float(x) for x in payload.get("format_window", [])],  # type: ignore[union-attr]
            maxlen=self.config.window_size,
        )
        self._kl_window = deque(
            [float(x) for x in payload.get("kl_window", [])],  # type: ignore[union-attr]
            maxlen=self.config.window_size,
        )
        self._token_window = deque(
            [float(x) for x in payload.get("token_window", [])],  # type: ignore[union-attr]
            maxlen=self.config.window_size,
        )
        self._kl_multiplier = float(payload.get("kl_multiplier", 1.0))
        self._last_transition = str(payload.get("last_transition", "restored"))
