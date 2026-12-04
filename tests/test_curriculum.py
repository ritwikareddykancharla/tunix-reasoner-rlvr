"""Tests for multi-domain curriculum scheduler pacing, KL backoff, and length-hack guard."""

from __future__ import annotations

from tunix_reasoner.curriculum import CurriculumConfig, MultiDomainCurriculumScheduler
from tunix_reasoner.data import CurriculumTier, PolicyDataset
from tunix_reasoner.data.generator import generate_split


def test_curriculum_advances_when_format_and_kl_healthy() -> None:
    cfg = CurriculumConfig(
        enabled=True,
        window_size=4,
        min_steps_per_stage=3,
        format_advance_threshold=0.85,
        kl_advance_ceiling=0.14,
        max_mean_tokens=340.0,
    )
    sched = MultiDomainCurriculumScheduler(cfg, seed=7)
    assert sched.stage == 0

    for _ in range(3):
        st = sched.update(format_compliance=0.92, kl_divergence=0.05, mean_completion_tokens=210.0)
    assert st.stage == 1
    assert st.last_transition == "advance_to_stage1"

    for _ in range(3):
        st = sched.update(format_compliance=0.95, kl_divergence=0.06, mean_completion_tokens=220.0)
    assert st.stage == 2


def test_curriculum_backoff_on_format_collapse_and_kl_spike() -> None:
    cfg = CurriculumConfig(
        enabled=True,
        window_size=4,
        min_steps_per_stage=2,
        format_advance_threshold=0.85,
        format_backoff_threshold=0.70,
        kl_advance_ceiling=0.14,
        kl_backoff_threshold=0.22,
    )
    sched = MultiDomainCurriculumScheduler(cfg, seed=7)
    # Advance to stage 1
    for _ in range(2):
        sched.update(format_compliance=0.95, kl_divergence=0.04, mean_completion_tokens=200.0)
    assert sched.stage == 1

    # Simulate KL spike -> triggers backoff to stage 0 & elevates KL beta multiplier
    for _ in range(3):
        st = sched.update(format_compliance=0.90, kl_divergence=0.35, mean_completion_tokens=210.0)
    assert st.stage == 0
    assert st.recommended_kl_multiplier > 1.0


def test_curriculum_length_hacking_guard_pauses_advancement() -> None:
    cfg = CurriculumConfig(
        enabled=True,
        window_size=4,
        min_steps_per_stage=2,
        max_mean_tokens=300.0,
    )
    sched = MultiDomainCurriculumScheduler(cfg, seed=9)
    for _ in range(5):
        st = sched.update(format_compliance=0.98, kl_divergence=0.03, mean_completion_tokens=450.0)
    assert st.length_hack_alert is True
    assert st.stage == 0
    assert "hold_length_guard" in st.last_transition


def test_disabled_curriculum_samples_uniformly_and_state_roundtrips() -> None:
    ds = PolicyDataset(generate_split("train", 80, seed=101))
    sched_off = MultiDomainCurriculumScheduler(CurriculumConfig(enabled=False), seed=5)
    weights = sched_off.current_weights()
    assert all(abs(w - 0.25) < 1e-9 for w in weights.values())
    batch = sched_off.sample_batch(ds, batch_size=16)
    assert len(batch) == 16

    # State dict roundtrip on active scheduler
    sched_on = MultiDomainCurriculumScheduler(CurriculumConfig(enabled=True, min_steps_per_stage=2))
    sched_on.update(0.92, 0.04, 210.0)
    sched_on.update(0.94, 0.05, 215.0)
    saved = sched_on.to_dict()

    restored = MultiDomainCurriculumScheduler(CurriculumConfig(enabled=True, min_steps_per_stage=2))
    restored.load_dict(saved)
    assert restored.stage == sched_on.stage
    assert restored.current_weights()[CurriculumTier.TIER2_MULTI_CRITERIA] == sched_on.current_weights()[
        CurriculumTier.TIER2_MULTI_CRITERIA
    ]
