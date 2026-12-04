"""Tests for GRPO advantage math, KL regularization, CPU micro-training, and checkpointing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tunix_reasoner.data import PolicyDataset
from tunix_reasoner.data.generator import generate_split
from tunix_reasoner.rewards import CompositeRewardEngine
from tunix_reasoner.training import (
    CheckpointConfig,
    ContextualPolicySLM,
    GRPOConfig,
    GRPOTrainer,
    OrbaxCheckpointAdapter,
    TrainingConfig,
    TunixJaxGRPOBackend,
    WandbConfig,
    compute_group_relative_advantages,
    compute_kl_divergence_k3,
)


def test_group_relative_advantage_math() -> None:
    rewards = np.array([1.0, 0.5, -0.5, -1.0])
    adv = compute_group_relative_advantages(rewards, eps=1e-8)
    assert abs(float(np.mean(adv))) < 1e-7
    assert abs(float(np.std(adv)) - 1.0) < 1e-6
    assert adv[0] > adv[1] > adv[2] > adv[3]

    # Constant group rewards produce exact zeros (no division-by-zero NaNs)
    const_adv = compute_group_relative_advantages([0.5, 0.5, 0.5, 0.5])
    assert np.allclose(const_adv, 0.0)


def test_kl_divergence_k3_estimator_properties() -> None:
    lp = np.array([-1.2, -0.5, -2.1])
    assert np.allclose(compute_kl_divergence_k3(lp, lp), 0.0)

    ref_lp = np.array([-1.5, -0.2, -1.8])
    kl = compute_kl_divergence_k3(lp, ref_lp)
    assert np.all(kl >= 0.0)
    assert np.any(kl > 0.0)


def test_checkpoint_save_restore_and_pruning(tmp_path: Path) -> None:
    ckpt_cfg = CheckpointConfig(
        checkpoint_dir=str(tmp_path / "ckpts"),
        save_interval=5,
        max_to_keep=2,
        use_orbax_if_available=False,
    )
    adapter = OrbaxCheckpointAdapter(ckpt_cfg)
    policy = ContextualPolicySLM()

    for step in (5, 10, 15):
        policy.weights["schema_mode"][0, 0] += 0.25
        adapter.save(
            step=step,
            weights=policy.weights,
            optimizer_state=policy.optimizer_state(),
            curriculum_state={"stage": step // 5},
            metrics={"reward_mean": step * 0.05},
        )

    assert adapter.all_steps() == [10, 15]
    assert adapter.latest_step() == 15

    restored_w, restored_opt, meta = adapter.restore()
    assert meta.step == 15
    assert meta.curriculum_state["stage"] == 3
    assert np.allclose(restored_w["schema_mode"], policy.weights["schema_mode"])
    assert restored_opt["opt_step"] == policy.opt_step


def test_cpu_grpo_training_loop_converges_and_exports_artifacts(tmp_path: Path) -> None:
    train_ds = PolicyDataset(generate_split("train", 80, seed=55))
    cfg = TrainingConfig(
        experiment_name="pytest_grpo_smoke",
        mode="cpu-sim",
        grpo=GRPOConfig(num_steps=20, batch_size=6, group_size=6, learning_rate=0.16, seed=99),
        checkpoint=CheckpointConfig(
            checkpoint_dir=str(tmp_path / "ckpts"),
            save_interval=10,
            max_to_keep=2,
        ),
        wandb=WandbConfig(
            enabled=False,
            run_name="pytest-smoke",
            telemetry_jsonl_path=str(tmp_path / "telemetry.jsonl"),
            curves_svg_path=str(tmp_path / "curves.svg"),
        ),
    )

    trainer = GRPOTrainer(cfg)
    res = trainer.train(train_ds, export_svg=True)

    assert len(res.history) == 20
    early_reward = float(np.mean([m.reward_mean for m in res.history[:4]]))
    late_reward = float(np.mean([m.reward_mean for m in res.history[-4:]]))
    assert late_reward > early_reward

    assert res.final_checkpoint_path is not None
    assert res.curves_svg_path is not None and res.curves_svg_path.exists()
    assert "<svg" in res.curves_svg_path.read_text(encoding="utf-8")
    assert (tmp_path / "telemetry.jsonl").exists()


def test_tunix_jax_backend_reward_bridge_and_graceful_tpu_hint() -> None:
    cases = generate_split("eval", 8, seed=77)
    cfg = TrainingConfig(mode="tunix-jax")
    backend = TunixJaxGRPOBackend(cfg, CompositeRewardEngine(cfg.reward))
    reward_fns = backend.build_tunix_reward_fns({c.case_id: c for c in cases})
    assert len(reward_fns) == 1

    scores = reward_fns[0](
        [f"CASE_ID: {cases[0].case_id}\nPROMPT"],
        ["not valid json"],
    )
    assert len(scores) == 1 and scores[0] < 0.0

    # On CPU laptops without google-tunix/jax installed, running tunix-jax raises clear guidance
    try:
        import tunix  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="uv sync --extra tpu"):
            backend.run(PolicyDataset(cases))
