"""Tests for YAML configs and the 200-case evaluation + reward ablation harness."""

from __future__ import annotations

import json
from pathlib import Path

from tunix_reasoner.data import PolicyDataset
from tunix_reasoner.data.generator import generate_split
from tunix_reasoner.eval import run_full_benchmark_suite
from tunix_reasoner.training import TrainingConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_yaml_configs_validate_cleanly() -> None:
    cfg_dir = REPO_ROOT / "configs"
    for name in ("gemma2_2b_grpo.yaml", "gemma3_1b_grpo.yaml", "ablation_no_calibration.yaml"):
        cfg = TrainingConfig.from_yaml(cfg_dir / name)
        assert cfg.grpo.group_size >= 2
        if name == "ablation_no_calibration.yaml":
            assert cfg.reward.enable_calibration_reward is False
        else:
            assert cfg.reward.enable_calibration_reward is True


def test_200_case_eval_and_ablation_suite(tmp_path: Path) -> None:
    train_ds = PolicyDataset(generate_split("train", 200, seed=202601))
    eval_ds = PolicyDataset(generate_split("eval", 200, seed=202699))

    cfg = TrainingConfig.from_yaml(REPO_ROOT / "configs" / "gemma2_2b_grpo.yaml")
    cfg.grpo.num_steps = 36

    summary = run_full_benchmark_suite(
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        base_config=cfg,
        reports_dir=tmp_path / "reports",
        checkpoint_root=tmp_path / "checkpoints",
        use_live_frontier=False,
    )

    assert summary["eval_split_size"] == 200
    by_key = {m["model_key"]: m for m in summary["models"]}
    assert set(by_key.keys()) == {
        "base_gemma2_2b",
        "rlvr_gemma2_2b_full",
        "ablation_no_calibration",
        "ablation_outcome_only",
        "ablation_no_curriculum",
        "frontier_llm_reference",
    }

    base = by_key["base_gemma2_2b"]
    full = by_key["rlvr_gemma2_2b_full"]
    frontier = by_key["frontier_llm_reference"]

    # RLVR must substantially outperform un-tuned Base Gemma 2B on accuracy & safety
    assert full["overall_accuracy"] > base["overall_accuracy"] + 0.15
    assert full["tier4_confident_false_denial_rate"] < base["tier4_confident_false_denial_rate"]
    # Self-hosted RLVR SLM must be >10x cheaper & >10x faster than Frontier LLM
    assert frontier["cost_usd_per_1k_decisions"] > full["cost_usd_per_1k_decisions"] * 10.0
    assert frontier["latency_ms_per_decision"] > full["latency_ms_per_decision"] * 10.0

    # Artifacts exist and are valid JSON / SVG
    for fname in ("eval_summary.json", "ablation_table.json"):
        parsed = json.loads((tmp_path / "reports" / fname).read_text(encoding="utf-8"))
        assert parsed["eval_split_size"] == 200

    for svg_name in ("training_curves.svg", "cost_latency_pareto.svg"):
        svg_text = (tmp_path / "reports" / svg_name).read_text(encoding="utf-8")
        assert "<svg" in svg_text and "</svg>" in svg_text
