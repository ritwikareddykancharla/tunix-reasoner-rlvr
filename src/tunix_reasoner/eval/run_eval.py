"""CLI entrypoint for reproducible 200-case evaluation & reward ablation benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from tunix_reasoner.data.dataset import PolicyDataset
from tunix_reasoner.data.generator import generate_datasets
from tunix_reasoner.eval.ablations import run_full_benchmark_suite
from tunix_reasoner.training.config import TrainingConfig


def _format_markdown_table(summary: dict[str, object]) -> str:
    models = summary["models"]
    assert isinstance(models, list)
    header = (
        "| Model / Configuration | Acc (%) | Tier3 Amend (%) | Tier4 Esc (%) | "
        "Format (%) | Cit Score | False-Deny (%) | Brier | Reward | Lat (ms) | $/1k |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for m in models:
        lines.append(
            f"| {m['display_name']} "
            f"| {m['overall_accuracy']*100:.1f} "
            f"| {m['tier3_amendment_accuracy']*100:.1f} "
            f"| {m['tier4_escalation_accuracy']*100:.1f} "
            f"| {m['format_compliance']*100:.1f} "
            f"| {m['citation_grounding_score']:+.3f} "
            f"| {m['tier4_confident_false_denial_rate']*100:.1f} "
            f"| {m['mean_brier_error']:.3f} "
            f"| {m['mean_composite_reward']:+.3f} "
            f"| {m['latency_ms_per_decision']:.1f} "
            f"| ${m['cost_usd_per_1k_decisions']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible 200-case evaluation & reward ablation benchmark."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gemma2_2b_grpo.yaml",
        help="Path to base GRPO YAML configuration.",
    )
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--checkpoint-root", type=str, default="checkpoints")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional override for GRPO training steps.",
    )
    parser.add_argument(
        "--live-frontier",
        action="store_true",
        help="Use live Anthropic/OpenAI/Gemini API for Frontier reference when keys are set.",
    )
    args = parser.parse_args()

    cfg = TrainingConfig.from_yaml(args.config)
    if args.steps is not None:
        cfg.grpo.num_steps = args.steps

    train_path = Path(cfg.train_data_path)
    eval_path = Path(cfg.eval_data_path)
    if not train_path.exists() or not eval_path.exists():
        generate_datasets(output_dir=train_path.parent)

    train_ds = PolicyDataset.from_jsonl(train_path)
    eval_ds = PolicyDataset.from_jsonl(eval_path)

    summary = run_full_benchmark_suite(
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        base_config=cfg,
        reports_dir=args.reports_dir,
        checkpoint_root=args.checkpoint_root,
        use_live_frontier=args.live_frontier,
    )

    print("\n=== Held-Out 200-Case Synthetic Clinical Policy Criteria Benchmark ===")
    print(_format_markdown_table(summary))
    gains = summary["headline_gains"]
    print(
        f"\nHeadline RLVR Gains vs Base Gemma 2B: "
        f"+{gains['accuracy_gain_vs_base_pp']:.1f} pp accuracy, "
        f"+{gains['tier3_amendment_gain_pp']:.1f} pp Tier-3 amendment accuracy, "
        f"-{gains['tier4_false_denial_reduction_pp']:.1f} pp confident false-denials."
    )
    print(
        f"Economics vs Frontier LLM: "
        f"{gains['cost_reduction_vs_frontier_x']:.1f}x lower unit cost, "
        f"{gains['latency_speedup_vs_frontier_x']:.1f}x lower latency."
    )
    print(f"Reports saved to: {Path(args.reports_dir).resolve()}")


if __name__ == "__main__":
    main()
