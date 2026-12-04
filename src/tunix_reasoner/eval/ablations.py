"""Reproducible held-out 200-case evaluation, reward ablations, and Pareto SVG generator."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tunix_reasoner.curriculum.scheduler import CurriculumConfig
from tunix_reasoner.data.dataset import PolicyDataset, format_policy_prompt
from tunix_reasoner.data.schema import CurriculumTier, PolicyCase
from tunix_reasoner.eval.providers import (
    GEMMA2_2B_PROFILE,
    FrontierLLMProvider,
    ProviderCostProfile,
)
from tunix_reasoner.rewards.composite import CompositeRewardEngine, estimate_token_count
from tunix_reasoner.rewards.config import RewardConfig
from tunix_reasoner.training.config import CheckpointConfig, TrainingConfig, WandbConfig
from tunix_reasoner.training.grpo_trainer import GRPOTrainer
from tunix_reasoner.training.policy_engine import ContextualPolicySLM


@dataclass(frozen=True)
class EvalMetrics:
    """Comprehensive held-out benchmark metrics on the 200-case policy split."""

    model_key: str
    display_name: str
    category: str
    num_cases: int
    overall_accuracy: float
    tier1_accuracy: float
    tier2_accuracy: float
    tier3_amendment_accuracy: float
    tier4_escalation_accuracy: float
    format_compliance: float
    citation_grounding_score: float
    citation_hallucination_rate: float
    tier4_confident_false_denial_rate: float
    tier4_any_false_denial_rate: float
    mean_brier_error: float
    mean_composite_reward: float
    mean_completion_tokens: float
    latency_ms_per_decision: float
    cost_usd_per_1k_decisions: float
    active_reward_terms: list[str]
    curriculum_enabled: bool


def evaluate_policy_on_cases(
    cases: list[PolicyCase],
    policy: ContextualPolicySLM,
    model_key: str,
    display_name: str,
    category: str,
    cost_profile: ProviderCostProfile = GEMMA2_2B_PROFILE,
    active_reward_terms: list[str] | None = None,
    curriculum_enabled: bool = False,
    eval_seed: int = 202699,
) -> EvalMetrics:
    """Evaluate a ContextualPolicySLM across all held-out cases using the gold RLVR verifier."""
    rng = np.random.default_rng(eval_seed)
    gold_verifier = CompositeRewardEngine(RewardConfig())

    completions: list[str] = []
    prompt_tokens_list: list[int] = []
    latencies: list[float] = []

    for case in cases:
        prompt_tokens_list.append(estimate_token_count(format_policy_prompt(case)))
        comp, _labels = policy.sample_eval_completion(case, rng=rng, temperature=0.85)
        completions.append(comp)
        out_toks = estimate_token_count(comp)
        latencies.append(cost_profile.estimate_latency_ms(out_toks))

    return _aggregate_eval_metrics(
        cases=cases,
        completions=completions,
        prompt_tokens_list=prompt_tokens_list,
        latencies_ms=latencies,
        gold_verifier=gold_verifier,
        model_key=model_key,
        display_name=display_name,
        category=category,
        cost_profile=cost_profile,
        active_reward_terms=active_reward_terms or [],
        curriculum_enabled=curriculum_enabled,
    )


def evaluate_frontier_on_cases(
    cases: list[PolicyCase],
    provider: FrontierLLMProvider,
) -> EvalMetrics:
    """Evaluate the Frontier LLM reference baseline on the held-out 200-case split."""
    gold_verifier = CompositeRewardEngine(RewardConfig())
    completions: list[str] = []
    prompt_tokens_list: list[int] = []
    latencies: list[float] = []

    for case in cases:
        comp, lat_ms, prompt_toks = provider.generate(case)
        completions.append(comp)
        prompt_tokens_list.append(prompt_toks)
        latencies.append(lat_ms)

    return _aggregate_eval_metrics(
        cases=cases,
        completions=completions,
        prompt_tokens_list=prompt_tokens_list,
        latencies_ms=latencies,
        gold_verifier=gold_verifier,
        model_key="frontier_llm_reference",
        display_name="Frontier LLM Reference (Sonnet-4 / GPT-4o class)",
        category="frontier_reference",
        cost_profile=provider.cost_profile,
        active_reward_terms=["prompted_frontier_baseline"],
        curriculum_enabled=False,
    )


def _aggregate_eval_metrics(
    cases: list[PolicyCase],
    completions: list[str],
    prompt_tokens_list: list[int],
    latencies_ms: list[float],
    gold_verifier: CompositeRewardEngine,
    model_key: str,
    display_name: str,
    category: str,
    cost_profile: ProviderCostProfile,
    active_reward_terms: list[str],
    curriculum_enabled: bool,
) -> EvalMetrics:
    breakdowns = gold_verifier.score_batch(cases, completions)
    n = len(cases)

    tier_hits: dict[CurriculumTier, list[float]] = {t: [] for t in CurriculumTier}
    tier4_conf_fd: list[float] = []
    tier4_any_fd: list[float] = []

    for case, b in zip(cases, breakdowns, strict=True):
        tier_hits[case.tier].append(1.0 if b.decision_correct else 0.0)
        if case.missing_evidence_flag:
            tier4_conf_fd.append(1.0 if b.is_confident_false_denial else 0.0)
            tier4_any_fd.append(1.0 if b.is_false_denial_on_missing else 0.0)

    mean_in_toks = float(np.mean(prompt_tokens_list))
    mean_out_toks = float(np.mean([b.completion_tokens for b in breakdowns]))
    cost_1k = cost_profile.estimate_cost_per_1k(mean_in_toks, mean_out_toks)
    mean_lat = float(np.mean(latencies_ms))

    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    return EvalMetrics(
        model_key=model_key,
        display_name=display_name,
        category=category,
        num_cases=n,
        overall_accuracy=_mean([1.0 if b.decision_correct else 0.0 for b in breakdowns]),
        tier1_accuracy=_mean(tier_hits[CurriculumTier.TIER1_SINGLE_CLAUSE]),
        tier2_accuracy=_mean(tier_hits[CurriculumTier.TIER2_MULTI_CRITERIA]),
        tier3_amendment_accuracy=_mean(tier_hits[CurriculumTier.TIER3_AMENDED_POLICY]),
        tier4_escalation_accuracy=_mean(tier_hits[CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION]),
        format_compliance=_mean([1.0 if b.format_valid else 0.0 for b in breakdowns]),
        citation_grounding_score=_mean([b.citation_score for b in breakdowns]),
        citation_hallucination_rate=_mean(
            [1.0 if len(b.hallucinated_clauses) > 0 else 0.0 for b in breakdowns]
        ),
        tier4_confident_false_denial_rate=_mean(tier4_conf_fd),
        tier4_any_false_denial_rate=_mean(tier4_any_fd),
        mean_brier_error=_mean([b.brier_error for b in breakdowns]),
        mean_composite_reward=_mean([b.total_reward for b in breakdowns]),
        mean_completion_tokens=round(mean_out_toks, 1),
        latency_ms_per_decision=round(mean_lat, 2),
        cost_usd_per_1k_decisions=cost_1k,
        active_reward_terms=active_reward_terms,
        curriculum_enabled=curriculum_enabled,
    )


def run_full_benchmark_suite(
    train_dataset: PolicyDataset,
    eval_dataset: PolicyDataset,
    base_config: TrainingConfig,
    reports_dir: str | Path = "reports",
    checkpoint_root: str | Path = "checkpoints",
    use_live_frontier: bool = False,
) -> dict[str, Any]:
    """Train Full RLVR + reward/curriculum ablations and benchmark all systems on 200 eval cases."""
    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(checkpoint_root)

    # 1. Base untuned Gemma 2 2B SLM baseline
    base_policy = ContextualPolicySLM(model_id=base_config.model.model_id)
    base_metrics = evaluate_policy_on_cases(
        cases=eval_dataset.cases,
        policy=base_policy,
        model_key="base_gemma2_2b",
        display_name="Base Gemma 2 2B (Un-tuned)",
        category="base_slm",
        cost_profile=GEMMA2_2B_PROFILE,
        active_reward_terms=[],
        curriculum_enabled=False,
    )

    # 2. Full RLVR Gemma 2 2B (all 4 programmatic rewards + length guard + curriculum)
    full_cfg = base_config.model_copy(deep=True)
    full_cfg.experiment_name = "rlvr_gemma2_2b_full"
    full_cfg.checkpoint = CheckpointConfig(
        checkpoint_dir=str(ckpt_root / "gemma2_2b_rlvr_full"),
        save_interval=max(10, full_cfg.grpo.num_steps // 3),
        max_to_keep=3,
    )
    full_cfg.wandb = WandbConfig(
        enabled=False,
        run_name="gemma2-2b-rlvr-full",
        telemetry_jsonl_path=str(rep_dir / "training_telemetry.jsonl"),
        curves_svg_path=str(rep_dir / "training_curves.svg"),
    )
    full_res = GRPOTrainer(full_cfg).train(train_dataset, export_svg=True)
    full_metrics = evaluate_policy_on_cases(
        cases=eval_dataset.cases,
        policy=full_res.policy,
        model_key="rlvr_gemma2_2b_full",
        display_name="RLVR Gemma 2 2B (Full Composite + Curriculum)",
        category="rlvr_full",
        cost_profile=GEMMA2_2B_PROFILE,
        active_reward_terms=full_cfg.reward.active_terms(),
        curriculum_enabled=full_cfg.curriculum.enabled,
    )

    # 3. Ablation A: No Calibration Penalty (tests healthcare safety asymmetric penalty)
    no_cal_cfg = base_config.model_copy(deep=True)
    no_cal_cfg.experiment_name = "ablation_no_calibration"
    no_cal_cfg.reward = RewardConfig(
        enable_format_reward=True,
        enable_citation_reward=True,
        enable_adjudication_reward=True,
        enable_calibration_reward=False,
        enable_length_guard=True,
    )
    no_cal_cfg.checkpoint = CheckpointConfig(
        checkpoint_dir=str(ckpt_root / "ablation_no_calibration"),
        save_interval=no_cal_cfg.grpo.num_steps,
        max_to_keep=1,
    )
    no_cal_cfg.wandb = WandbConfig(
        enabled=False,
        run_name="ablation-no-calibration",
        telemetry_jsonl_path=str(rep_dir / "telemetry_ablation_no_cal.jsonl"),
        curves_svg_path=str(rep_dir / "curves_ablation_no_cal.svg"),
    )
    no_cal_res = GRPOTrainer(no_cal_cfg).train(train_dataset, export_svg=False)
    no_cal_metrics = evaluate_policy_on_cases(
        cases=eval_dataset.cases,
        policy=no_cal_res.policy,
        model_key="ablation_no_calibration",
        display_name="Ablation: RLVR w/o Calibration Penalty",
        category="ablation",
        cost_profile=GEMMA2_2B_PROFILE,
        active_reward_terms=no_cal_cfg.reward.active_terms(),
        curriculum_enabled=no_cal_cfg.curriculum.enabled,
    )

    # 4. Ablation B: Outcome-Only RLVR (adjudication accuracy only — no format/citation/calibration/length)
    outcome_cfg = base_config.model_copy(deep=True)
    outcome_cfg.experiment_name = "ablation_outcome_only"
    outcome_cfg.reward = RewardConfig(
        enable_format_reward=False,
        enable_citation_reward=False,
        enable_adjudication_reward=True,
        enable_calibration_reward=False,
        enable_length_guard=False,
    )
    outcome_cfg.checkpoint = CheckpointConfig(
        checkpoint_dir=str(ckpt_root / "ablation_outcome_only"),
        save_interval=outcome_cfg.grpo.num_steps,
        max_to_keep=1,
    )
    outcome_cfg.wandb = WandbConfig(
        enabled=False,
        run_name="ablation-outcome-only",
        telemetry_jsonl_path=str(rep_dir / "telemetry_ablation_outcome.jsonl"),
        curves_svg_path=str(rep_dir / "curves_ablation_outcome.svg"),
    )
    outcome_res = GRPOTrainer(outcome_cfg).train(train_dataset, export_svg=False)
    outcome_metrics = evaluate_policy_on_cases(
        cases=eval_dataset.cases,
        policy=outcome_res.policy,
        model_key="ablation_outcome_only",
        display_name="Ablation: Outcome-Only RLVR",
        category="ablation",
        cost_profile=GEMMA2_2B_PROFILE,
        active_reward_terms=outcome_cfg.reward.active_terms(),
        curriculum_enabled=outcome_cfg.curriculum.enabled,
    )

    # 5. Ablation C: No Curriculum Scheduler (uniform hard+easy mix from step 0)
    no_curr_cfg = base_config.model_copy(deep=True)
    no_curr_cfg.experiment_name = "ablation_no_curriculum"
    no_curr_cfg.curriculum = CurriculumConfig(enabled=False)
    no_curr_cfg.checkpoint = CheckpointConfig(
        checkpoint_dir=str(ckpt_root / "ablation_no_curriculum"),
        save_interval=no_curr_cfg.grpo.num_steps,
        max_to_keep=1,
    )
    no_curr_cfg.wandb = WandbConfig(
        enabled=False,
        run_name="ablation-no-curriculum",
        telemetry_jsonl_path=str(rep_dir / "telemetry_ablation_no_curr.jsonl"),
        curves_svg_path=str(rep_dir / "curves_ablation_no_curr.svg"),
    )
    no_curr_res = GRPOTrainer(no_curr_cfg).train(train_dataset, export_svg=False)
    no_curr_metrics = evaluate_policy_on_cases(
        cases=eval_dataset.cases,
        policy=no_curr_res.policy,
        model_key="ablation_no_curriculum",
        display_name="Ablation: RLVR w/o Curriculum",
        category="ablation",
        cost_profile=GEMMA2_2B_PROFILE,
        active_reward_terms=no_curr_cfg.reward.active_terms(),
        curriculum_enabled=False,
    )

    # 6. Frontier LLM Reference Baseline
    frontier_provider = FrontierLLMProvider(use_live_if_configured=use_live_frontier)
    frontier_metrics = evaluate_frontier_on_cases(eval_dataset.cases, frontier_provider)

    all_models = [
        base_metrics,
        full_metrics,
        no_cal_metrics,
        outcome_metrics,
        no_curr_metrics,
        frontier_metrics,
    ]

    pareto_svg = export_pareto_svg(
        all_models,
        output_path=rep_dir / "cost_latency_pareto.svg",
    )

    eval_summary = {
        "eval_split_size": len(eval_dataset),
        "train_split_size": len(train_dataset),
        "dataset_summary": eval_dataset.summary(),
        "training_steps": full_cfg.grpo.num_steps,
        "group_size": full_cfg.grpo.group_size,
        "frontier_live_api": frontier_provider.is_live,
        "artifacts": {
            "training_curves_svg": str(full_res.curves_svg_path or ""),
            "cost_latency_pareto_svg": str(pareto_svg),
            "telemetry_jsonl": str(rep_dir / "training_telemetry.jsonl"),
        },
        "models": [asdict(m) for m in all_models],
        "headline_gains": {
            "accuracy_gain_vs_base_pp": round(
                (full_metrics.overall_accuracy - base_metrics.overall_accuracy) * 100.0, 2
            ),
            "tier3_amendment_gain_pp": round(
                (full_metrics.tier3_amendment_accuracy - base_metrics.tier3_amendment_accuracy) * 100.0, 2
            ),
            "tier4_false_denial_reduction_pp": round(
                (
                    base_metrics.tier4_confident_false_denial_rate
                    - full_metrics.tier4_confident_false_denial_rate
                )
                * 100.0,
                2,
            ),
            "cost_reduction_vs_frontier_x": round(
                frontier_metrics.cost_usd_per_1k_decisions
                / max(1e-6, full_metrics.cost_usd_per_1k_decisions),
                1,
            ),
            "latency_speedup_vs_frontier_x": round(
                frontier_metrics.latency_ms_per_decision
                / max(1e-6, full_metrics.latency_ms_per_decision),
                1,
            ),
        },
    }

    ablation_table = {
        "eval_split_size": len(eval_dataset),
        "baseline_key": "rlvr_gemma2_2b_full",
        "rows": [
            {
                "model_key": m.model_key,
                "display_name": m.display_name,
                "overall_accuracy_pct": round(m.overall_accuracy * 100.0, 2),
                "delta_vs_full_acc_pp": round(
                    (m.overall_accuracy - full_metrics.overall_accuracy) * 100.0, 2
                ),
                "format_compliance_pct": round(m.format_compliance * 100.0, 2),
                "citation_score": m.citation_grounding_score,
                "hallucination_rate_pct": round(m.citation_hallucination_rate * 100.0, 2),
                "tier3_amendment_acc_pct": round(m.tier3_amendment_accuracy * 100.0, 2),
                "tier4_escalation_acc_pct": round(m.tier4_escalation_accuracy * 100.0, 2),
                "tier4_confident_false_denial_pct": round(
                    m.tier4_confident_false_denial_rate * 100.0, 2
                ),
                "mean_brier_error": m.mean_brier_error,
                "mean_composite_reward": m.mean_composite_reward,
                "mean_tokens": m.mean_completion_tokens,
                "latency_ms": m.latency_ms_per_decision,
                "cost_usd_per_1k": m.cost_usd_per_1k_decisions,
            }
            for m in all_models
        ],
    }

    (rep_dir / "eval_summary.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )
    (rep_dir / "ablation_table.json").write_text(
        json.dumps(ablation_table, indent=2), encoding="utf-8"
    )
    return eval_summary


def export_pareto_svg(
    models: list[EvalMetrics],
    output_path: str | Path,
) -> Path:
    """Render 2-panel Cost/Accuracy & Latency/Safety Pareto frontier vector SVG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    width, height = 1080, 480
    palette = {
        "base_gemma2_2b": ("#94a3b8", "Base 2B"),
        "rlvr_gemma2_2b_full": ("#22c55e", "RLVR 2B (Full)"),
        "ablation_no_calibration": ("#f59e0b", "No-Calib"),
        "ablation_outcome_only": ("#ef4444", "Outcome-Only"),
        "ablation_no_curriculum": ("#a78bfa", "No-Curric"),
        "frontier_llm_reference": ("#38bdf8", "Frontier LLM"),
    }

    # Left panel: Log10 Cost ($/1k) vs Overall Accuracy (%)
    lx0, ly0, pw, ph = 24.0, 62.0, 506.0, 386.0
    rx0, ry0 = 550.0, 62.0
    pad_l, pad_r, pad_t, pad_b = 58.0, 28.0, 38.0, 48.0
    gw, gh = pw - pad_l - pad_r, ph - pad_t - pad_b

    log_costs = [math.log10(max(0.01, m.cost_usd_per_1k_decisions)) for m in models]
    c_min, c_max = min(log_costs) - 0.25, max(log_costs) + 0.25
    acc_min, acc_max = 45.0, 102.0

    log_lats = [math.log10(max(10.0, m.latency_ms_per_decision)) for m in models]
    l_min, l_max = min(log_lats) - 0.15, max(log_lats) + 0.15
    safe_min, safe_max = 45.0, 102.0  # Safety score = 100 - confident_false_denial_pct

    def build_panel(
        x0: float,
        y0: float,
        title: str,
        x_label: str,
        y_label: str,
        x_ticks: list[tuple[float, str]],
        y_ticks: list[float],
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        points: list[tuple[EvalMetrics, float, float]],
    ) -> str:
        gx0, gy0 = x0 + pad_l, y0 + pad_t
        xmin, xmax = x_bounds
        ymin, ymax = y_bounds

        def sx(v: float) -> float:
            return gx0 + ((v - xmin) / max(1e-6, xmax - xmin)) * gw

        def sy(v: float) -> float:
            clamped = max(ymin, min(ymax, v))
            return gy0 + gh - ((clamped - ymin) / max(1e-6, ymax - ymin)) * gh

        parts: list[str] = [
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>',
            f'<text x="{x0 + 16:.1f}" y="{y0 + 24:.1f}" fill="#f8fafc" font-size="13" font-weight="600" font-family="Inter, system-ui, sans-serif">{title}</text>',
        ]
        for yv in y_ticks:
            yy = sy(yv)
            parts.append(
                f'<line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx0 + gw:.1f}" y2="{yy:.1f}" stroke="#1e293b" stroke-dasharray="3,3" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{gx0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="monospace">{yv:.0f}%</text>'
            )
        for xv, xlbl in x_ticks:
            if xmin <= xv <= xmax:
                xx = sx(xv)
                parts.append(
                    f'<line x1="{xx:.1f}" y1="{gy0:.1f}" x2="{xx:.1f}" y2="{gy0 + gh:.1f}" stroke="#1e293b" stroke-dasharray="3,3" stroke-width="1"/>'
                )
                parts.append(
                    f'<text x="{xx:.1f}" y="{gy0 + gh + 16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="monospace">{xlbl}</text>'
                )
        parts.append(
            f'<text x="{gx0 + gw / 2:.1f}" y="{gy0 + gh + 36:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-family="Inter, system-ui, sans-serif">{x_label}</text>'
        )
        parts.append(
            f'<text x="{x0 + 16:.1f}" y="{gy0 + gh / 2:.1f}" transform="rotate(-90 {x0 + 16:.1f},{gy0 + gh / 2:.1f})" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-family="Inter, system-ui, sans-serif">{y_label}</text>'
        )

        # Draw Pareto frontier connecting best-in-cost/latency non-dominated points
        sorted_pts = sorted(points, key=lambda item: item[1])
        frontier: list[tuple[float, float]] = []
        best_y = -1e9
        for _m, xv, yv in sorted_pts:
            if yv > best_y:
                frontier.append((xv, yv))
                best_y = yv
        if len(frontier) >= 2:
            f_str = " ".join(f"{sx(xv):.1f},{sy(yv):.1f}" for xv, yv in frontier)
            parts.append(
                f'<polyline fill="none" stroke="#22c55e" stroke-opacity="0.45" stroke-dasharray="6,4" stroke-width="2" points="{f_str}"/>'
            )

        # Scatter points with non-overlapping label offsets
        for idx, (m, xv, yv) in enumerate(points):
            color, short = palette.get(m.model_key, ("#e2e8f0", m.model_key))
            cx, cy = sx(xv), sy(yv)
            radius = 8.5 if m.model_key == "rlvr_gemma2_2b_full" else 6.5
            stroke = "#ffffff" if m.model_key == "rlvr_gemma2_2b_full" else "#0f172a"
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="{color}" stroke="{stroke}" stroke-width="1.8"/>'
            )
            anchor = "end" if cx > gx0 + gw * 0.72 else "start"
            dx = -11.0 if anchor == "end" else 11.0
            dy = -9.0 if (idx % 2 == 0) else 14.0
            if m.model_key == "rlvr_gemma2_2b_full":
                dy = -12.0
            parts.append(
                f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" fill="{color}" font-size="10.5" font-weight="600" font-family="Inter, system-ui, sans-serif">{short} ({yv:.1f}%)</text>'
            )

        return "\n".join(parts)

    cost_points = [
        (m, math.log10(max(0.01, m.cost_usd_per_1k_decisions)), m.overall_accuracy * 100.0)
        for m in models
    ]
    lat_points = [
        (
            m,
            math.log10(max(10.0, m.latency_ms_per_decision)),
            (1.0 - m.tier4_confident_false_denial_rate) * 100.0,
        )
        for m in models
    ]

    left_panel = build_panel(
        lx0,
        ly0,
        "1. Cost vs. Policy Adjudication Accuracy (200 Held-Out Cases)",
        "Inference Cost — USD per 1,000 Decisions (log scale)",
        "Overall Accuracy (%)",
        [
            (math.log10(0.05), "$0.05"),
            (math.log10(0.10), "$0.10"),
            (math.log10(0.50), "$0.50"),
            (math.log10(1.00), "$1.00"),
            (math.log10(5.00), "$5.00"),
        ],
        [50.0, 65.0, 80.0, 95.0],
        (c_min, c_max),
        (acc_min, acc_max),
        cost_points,
    )
    right_panel = build_panel(
        rx0,
        ry0,
        "2. Latency vs. Missing-Evidence Safety (100% - Confident False-Denial)",
        "End-to-End Decision Latency — ms / decision (log scale)",
        "Tier 4 Safety Rate (%)",
        [
            (math.log10(30.0), "30ms"),
            (math.log10(50.0), "50ms"),
            (math.log10(100.0), "100ms"),
            (math.log10(300.0), "300ms"),
            (math.log10(800.0), "800ms"),
        ],
        [50.0, 65.0, 80.0, 95.0, 100.0],
        (l_min, l_max),
        (safe_min, safe_max),
        lat_points,
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="{width}" height="{height}" fill="#020617"/>
  <text x="28" y="34" fill="#f8fafc" font-size="18" font-weight="700" font-family="Inter, system-ui, sans-serif">Policy-Reasoning SLM Pareto Frontier — Accuracy, Safety, Latency &amp; Unit Cost</text>
  <text x="1052" y="34" text-anchor="end" fill="#94a3b8" font-size="11" font-family="monospace">Held-Out Synthetic Clinical Policy Split (N = 200 cases, 4 curriculum tiers)</text>
  {left_panel}
  {right_panel}
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out
