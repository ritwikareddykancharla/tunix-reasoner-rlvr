"""Weights & Biases step-level logger with offline JSONL telemetry & SVG curve exporter."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tunix_reasoner.training.config import WandbConfig

try:
    import wandb  # type: ignore[import-not-found]

    _WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    _WANDB_AVAILABLE = False


@dataclass(frozen=True)
class StepMetrics:
    """Step-level RLVR optimization telemetry record."""

    step: int
    reward_mean: float
    reward_std: float
    format_compliance: float
    citation_score_mean: float
    adjudication_accuracy: float
    calibration_score_mean: float
    false_denial_rate: float
    kl_divergence: float
    effective_kl_beta: float
    mean_completion_tokens: float
    curriculum_stage: int
    curriculum_stage_name: str
    grad_norm: float
    surrogate_loss: float


class TelemetryLogger:
    """Streams GRPO training metrics to W&B (when configured) and deterministic local JSONL + SVG."""

    def __init__(self, config: WandbConfig, run_config: dict[str, Any] | None = None) -> None:
        self.config = config
        self.history: list[StepMetrics] = []
        self._wandb_run: Any = None
        self._jsonl_path = Path(config.telemetry_jsonl_path)
        self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        # Reset local telemetry log for a clean run
        self._jsonl_path.write_text("", encoding="utf-8")

        if config.enabled and _WANDB_AVAILABLE and os.getenv("WANDB_API_KEY") and wandb is not None:
            self._wandb_run = wandb.init(
                project=config.project,
                name=config.run_name,
                entity=config.entity,
                config=run_config or {},
                reinit=True,
            )

    @property
    def wandb_active(self) -> bool:
        return self._wandb_run is not None

    def log(self, metrics: StepMetrics) -> None:
        self.history.append(metrics)
        payload = asdict(metrics)
        with self._jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")

        if self._wandb_run is not None and wandb is not None:
            wandb.log(
                {
                    "reward/mean": metrics.reward_mean,
                    "reward/std": metrics.reward_std,
                    "reward/format_compliance": metrics.format_compliance,
                    "reward/citation_score": metrics.citation_score_mean,
                    "reward/adjudication_accuracy": metrics.adjudication_accuracy,
                    "reward/calibration_score": metrics.calibration_score_mean,
                    "safety/false_denial_rate": metrics.false_denial_rate,
                    "policy/kl_divergence": metrics.kl_divergence,
                    "policy/effective_kl_beta": metrics.effective_kl_beta,
                    "policy/mean_completion_tokens": metrics.mean_completion_tokens,
                    "curriculum/stage": metrics.curriculum_stage,
                    "optim/grad_norm": metrics.grad_norm,
                    "optim/surrogate_loss": metrics.surrogate_loss,
                },
                step=metrics.step,
            )

    def finish(self, export_svg: bool = True) -> Path | None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None

        if export_svg and self.history:
            return export_training_curves_svg(
                self.history,
                output_path=self.config.curves_svg_path,
                title=f"GRPO/RLVR Training Telemetry — {self.config.run_name}",
            )
        return None


def export_training_curves_svg(
    history: list[StepMetrics],
    output_path: str | Path,
    title: str = "GRPO/RLVR Training Curves",
) -> Path:
    """Render a crisp 2x2 publication-quality vector SVG of RLVR training dynamics."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("Cannot export training curves from an empty telemetry history.")

    width, height = 1080, 700
    steps = [m.step for m in history]
    s_min, s_max = min(steps), max(steps)
    s_span = max(1, s_max - s_min)

    def _panel_svg(
        x0: float,
        y0: float,
        pw: float,
        ph: float,
        panel_title: str,
        y_label: str,
        series: list[tuple[str, str, list[float]]],
        y_min: float,
        y_max: float,
        band: tuple[list[float], list[float], str] | None = None,
        ref_line: tuple[float, str, str] | None = None,
    ) -> str:
        pad_l, pad_r, pad_t, pad_b = 58.0, 20.0, 34.0, 38.0
        gx0, gy0 = x0 + pad_l, y0 + pad_t
        gw, gh = pw - pad_l - pad_r, ph - pad_t - pad_b
        y_span = max(1e-6, y_max - y_min)

        def sx(s: int) -> float:
            return gx0 + ((s - s_min) / s_span) * gw

        def sy(v: float) -> float:
            clamped = max(y_min, min(y_max, v))
            return gy0 + gh - ((clamped - y_min) / y_span) * gh

        parts: list[str] = [
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>',
            f'<text x="{x0 + 16:.1f}" y="{y0 + 22:.1f}" fill="#f8fafc" font-size="13" font-weight="600" font-family="Inter, system-ui, sans-serif">{panel_title}</text>',
        ]

        # Horizontal gridlines & ticks
        for i in range(5):
            frac = i / 4.0
            val = y_min + frac * y_span
            yy = sy(val)
            parts.append(
                f'<line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx0 + gw:.1f}" y2="{yy:.1f}" stroke="#1e293b" stroke-dasharray="3,3" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{gx0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="monospace">{val:.2f}</text>'
            )

        # X-axis ticks
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            s_val = int(round(s_min + frac * s_span))
            xx = sx(s_val)
            parts.append(
                f'<text x="{xx:.1f}" y="{gy0 + gh + 16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="monospace">{s_val}</text>'
            )
        parts.append(
            f'<text x="{gx0 + gw / 2:.1f}" y="{gy0 + gh + 31:.1f}" text-anchor="middle" fill="#64748b" font-size="10" font-family="Inter, system-ui, sans-serif">GRPO Step ({y_label})</text>'
        )

        # Optional shaded variance band
        if band is not None:
            lo_vals, hi_vals, fill_color = band
            top_pts = [f"{sx(s):.1f},{sy(v):.1f}" for s, v in zip(steps, hi_vals, strict=True)]
            bot_pts = [
                f"{sx(s):.1f},{sy(v):.1f}"
                for s, v in reversed(list(zip(steps, lo_vals, strict=True)))
            ]
            poly = " ".join(top_pts + bot_pts)
            parts.append(f'<polygon points="{poly}" fill="{fill_color}" fill-opacity="0.22"/>')

        # Optional reference threshold line
        if ref_line is not None:
            ref_val, ref_color, ref_label = ref_line
            ry = sy(ref_val)
            parts.append(
                f'<line x1="{gx0:.1f}" y1="{ry:.1f}" x2="{gx0 + gw:.1f}" y2="{ry:.1f}" stroke="{ref_color}" stroke-dasharray="6,4" stroke-width="1.4"/>'
            )
            parts.append(
                f'<text x="{gx0 + gw - 4:.1f}" y="{ry - 5:.1f}" text-anchor="end" fill="{ref_color}" font-size="9.5" font-family="monospace">{ref_label}</text>'
            )

        # Line series + compact legend
        legend_x = x0 + pw - 16.0
        for idx, (label, color, vals) in enumerate(series):
            pts = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in zip(steps, vals, strict=True))
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts}"/>'
            )
            lx = legend_x - idx * 120.0
            parts.append(
                f'<text x="{lx:.1f}" y="{y0 + 22:.1f}" text-anchor="end" fill="{color}" font-size="10" font-family="Inter, system-ui, sans-serif">● {label}</text>'
            )

        return "\n".join(parts)

    r_mean = [m.reward_mean for m in history]
    r_lo = [m.reward_mean - 0.5 * m.reward_std for m in history]
    r_hi = [m.reward_mean + 0.5 * m.reward_std for m in history]
    kl_vals = [m.kl_divergence for m in history]
    tok_vals = [m.mean_completion_tokens for m in history]
    fmt_vals = [m.format_compliance for m in history]
    adj_vals = [m.adjudication_accuracy for m in history]
    stage_norm = [max(0.0, m.curriculum_stage) / 3.0 for m in history]

    p1 = _panel_svg(
        24,
        62,
        506,
        296,
        "1. Composite Verifiable Reward (Mean ± 0.5σ)",
        "composite reward",
        [("Reward Mean", "#38bdf8", r_mean)],
        y_min=min(-0.6, min(r_lo) - 0.1),
        y_max=max(1.05, max(r_hi) + 0.1),
        band=(r_lo, r_hi, "#38bdf8"),
    )
    p2 = _panel_svg(
        550,
        62,
        506,
        296,
        "2. Mean Per-Head Policy KL Divergence vs Reference SLM",
        "KL nats/head",
        [("KL(πθ ‖ πref)", "#f59e0b", kl_vals)],
        y_min=0.0,
        y_max=max(0.45, max(kl_vals) * 1.2),
        ref_line=(0.35, "#ef4444", "Curriculum KL ceiling (0.35)"),
    )
    p3 = _panel_svg(
        24,
        378,
        506,
        296,
        "3. Completion Token Length & Length-Hacking Guard",
        "tokens/decision",
        [("Mean Tokens", "#a78bfa", tok_vals)],
        y_min=100.0,
        y_max=max(380.0, max(tok_vals) * 1.15),
        ref_line=(340.0, "#f43f5e", "Length-hack guard (340 tok)"),
    )
    p4 = _panel_svg(
        550,
        378,
        506,
        296,
        "4. Format Compliance, Accuracy & Curriculum Stage",
        "rate / norm stage",
        [
            ("Format", "#22c55e", fmt_vals),
            ("Accuracy", "#38bdf8", adj_vals),
            ("Stage/3", "#f472b6", stage_norm),
        ],
        y_min=0.0,
        y_max=1.05,
        ref_line=(0.86, "#22c55e", "Stage advance gate (0.86)"),
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="{width}" height="{height}" fill="#020617"/>
  <text x="28" y="34" fill="#f8fafc" font-size="18" font-weight="700" font-family="Inter, system-ui, sans-serif">{title}</text>
  <text x="1052" y="34" text-anchor="end" fill="#94a3b8" font-size="11" font-family="monospace">Steps: {s_min}..{s_max} | Final Reward: {r_mean[-1]:+.3f} | Final Acc: {adj_vals[-1]*100:.1f}%</text>
  {p1}
  {p2}
  {p3}
  {p4}
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out
