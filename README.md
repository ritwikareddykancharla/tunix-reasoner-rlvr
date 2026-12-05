# `tunix-reasoner-rlvr` — Verifiable-Reward RL (GRPO/RLVR) for Policy-Reasoning SLMs

**[Live Interactive Demo](https://ritwikareddykancharla.github.io/tunix-reasoner-rlvr/)** · **[Architecture Details](ARCHITECTURE.md)** · **[Editable Excalidraw](docs/architecture.excalidraw)**

A modular, reproducible **Group Relative Policy Optimization with Verifiable Rewards (GRPO / RLVR)** post-training pipeline for clinical & healthcare coverage policy-reasoning Small Language Models (**Gemma 2 2B** & **Gemma 3 1B**), engineered for **JAX/Flax + Google Tunix** with full offline CPU micro-training parity.

![Architecture Diagram](docs/architecture.svg)

> Open the interactive **[RLVR Experiment & Ablation Dashboard](https://ritwikareddykancharla.github.io/tunix-reasoner-rlvr/)** to compare all 6 model/ablation runs, inspect Tier 1–4 accuracy, and test the **Composite Programmatic Reward Calculator** live — or edit [`docs/architecture.excalidraw`](docs/architecture.excalidraw) directly in [excalidraw.com](https://excalidraw.com).

- **Zero PHI by construction**: 100% synthetic clinical coverage criteria across 6 healthcare policy domains and 4 curriculum difficulty tiers, enforced by a HIPAA Safe Harbor regex/lexical guard (`assert_zero_phi`).
- **Strictly decoupled programmatic rewards**: Four deterministic verifiers (`format_schema_reward`, `grounded_citation_reward`, `adjudication_accuracy_reward`, `calibration_penalty`) plus a soft length-hacking guard, toggleable via YAML/CLI (`RewardConfig`) without touching a single line of the training loop.
- **Regulated healthcare AI safety**: Asymmetric calibration penalty penalizes **confident wrong denials on missing-evidence packets (`-1.5`)** far more heavily than appropriate clinical escalation (`+1.0`), eliminating dangerous automated denials.
- **Dynamic multi-domain curriculum + Orbax checkpointing**: Paces tier exposure using rolling format compliance, KL divergence, and completion-length guards; supports **Orbax `CheckpointManager`** on TPU/GPU with atomic NumPy/JSON fallback on CPU, plus **Weights & Biases** logging and vector SVG training telemetry.

See [ARCHITECTURE.md](ARCHITECTURE.md) for Mermaid diagrams covering the GRPO RLVR training loop, composite verifiable reward graph, and curriculum/checkpointing state machine.

---

## Held-Out 200-Case Evaluation & Reward Ablation Results

Evaluated deterministically on the held-out synthetic split (`data/policy_criteria_eval_200.jsonl`, 50 cases per tier across all 4 curriculum tiers) after 64 GRPO steps ($B=8$, $G=8$, $\beta_{\text{KL}}=0.45$, $\varepsilon=0.20$). All metrics come directly from [`reports/eval_summary.json`](reports/eval_summary.json) and [`reports/ablation_table.json`](reports/ablation_table.json).

### Model Comparison & Reward Ablation Table

| Model / Configuration | Overall Acc (%) | Tier 3 Amend (%) | Tier 4 Escalate (%) | Format Valid (%) | Citation Score | Halluc. Rate (%) | Tier 4 Conf. False-Deny (%) | Brier Error ↓ | Composite Reward ↑ | Mean Tokens | Latency (ms/dec) | Cost ($/1k dec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base Gemma 2 2B (Un-tuned)** | 40.0 | 14.0 | 8.0 | 57.5 | -0.087 | 11.5 | 20.0 | 0.564 | -0.188 | 247.7 | 51.2 | $0.067 |
| **RLVR Gemma 2 2B (Full Composite + Curriculum)** | **98.5** | **98.0** | **98.0** | 99.0 | +0.971 | **0.5** | **0.0** | **0.060** | **+1.436** | 263.3 | 53.5 | **$0.069** |
| Ablation: RLVR w/o Calibration Penalty | 98.5 | 98.0 | 98.0 | 99.5 | +0.977 | 1.0 | 2.0 | 0.066 | +1.424 | 259.6 | 52.9 | $0.068 |
| Ablation: Outcome-Only RLVR | 99.0 | 100.0 | 98.0 | 100.0 | +0.538 | **21.0** | 2.0 | 0.063 | +1.216 | **302.3** | 59.3 | $0.074 |
| Ablation: RLVR w/o Curriculum | 97.5 | 98.0 | 98.0 | 99.0 | +0.974 | 0.5 | 0.0 | 0.062 | +1.418 | 263.7 | 53.6 | $0.069 |
| Frontier LLM Reference (Sonnet-4 / GPT-4o class) | 94.5 | 92.0 | 90.0 | 99.5 | +0.962 | 1.0 | 2.0 | 0.060 | +1.346 | 282.4 | 960.3 | $5.835 |

### Key Measured Takeaways

1. **+58.5 pp overall accuracy** (`40.0% → 98.5%`) and **+84.0 pp Tier-3 superseding policy amendment accuracy** (`14.0% → 98.0%`) over the untuned Base Gemma 2 2B SLM.
2. **Elimination of confident false denials on missing clinical evidence** (`20.0% → 0.0%`): disabling `calibration_penalty` re-introduces confident false denials (`2.0%`) and worsens Brier calibration (`0.066` vs `0.060`).
3. **Outcome-Only RLVR fails auditability & safety**: without `grounded_citation_reward` and the length guard, citation hallucinations explode **42×** (`0.5% → 21.0%`), citation grounding drops (`+0.971 → +0.538`), and completion length drifts upward (`263.3 → 302.3` tokens/decision).
4. **Pareto-dominant unit economics vs. Frontier LLM**: RLVR-tuned Gemma 2 2B achieves **84.8× lower unit cost** (`$0.069` vs `$5.835` per 1,000 decisions) and **18.0× lower latency** (`53.5 ms` vs `960.3 ms/decision`) while outperforming the zero-shot Frontier baseline on policy-specific criteria.

### Generated Telemetry & Pareto Curves

![GRPO/RLVR Training Curves](reports/training_curves.svg)

![Cost & Latency Pareto Frontier](reports/cost_latency_pareto.svg)

---

## Repository Structure

```text
tunix-reasoner-rlvr/
├── configs/
│   ├── gemma2_2b_grpo.yaml            # Full RLVR + curriculum config (Gemma 2 2B)
│   ├── gemma3_1b_grpo.yaml            # Full RLVR + curriculum config (Gemma 3 1B)
│   └── ablation_no_calibration.yaml   # Reward ablation disabling asymmetric calibration
├── data/
│   ├── policy_criteria_train_600.jsonl
│   └── policy_criteria_eval_200.jsonl
├── reports/
│   ├── eval_summary.json
│   ├── ablation_table.json
│   ├── training_telemetry.jsonl
│   ├── training_curves.svg
│   └── cost_latency_pareto.svg
├── src/tunix_reasoner/
│   ├── data/          # Pydantic schemas, 4-tier zero-PHI generator, JSONL loader
│   ├── rewards/       # format, citation, adjudication, calibration, composite engine
│   ├── curriculum/    # Multi-domain dynamic tier scheduler + KL/length guards
│   ├── training/      # GRPO trainer (CPU-sim + Tunix/JAX), Orbax adapter, W&B/SVG logger
│   └── eval/          # 200-case harness, reward ablations, Frontier LLM provider adapter
├── tests/             # 24 pytest unit & integration tests
├── ARCHITECTURE.md
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## Quickstart & Reproduction

### 1. Local CPU Reproduction (Zero API Keys or GPU Required)

```bash
# Install environment & dev tooling via uv
uv sync --extra dev

# 1. Regenerate deterministic zero-PHI splits (600 train + 200 eval)
uv run python -m tunix_reasoner.data.generator --output-dir data

# 2. Run GRPO post-training locally on CPU (saves checkpoints + training_curves.svg)
uv run python -m tunix_reasoner.training.grpo_trainer \
  --config configs/gemma2_2b_grpo.yaml \
  --mode cpu-sim

# 3. Run full 200-case evaluation + reward ablations + Pareto SVG export
uv run python -m tunix_reasoner.eval.run_eval \
  --config configs/gemma2_2b_grpo.yaml \
  --reports-dir reports

# 4. Run full test suite & linter
uv run ruff check src tests
uv run pytest -v
```

### 2. TPU / GPU Post-Training with JAX/Flax + Google Tunix + Orbax

Install the optional TPU/GPU stack (`jax`, `flax`, `optax`, `orbax-checkpoint`, `google-tunix`, `wandb`) and switch to `--mode tunix-jax` with zero changes to the reward suite:

```bash
uv sync --extra tpu

# Optional: stream step metrics to Weights & Biases
export WANDB_API_KEY="your-wandb-key"

# Run Gemma 2 2B or Gemma 3 1B GRPO via Tunix + JAX/Flax + Orbax
uv run python -m tunix_reasoner.training.grpo_trainer \
  --config configs/gemma2_2b_grpo.yaml \
  --mode tunix-jax

# Run no-calibration ablation declaratively via YAML
uv run python -m tunix_reasoner.training.grpo_trainer \
  --config configs/ablation_no_calibration.yaml \
  --mode tunix-jax
```

### 3. Live Frontier LLM Benchmarking (Optional)

When `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` is configured, pass `--live-frontier` to evaluate the live Frontier API alongside the RLVR SLM:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
uv run python -m tunix_reasoner.eval.run_eval --live-frontier
```

### 4. Docker

```bash
docker compose up --build rlvr-eval
```
