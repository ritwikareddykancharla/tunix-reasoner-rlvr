# Architecture — `tunix-reasoner-rlvr`

**[Live Interactive Demo](https://ritwikareddykancharla.github.io/tunix-reasoner-rlvr/)** · **[Editable Excalidraw](docs/architecture.excalidraw)**

![Architecture Diagram](docs/architecture.svg)

`tunix-reasoner-rlvr` is a strictly modular **Verifiable-Reward Reinforcement Learning (GRPO/RLVR)** post-training pipeline for clinical & healthcare coverage policy-reasoning Small Language Models (**Gemma 2 2B** / **Gemma 3 1B**) designed for **JAX/Flax + Google Tunix** with full local CPU micro-training parity.

Its core architectural invariant is **strict separation between programmatic reward verification and the GRPO optimization loop**: toggling or re-weighting any reward function (`RewardConfig`) or curriculum stage (`CurriculumConfig`) happens declaratively in YAML/CLI without touching a single line of `grpo_trainer.py`.

---

## 1. GRPO / RLVR Training Loop (JAX/Flax + Google Tunix & CPU-Sim Parity)

```mermaid
flowchart LR
    subgraph Data["Synthetic Zero-PHI Policy Corpus (600 Train / 200 Eval)"]
        T1["Tier 1: Single Clause"]
        T2["Tier 2: Multi-Criteria"]
        T3["Tier 3: Amended Policy"]
        T4["Tier 4: Missing Evidence"]
    end

    Curr["MultiDomainCurriculumScheduler\n(Dynamic Tier Mix + KL/Length Guard)"]
    Data --> Curr

    Curr -->|"Batch of B PolicyCases"| Policy["Policy SLM π_θ\n(Gemma 2 2B / Gemma 3 1B\nTunix+Flax NNX or CPU Policy)"]
    Ref["Frozen Reference SLM π_ref"]

    Policy -->|"Sample G=8 Rollouts per Case\n(Structured JSON Completions)"| Verifier["CompositeRewardEngine\n(4 Deterministic Verifiers)"]

    Verifier -->|"Scalar Rewards r_1..r_G"| Adv["GRPO Group-Relative Advantage\nA_i = (r_i - mean(r)) / (std(r) + ε)"]

    Policy -->|"log π_θ(a_i | x)"| Loss["Clipped GRPO Surrogate + KL Penalty\nL(θ) = -E[min(ρA, clip(ρ)A)] + β·KL(π_θ ‖ π_ref)"]
    Ref -->|"log π_ref(a_i | x)"| Loss
    Adv --> Loss

    Loss -->|"Clipped AdamW / Optax Step"| Policy
    Loss -->|"Step Telemetry\n(Reward, KL, Tokens, Format)"| Telemetry["TelemetryLogger\n(W&B + JSONL + SVG)"]
    Telemetry -->|"Rolling Format, KL, Length"| Curr
    Policy -->|"Versioned Weights + Opt + Curriculum"| Ckpt["OrbaxCheckpointAdapter\n(Orbax on TPU / Atomic NPZ+JSON on CPU)"]
```

---

## 2. Composite Programmatic Verifiable Reward Graph (RLVR)

Every completion rollout string is parsed and verified deterministically with zero LLM-as-a-Judge subjectivity. Each component can be cleanly toggled on/off in `RewardConfig` for controlled reward ablations.

```mermaid
flowchart TD
    Comp["Raw SLM Completion String"] --> Parse["format_schema_reward\n(Strict JSON + Exact Types + Non-Empty Rationales)"]

    Parse -->|"Schema Valid (+1.0) / Partial / Invalid (-0.5)"| W1["w_format · R_format"]
    Parse -->|"Parsed AdjudicationOutput"| Cit["grounded_citation_reward\n(Exact Clause IDs + Verbatim Substring Match\nPenalizes Hallucinations & Superseded-Only Citations)"]
    Parse -->|"Parsed AdjudicationOutput"| Adj["adjudication_accuracy_reward\n(Exact Deterministic Match:\nAPPROVE | DENY | ESCALATE)"]
    Parse -->|"Parsed AdjudicationOutput"| Cal["calibration_penalty\n(Asymmetric Healthcare Safety Rule)"]
    Comp --> Len["Length-Hacking Guard\n(Soft Penalty Above max_preferred_tokens)"]

    subgraph Safety["Asymmetric Regulated Healthcare Safety"]
        Cal -->|"Missing Evidence + ESCALATE"| S1["+1.0 Reward"]
        Cal -->|"Missing Evidence + Confident DENY (p >= 0.75)"| S2["-1.5 Heavy Asymmetric Penalty"]
        Cal -->|"Missing Evidence + Uncertain DENY"| S3["-0.75 Penalty"]
        Cal -->|"Complete Evidence"| S4["Brier Proper Scoring Rule"]
    end

    W1 --> Sum["Normalized Weighted Composite Reward\nR_total = Σ(w_k · R_k) / Σ(w_k) - P_length"]
    Cit -->|"w_citation · R_citation"| Sum
    Adj -->|"w_adjudication · R_adjudication"| Sum
    Cal -->|"w_calibration · R_calibration"| Sum
    Len -->|"-P_length"| Sum
```

---

## 3. Multi-Domain Curriculum & Orbax Checkpointing Flow

To prevent early format collapse and reward-hacking verbosity on hard missing-evidence and amended-policy cases, the curriculum scheduler dynamically gates stage transitions using rolling telemetry windows, while `OrbaxCheckpointAdapter` persists weights, optimizer moments, and curriculum state atomically.

```mermaid
stateDiagram-v2
    [*] --> Stage0: Init (70% T1, 25% T2, 5% T3, 0% T4)
    Stage0 --> Stage1: Format >= 0.86 AND KL <= 0.14 AND Tokens <= 340
    Stage1 --> Stage2: Format >= 0.86 AND KL <= 0.14 AND Tokens <= 340
    Stage2 --> Stage3: Format >= 0.86 AND KL <= 0.14 AND Tokens <= 340

    Stage3 --> Stage2: Format < 0.70 OR KL > 0.22 (Backoff + Boost β_KL)
    Stage2 --> Stage1: Format < 0.70 OR KL > 0.22 (Backoff + Boost β_KL)
    Stage1 --> Stage0: Format < 0.70 OR KL > 0.22 (Backoff + Boost β_KL)

    Stage0 --> Stage0: Length-Hack Alert (Tokens > 340) -> Hold Stage
    Stage1 --> Stage1: Length-Hack Alert (Tokens > 340) -> Hold Stage
    Stage2 --> Stage2: Length-Hack Alert (Tokens > 340) -> Hold Stage
    Stage3 --> [*]: Save Final Orbax / Atomic NPZ Checkpoint
```

---

## 4. Module Responsibility Matrix

| Package | Primary Files | Responsibility | Coupled To |
|---|---|---|---|
| `tunix_reasoner.data` | `schema.py`, `generator.py`, `dataset.py` | 4-tier synthetic policy generator, JSONL splits, prompt builder, HIPAA Safe Harbor zero-PHI scanner | None (pure domain models) |
| `tunix_reasoner.rewards` | `config.py`, `format_reward.py`, `citation_reward.py`, `adjudication_reward.py`, `calibration_reward.py`, `composite.py` | Deterministic verifiable reward suite + asymmetric clinical calibration + ablation switches | `data.schema` only |
| `tunix_reasoner.curriculum` | `scheduler.py` | Rolling telemetry stage transitions, KL/format backoff, length-hacking guard | `data.dataset` |
| `tunix_reasoner.training` | `config.py`, `policy_engine.py`, `grpo_trainer.py`, `checkpointing.py`, `wandb_logger.py` | GRPO advantage & clipped surrogate updates, Tunix/JAX backend adapter, Orbax/portable checkpoints, W&B + SVG logger | `data`, `rewards`, `curriculum` |
| `tunix_reasoner.eval` | `providers.py`, `ablations.py`, `run_eval.py` | 200-case held-out benchmark, 6-way ablation & Frontier comparison, Pareto SVG + JSON reports | `training`, `rewards`, `data` |
