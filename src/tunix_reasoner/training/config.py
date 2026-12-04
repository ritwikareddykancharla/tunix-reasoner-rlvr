"""Typed YAML-backed configuration models for GRPO/RLVR post-training."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from tunix_reasoner.curriculum.scheduler import CurriculumConfig
from tunix_reasoner.rewards.config import RewardConfig


class ModelConfig(BaseModel):
    """Base SLM architecture & LoRA/sharding settings for Google Tunix + JAX/Flax."""

    model_id: str = "google/gemma-2-2b-it"
    tokenizer_id: str = "google/gemma-2-2b-it"
    lora_rank: int = Field(default=16, ge=4)
    lora_alpha: int = Field(default=32, ge=4)
    max_prompt_tokens: int = Field(default=768, ge=128)
    max_completion_tokens: int = Field(default=384, ge=64)
    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    mesh_shape: tuple[int, int] = (1, 4)


class GRPOConfig(BaseModel):
    """Group Relative Policy Optimization hyperparameters."""

    num_steps: int = Field(default=60, ge=1)
    batch_size: int = Field(default=8, ge=1)
    group_size: int = Field(default=8, ge=2)
    learning_rate: float = Field(default=0.14, gt=0.0)
    kl_beta: float = Field(default=0.035, ge=0.0)
    clip_eps: float = Field(default=0.20, gt=0.0, lt=1.0)
    advantage_eps: float = Field(default=1e-8, gt=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    temperature: float = Field(default=1.0, gt=0.0)
    seed: int = 2026


class CheckpointConfig(BaseModel):
    """Orbax CheckpointManager and portable CPU fallback settings."""

    checkpoint_dir: str = "checkpoints/gemma2_2b_grpo"
    save_interval: int = Field(default=20, ge=1)
    max_to_keep: int = Field(default=3, ge=1)
    use_orbax_if_available: bool = True


class WandbConfig(BaseModel):
    """Weights & Biases + local offline telemetry & SVG export settings."""

    enabled: bool = False
    project: str = "tunix-reasoner-rlvr"
    run_name: str = "gemma2-2b-rlvr-full"
    entity: str | None = None
    telemetry_jsonl_path: str = "reports/training_telemetry.jsonl"
    curves_svg_path: str = "reports/training_curves.svg"


class TrainingConfig(BaseModel):
    """Top-level declarative configuration tying together model, GRPO, rewards, and curriculum."""

    experiment_name: str = "gemma2_2b_rlvr_full"
    mode: Literal["cpu-sim", "tunix-jax"] = "cpu-sim"
    train_data_path: str = "data/policy_criteria_train_600.jsonl"
    eval_data_path: str = "data/policy_criteria_eval_200.jsonl"
    model: ModelConfig = Field(default_factory=ModelConfig)
    grpo: GRPOConfig = Field(default_factory=GRPOConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    curriculum: CurriculumConfig = Field(default_factory=CurriculumConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw or {})

    def to_yaml(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        return out
