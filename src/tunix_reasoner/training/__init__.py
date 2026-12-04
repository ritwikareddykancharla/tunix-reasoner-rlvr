"""JAX/Flax + Google Tunix GRPO post-training pipeline, checkpointing, and telemetry."""

from tunix_reasoner.training.checkpointing import CheckpointMetadata, OrbaxCheckpointAdapter
from tunix_reasoner.training.config import (
    CheckpointConfig,
    GRPOConfig,
    ModelConfig,
    TrainingConfig,
    WandbConfig,
)
from tunix_reasoner.training.grpo_trainer import (
    GRPOTrainer,
    TrainingResult,
    TunixJaxGRPOBackend,
    compute_group_relative_advantages,
    compute_kl_divergence_k3,
)
from tunix_reasoner.training.policy_engine import ContextualPolicySLM, RolloutSample
from tunix_reasoner.training.wandb_logger import StepMetrics, TelemetryLogger

__all__ = [
    "CheckpointConfig",
    "CheckpointMetadata",
    "ContextualPolicySLM",
    "GRPOConfig",
    "GRPOTrainer",
    "ModelConfig",
    "OrbaxCheckpointAdapter",
    "RolloutSample",
    "StepMetrics",
    "TelemetryLogger",
    "TrainingConfig",
    "TrainingResult",
    "TunixJaxGRPOBackend",
    "WandbConfig",
    "compute_group_relative_advantages",
    "compute_kl_divergence_k3",
]
