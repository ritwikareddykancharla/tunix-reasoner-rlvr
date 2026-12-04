"""Orbax CheckpointManager adapter with portable atomic NumPy/JSON CPU fallback."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from tunix_reasoner.training.config import CheckpointConfig

try:
    import orbax.checkpoint as ocp  # type: ignore[import-not-found]

    _ORBAX_AVAILABLE = True
except ImportError:
    ocp = None
    _ORBAX_AVAILABLE = False


@dataclass(frozen=True)
class CheckpointMetadata:
    """Metadata persisted alongside each versioned model checkpoint."""

    step: int
    backend: str
    saved_at_utc: str
    metrics: dict[str, float]
    curriculum_state: dict[str, Any]


class OrbaxCheckpointAdapter:
    """Versioned checkpoint manager supporting Orbax on TPU/GPU and atomic NPZ/JSON on CPU."""

    def __init__(self, config: CheckpointConfig) -> None:
        self.config = config
        self.root = Path(config.checkpoint_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._use_orbax = bool(config.use_orbax_if_available and _ORBAX_AVAILABLE)
        self._orbax_manager: Any = None

        if self._use_orbax and ocp is not None:
            options = ocp.CheckpointManagerOptions(
                max_to_keep=config.max_to_keep,
                create=True,
            )
            self._orbax_manager = ocp.CheckpointManager(
                self.root / "orbax_store",
                options=options,
            )

    @property
    def backend_name(self) -> str:
        return "orbax" if self._use_orbax else "portable_npz_json"

    def save(
        self,
        step: int,
        weights: dict[str, np.ndarray],
        optimizer_state: dict[str, Any] | None = None,
        curriculum_state: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> Path:
        """Atomically save a versioned checkpoint at `step` and prune beyond `max_to_keep`."""
        meta = CheckpointMetadata(
            step=step,
            backend=self.backend_name,
            saved_at_utc=datetime.now(UTC).isoformat(),
            metrics={k: float(v) for k, v in (metrics or {}).items()},
            curriculum_state=curriculum_state or {},
        )

        if self._use_orbax and self._orbax_manager is not None and ocp is not None:
            pytree_state = {
                "weights": {k: np.asarray(v) for k, v in weights.items()},
            }
            self._orbax_manager.save(step, args=ocp.args.StandardSave(pytree_state))
            self._orbax_manager.wait_until_finished()
            sidecar = self.root / f"step_{step:06d}_meta.json"
            sidecar.write_text(
                json.dumps(
                    {
                        "step": meta.step,
                        "backend": meta.backend,
                        "saved_at_utc": meta.saved_at_utc,
                        "metrics": meta.metrics,
                        "curriculum_state": meta.curriculum_state,
                        "optimizer_state": _serialize_optimizer(optimizer_state or {}),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return self.root / "orbax_store" / str(step)

        # Portable atomic fallback: write to temp dir inside root, then rename cleanly
        target_dir = self.root / f"step_{step:06d}"
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_step_{step:06d}_", dir=self.root))
        try:
            np.savez(tmp_dir / "weights.npz", **{k: np.asarray(v) for k, v in weights.items()})
            meta_payload = {
                "step": meta.step,
                "backend": meta.backend,
                "saved_at_utc": meta.saved_at_utc,
                "metrics": meta.metrics,
                "curriculum_state": meta.curriculum_state,
                "optimizer_state": _serialize_optimizer(optimizer_state or {}),
            }
            (tmp_dir / "metadata.json").write_text(
                json.dumps(meta_payload, indent=2),
                encoding="utf-8",
            )
            if target_dir.exists():
                shutil.rmtree(target_dir)
            tmp_dir.rename(target_dir)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

        self._prune_old_checkpoints()
        return target_dir

    def all_steps(self) -> list[int]:
        if self._use_orbax and self._orbax_manager is not None:
            return sorted(int(s) for s in self._orbax_manager.all_steps())

        steps: list[int] = []
        for entry in self.root.iterdir():
            if entry.is_dir() and entry.name.startswith("step_"):
                suffix = entry.name.removeprefix("step_")
                if suffix.isdigit() and (entry / "weights.npz").exists():
                    steps.append(int(suffix))
        return sorted(steps)

    def latest_step(self) -> int | None:
        steps = self.all_steps()
        return steps[-1] if steps else None

    def restore(
        self, step: int | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], CheckpointMetadata]:
        """Restore weights, optimizer state, and metadata for `step` (defaults to latest)."""
        target_step = step if step is not None else self.latest_step()
        if target_step is None:
            raise FileNotFoundError(f"No checkpoints found in {self.root}")

        if self._use_orbax and self._orbax_manager is not None and ocp is not None:
            restored = self._orbax_manager.restore(target_step)
            weights = {k: np.asarray(v) for k, v in restored["weights"].items()}
            sidecar = self.root / f"step_{target_step:06d}_meta.json"
            meta_dict = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
            meta = CheckpointMetadata(
                step=target_step,
                backend="orbax",
                saved_at_utc=meta_dict.get("saved_at_utc", ""),
                metrics=meta_dict.get("metrics", {}),
                curriculum_state=meta_dict.get("curriculum_state", {}),
            )
            opt_state = _deserialize_optimizer(meta_dict.get("optimizer_state", {}))
            return weights, opt_state, meta

        step_dir = self.root / f"step_{target_step:06d}"
        if not step_dir.exists():
            raise FileNotFoundError(f"Checkpoint step {target_step} does not exist in {self.root}")

        with np.load(step_dir / "weights.npz") as npz:
            weights = {k: np.array(npz[k], copy=True) for k in npz.files}

        meta_dict = json.loads((step_dir / "metadata.json").read_text(encoding="utf-8"))
        meta = CheckpointMetadata(
            step=int(meta_dict["step"]),
            backend=str(meta_dict["backend"]),
            saved_at_utc=str(meta_dict["saved_at_utc"]),
            metrics={k: float(v) for k, v in meta_dict.get("metrics", {}).items()},
            curriculum_state=meta_dict.get("curriculum_state", {}),
        )
        opt_state = _deserialize_optimizer(meta_dict.get("optimizer_state", {}))
        return weights, opt_state, meta

    def _prune_old_checkpoints(self) -> None:
        steps = self.all_steps()
        excess = len(steps) - self.config.max_to_keep
        if excess > 0:
            for old_step in steps[:excess]:
                shutil.rmtree(self.root / f"step_{old_step:06d}", ignore_errors=True)


def _serialize_optimizer(opt_state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in opt_state.items():
        if isinstance(v, np.ndarray):
            out[k] = {"__ndarray__": True, "data": v.tolist(), "dtype": str(v.dtype)}
        elif isinstance(v, dict):
            out[k] = _serialize_optimizer(v)
        else:
            out[k] = v
    return out


def _deserialize_optimizer(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, dict) and v.get("__ndarray__"):
            out[k] = np.array(v["data"], dtype=v.get("dtype", "float64"))
        elif isinstance(v, dict):
            out[k] = _deserialize_optimizer(v)
        else:
            out[k] = v
    return out
