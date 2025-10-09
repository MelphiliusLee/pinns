"""Utilities for managing DeepXDE checkpoints and training artifacts."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import re

from deepxde.utils import save_best_state, save_loss_history

_CKPT_PATTERN = re.compile(r"ckpt_(\d+)(\..+)$")


def ensure_dir(path: Path) -> Path:
    """Ensure *path* exists as a directory and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_iteration_from_name(name: str) -> Optional[int]:
    """Extract the iteration integer from a checkpoint filename."""
    match = _CKPT_PATTERN.match(name)
    return int(match.group(1)) if match else None


def latest_checkpoint(checkpoint_dir: Path) -> Optional[Tuple[int, Path]]:
    """Return the latest checkpoint (iteration, path) in *checkpoint_dir*."""
    if not checkpoint_dir.exists():
        return None
    latest: Optional[Tuple[int, Path]] = None
    for path in checkpoint_dir.iterdir():
        if not path.is_file():
            continue
        iteration = parse_iteration_from_name(path.name)
        if iteration is None:
            continue
        if latest is None or iteration > latest[0]:
            latest = (iteration, path)
    return latest


def restore_latest_checkpoint(model: Any, checkpoint_dir: Path) -> int:
    """Restore *model* from the last checkpoint in *checkpoint_dir*.

    Returns the iteration restored (0 if no checkpoint was found).
    """
    latest = latest_checkpoint(checkpoint_dir)
    if latest is None:
        return 0
    iteration, path = latest
    model.restore(str(path))
    if hasattr(model, "train_state"):
        model.train_state.iteration = iteration
    return iteration


def resolve_checkpoint_path(checkpoint_dir: Path, checkpoint_path: Optional[str]) -> Path:
    """Resolve the checkpoint path, defaulting to the latest in *checkpoint_dir*."""
    if checkpoint_path:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        return path
    latest = latest_checkpoint(checkpoint_dir)
    if latest is None:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    return latest[1]


def save_checkpoint(model: Any, checkpoint_dir: Path, prefix: str = "ckpt") -> Path:
    """Persist *model* weights into *checkpoint_dir* with *prefix*.

    DeepXDE's :meth:`Model.save` appends the iteration and backend suffix, so we
    rename the temporary save file to ``{prefix}_{iteration}{suffix}``.
    """
    ensure_dir(checkpoint_dir)
    temp_prefix = checkpoint_dir / f"tmp_{prefix}"
    saved_path = Path(model.save(str(temp_prefix)))
    suffix = "".join(saved_path.suffixes)
    iteration = getattr(getattr(model, "train_state", None), "iteration", 0)
    target = checkpoint_dir / f"{prefix}_{iteration}{suffix}"
    if target.exists():
        target.unlink()
    saved_path.rename(target)
    return target


def save_training_artifacts(
    loss_history: Any,
    train_state: Any,
    run_root: Path,
    run_name: Optional[str] = None,
) -> Dict[str, Path]:
    """Save loss/train/test artifacts under ``run_root/<timestamp>/``.

    Returns a mapping containing ``run_dir``, ``loss``, ``train``, and ``test`` paths.
    """
    ensure_dir(run_root)
    timestamp = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ensure_dir(run_root / timestamp)
    loss_path = run_dir / "loss.dat"
    train_path = run_dir / "train.dat"
    test_path = run_dir / "test.dat"
    save_loss_history(loss_history, str(loss_path))
    save_best_state(train_state, str(train_path), str(test_path))
    return {
        "run_dir": run_dir,
        "loss": loss_path,
        "train": train_path,
        "test": test_path,
    }


__all__ = [
    "ensure_dir",
    "latest_checkpoint",
    "parse_iteration_from_name",
    "restore_latest_checkpoint",
    "resolve_checkpoint_path",
    "save_checkpoint",
    "save_training_artifacts",
]
