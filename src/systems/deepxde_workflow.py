"""Workflow helpers for training and evaluating DeepXDE models."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import deepxde as dde
import numpy as np

from src.util.checkpointing import (
    parse_iteration_from_name,
    resolve_checkpoint_path,
    restore_latest_checkpoint,
    save_checkpoint,
    save_training_artifacts,
)


ModelFactory = Callable[[], dde.Model]
ReferenceFn = Callable[[np.ndarray], np.ndarray]


def train_model(
    model_factory: ModelFactory,
    iterations: int,
    checkpoint_dir: Path,
    run_root: Path,
    *,
    prefix: str = "ckpt",
    resume: bool = True,
    plot: bool = True,
    callbacks: Optional[list] = None,
) -> Tuple[Path, Dict[str, Path]]:
    """Train a DeepXDE model and persist checkpoints/artifacts."""
    model = model_factory()
    if resume:
        restore_latest_checkpoint(model, checkpoint_dir)
    loss_history, train_state = model.train(iterations=iterations, callbacks=callbacks)
    checkpoint_path = save_checkpoint(model, checkpoint_dir, prefix=prefix)
    artifacts = save_training_artifacts(loss_history, train_state, run_root)
    if plot:
        dde.saveplot(loss_history, train_state, issave=False, isplot=True)
    return checkpoint_path, artifacts


def load_trained_model(
    model_factory: ModelFactory,
    checkpoint_dir: Path,
    *,
    checkpoint_path: Optional[str] = None,
) -> Tuple[dde.Model, Path, int]:
    """Build a model instance and restore weights from checkpoint."""
    model = model_factory()
    path = resolve_checkpoint_path(checkpoint_dir, checkpoint_path)
    model.restore(str(path))
    iteration = parse_iteration_from_name(path.name) or 0
    if hasattr(model, "train_state"):
        model.train_state.iteration = iteration
    return model, path, iteration


def predict(
    model_factory: ModelFactory,
    checkpoint_dir: Path,
    x: np.ndarray,
    *,
    checkpoint_path: Optional[str] = None,
) -> np.ndarray:
    """Run inference for inputs ``x`` using a stored checkpoint."""
    model, _, _ = load_trained_model(
        model_factory, checkpoint_dir, checkpoint_path=checkpoint_path
    )
    return model.predict(x)


def evaluate_model(
    model_factory: ModelFactory,
    checkpoint_dir: Path,
    reference_fn: ReferenceFn,
    domain: Tuple[float, float],
    *,
    num_points: int = 200,
    checkpoint_path: Optional[str] = None,
) -> Dict[str, float | int | str]:
    """Compute error metrics against ``reference_fn`` over ``domain``."""
    model, ckpt_path, iteration = load_trained_model(
        model_factory, checkpoint_dir, checkpoint_path=checkpoint_path
    )
    x = np.linspace(domain[0], domain[1], num_points)[:, None]
    y_true = reference_fn(x)
    y_pred = model.predict(x)
    error = y_pred - y_true
    rmse = float(np.sqrt(np.mean(np.square(error))))
    mae = float(np.mean(np.abs(error)))
    max_abs = float(np.max(np.abs(error)))
    return {
        "rmse": rmse,
        "mae": mae,
        "max_abs": max_abs,
        "iterations": iteration,
        "checkpoint": str(ckpt_path),
    }


__all__ = [
    "evaluate_model",
    "load_trained_model",
    "predict",
    "train_model",
]
