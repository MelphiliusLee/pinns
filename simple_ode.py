"""Executable demo wiring the simple harmonic oscillator PINN."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from src.systems.oscillator import (
    build_model,
    evaluation_domain,
    reference_solution,
)
from src.systems.deepxde_workflow import (
    evaluate_model,
    load_trained_model,
    predict,
    train_model,
)

EXPERIMENT_NAME = "simple_ode"
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints" / EXPERIMENT_NAME
RUN_ROOT = BASE_DIR / "data" / EXPERIMENT_NAME
CHECKPOINT_PREFIX = "ckpt"


def train(
    iterations: int = 20000,
    resume: bool = True,
    plot: bool = True,
) -> Tuple[Path, Dict[str, Path]]:
    """Train the PINN and return checkpoint/artifact paths."""
    return train_model(
        build_model,
        iterations,
        CHECKPOINT_DIR,
        RUN_ROOT,
        prefix=CHECKPOINT_PREFIX,
        resume=resume,
        plot=plot,
    )


def load_model(checkpoint_path: Optional[str] = None):
    """Build and restore the model for downstream use."""
    return load_trained_model(
        build_model,
        CHECKPOINT_DIR,
        checkpoint_path=checkpoint_path,
    )


def inference(x: np.ndarray, checkpoint_path: Optional[str] = None) -> np.ndarray:
    """Run inference over the provided inputs."""
    return predict(
        build_model,
        CHECKPOINT_DIR,
        x,
        checkpoint_path=checkpoint_path,
    )


def evaluate(
    checkpoint_path: Optional[str] = None,
    num_points: int = 200,
) -> Dict[str, float | int | str]:
    """Evaluate the trained model against the analytical solution."""
    domain = evaluation_domain()
    return evaluate_model(
        build_model,
        CHECKPOINT_DIR,
        reference_solution,
        domain,
        num_points=num_points,
        checkpoint_path=checkpoint_path,
    )


def main() -> None:
    train()


if __name__ == "__main__":
    main()
