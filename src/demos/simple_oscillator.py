"""Demo script for training and evaluating the simple harmonic oscillator PINN."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.systems.deepxde_workflow import (
    evaluate_model,
    load_trained_model,
    predict,
    train_model,
)
from src.systems.oscillator import (
    build_model,
    evaluation_domain,
    reference_solution,
)

EXPERIMENT_NAME = "simple_oscillator"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / EXPERIMENT_NAME
RUN_ROOT = PROJECT_ROOT / "data" / EXPERIMENT_NAME
CHECKPOINT_PREFIX = "ckpt"


def train(
    iterations: int = 10000,
    resume: bool = True,
    plot: bool = True,
) -> Tuple[Path, Dict[str, Path]]:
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
    return load_trained_model(
        build_model,
        CHECKPOINT_DIR,
        checkpoint_path=checkpoint_path,
    )


def inference(x: np.ndarray, checkpoint_path: Optional[str] = None) -> np.ndarray:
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
    checkpoint_path, artifacts = train()
    print(f"Checkpoint saved to {checkpoint_path}")
    print("Artifacts:")
    for key, path in artifacts.items():
        print(f"  {key}: {path}")
    metrics = evaluate()
    print("Evaluation metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
