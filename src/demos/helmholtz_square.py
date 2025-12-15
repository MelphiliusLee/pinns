"""Demo script for training and evaluating the 2D Helmholtz PINN."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys 

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.systems.deepxde_workflow import (
    load_trained_model,
    predict,
    train_model,
)
from src.systems.helmholtz import (
    build_model,
    evaluation_domain,
    reference_solution,
)

EXPERIMENT_NAME = "helmholtz_square"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / EXPERIMENT_NAME
RUN_ROOT = PROJECT_ROOT / "data" / EXPERIMENT_NAME
CHECKPOINT_PREFIX = "ckpt"


def train(
    iterations: int = 5000,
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
    num_points_per_axis: int = 60,
) -> Dict[str, float | int | str]:
    (lower, upper) = evaluation_domain()
    grid_x = np.linspace(lower[0], upper[0], num_points_per_axis)
    grid_y = np.linspace(lower[1], upper[1], num_points_per_axis)
    xx, yy = np.meshgrid(grid_x, grid_y, indexing="ij")
    grid_points = np.column_stack((xx.reshape(-1), yy.reshape(-1)))

    model, ckpt_path, iteration = load_trained_model(
        build_model,
        CHECKPOINT_DIR,
        checkpoint_path=checkpoint_path,
    )
    y_true = reference_solution(grid_points)
    y_pred = model.predict(grid_points)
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
