from pathlib import Path
import re
from typing import Dict, Optional, Tuple

import deepxde as dde
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints" / "simple_ode"
_CKPT_PATTERN = re.compile(r"ckpt_(\d+)(\..+)$")

geometry = dde.geometry.TimeDomain(0, 10)


def ode_system(x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """Return PDE residuals for the 1D input / 2D output oscillator system.

    Parameters
    ----------
    x : np.ndarray
        Input coordinates with shape (N, 1) representing the 1D time domain.
    y : np.ndarray
        Network outputs with shape (N, 2) holding the 2D state variables.
    """
    y1, y2 = y[:, 0:1], y[:, 1:]
    dy1_x = dde.grad.jacobian(y, x, i=0)
    dy2_x = dde.grad.jacobian(y, x, i=1)
    return [dy1_x - y2, dy2_x + y1]


def boundary(x, on_initial) -> bool:
    return dde.utils.isclose(x[0], 0)


def initial_condition() -> list[dde.icbc.IC]:
    ic1 = dde.icbc.IC(geometry, lambda x: 0, boundary, component=0)
    ic2 = dde.icbc.IC(geometry, lambda x: 1, boundary, component=1)
    return [ic1, ic2]


def func(x):
    return np.hstack((np.sin(x), np.cos(x)))


def data():
    return dde.data.PDE(
        geometry,
        ode_system,
        initial_condition(),
        35,
        2,
        solution=func,
        num_test=100,
    )


def net():
    layer_size = [1] + [50] * 3 + [2]
    activation = "tanh"
    initializer = "Glorot uniform"
    return dde.maps.FNN(layer_size, activation, initializer)


def model():
    model = dde.Model(data(), net())
    model.compile("adam", lr=0.001)
    return model


def _parse_iteration_from_name(name: str) -> Optional[int]:
    match = _CKPT_PATTERN.match(name)
    return int(match.group(1)) if match else None


def _latest_checkpoint() -> Optional[tuple[int, Path]]:
    if not CHECKPOINT_DIR.exists():
        return None
    latest: Optional[tuple[int, Path]] = None
    for path in CHECKPOINT_DIR.iterdir():
        if not path.is_file():
            continue
        iteration = _parse_iteration_from_name(path.name)
        if iteration is None:
            continue
        if latest is None or iteration > latest[0]:
            latest = (iteration, path)
    return latest


def _restore_latest_checkpoint(mod: dde.Model) -> int:
    latest = _latest_checkpoint()
    if latest is None:
        return 0
    iteration, path = latest
    mod.restore(str(path))
    mod.train_state.iteration = iteration
    return iteration


def _save_checkpoint(mod: dde.Model) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    temp_prefix = CHECKPOINT_DIR / "tmp_simple_ode"
    saved_path = Path(mod.save(str(temp_prefix)))
    suffix = ''.join(saved_path.suffixes)
    iteration = mod.train_state.iteration
    target = CHECKPOINT_DIR / f"ckpt_{iteration}{suffix}"
    if target.exists():
        target.unlink()
    saved_path.rename(target)
    return target


def _resolve_checkpoint_path(checkpoint_path: Optional[str]) -> Path:
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        return path
    latest = _latest_checkpoint()
    if latest is None:
        raise FileNotFoundError("No checkpoints available. Train a model first.")
    return latest[1]


def load_trained_model(checkpoint_path: Optional[str] = None) -> Tuple[dde.Model, Path, int]:
    mod = model()
    ckpt_path = _resolve_checkpoint_path(checkpoint_path)
    mod.restore(str(ckpt_path))
    iteration = _parse_iteration_from_name(ckpt_path.name) or 0
    mod.train_state.iteration = iteration
    return mod, ckpt_path, iteration


def inference(x: np.ndarray, checkpoint_path: Optional[str] = None) -> np.ndarray:
    model_instance, _, _ = load_trained_model(checkpoint_path)
    return model_instance.predict(x)


def evaluate(checkpoint_path: Optional[str] = None, num_points: int = 200) -> Dict[str, object]:
    model_instance, ckpt_path, iteration = load_trained_model(checkpoint_path)
    x = np.linspace(float(geometry.l), float(geometry.r), num_points)[:, None]
    y_true = func(x)
    y_pred = model_instance.predict(x)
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


def train(iterations: int = 20000, resume: bool = True) -> Path:
    mod = model()
    if resume:
        _restore_latest_checkpoint(mod)
    loss_history, train_state = mod.train(iterations=iterations)
    checkpoint_path = _save_checkpoint(mod)
    dde.saveplot(loss_history, train_state, issave=True, isplot=True)
    return checkpoint_path


if __name__ == "__main__":
    print(evaluate(checkpoint_path="checkpoints/simple_ode/ckpt_20000.pt"))
