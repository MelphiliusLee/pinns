"""Definitions for the simple harmonic oscillator PINN setup."""
from __future__ import annotations

from typing import List, Tuple

import deepxde as dde
import numpy as np

_TIME_INTERVAL: Tuple[float, float] = (0.0, 10.0)
_GEOMETRY = dde.geometry.TimeDomain(*_TIME_INTERVAL)


def time_interval() -> Tuple[float, float]:
    return _TIME_INTERVAL


def geometry() -> dde.geometry.TimeDomain:
    return _GEOMETRY


def ode_system(x: np.ndarray, y: np.ndarray) -> List[np.ndarray]:
    y1, y2 = y[:, 0:1], y[:, 1:]
    dy1_x = dde.grad.jacobian(y, x, i=0)
    dy2_x = dde.grad.jacobian(y, x, i=1)
    return [dy1_x - y2, dy2_x + y1]


def boundary(x: np.ndarray, on_initial: bool) -> bool:
    return dde.utils.isclose(x[0], _TIME_INTERVAL[0])


def initial_conditions() -> List[dde.icbc.IC]:
    ic1 = dde.icbc.IC(_GEOMETRY, lambda x: 0, boundary, component=0)
    ic2 = dde.icbc.IC(_GEOMETRY, lambda x: 1, boundary, component=1)
    return [ic1, ic2]


def reference_solution(x: np.ndarray) -> np.ndarray:
    return np.hstack((np.sin(x), np.cos(x)))


def create_data() -> dde.data.PDE:
    return dde.data.PDE(
        _GEOMETRY,
        ode_system,
        initial_conditions(),
        35,
        2,
        solution=reference_solution,
        num_test=100,
    )


def create_network() -> dde.maps.NeuralNetwork:
    layer_size = [1] + [50] * 3 + [2]
    activation = "tanh"
    initializer = "Glorot uniform"
    return dde.maps.FNN(layer_size, activation, initializer)


def build_model() -> dde.Model:
    model = dde.Model(create_data(), create_network())
    model.compile("adam", lr=0.001)
    return model


def evaluation_domain() -> Tuple[float, float]:
    return _TIME_INTERVAL


__all__ = [
    "build_model",
    "boundary",
    "create_data",
    "create_network",
    "evaluation_domain",
    "geometry",
    "initial_conditions",
    "ode_system",
    "reference_solution",
    "time_interval",
]
