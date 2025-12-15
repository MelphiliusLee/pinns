"""Definitions for the 2D Helmholtz PINN setup (Dirichlet boundary)."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import deepxde as dde
import numpy as np

_DOMAIN_MIN = np.array([0.0, 0.0])
_DOMAIN_MAX = np.array([1.0, 1.0])
_GEOMETRY = dde.geometry.Rectangle(_DOMAIN_MIN, _DOMAIN_MAX)

_MODE_NUMBER = 2  # matches the reference configuration in DeepXDE demo
_PRECISION_TRAIN = 10
_PRECISION_TEST = 30
_HARD_CONSTRAINT = True

_LEARNING_RATE = 1.0e-3
_NUM_DENSE_LAYERS = 3
_NUM_DENSE_NODES = 150
_ACTIVATION = "sin"

_WAVENUMBER = 2.0 * np.pi * _MODE_NUMBER
_WAVELENGTH = 1.0 / _MODE_NUMBER

_HX_TRAIN = _WAVELENGTH / _PRECISION_TRAIN
_HX_TEST = _WAVELENGTH / _PRECISION_TEST

_NX_TRAIN = int(1.0 / _HX_TRAIN)
_NX_TEST = int(1.0 / _HX_TEST)

_NUM_DOMAIN = _NX_TRAIN**2
_NUM_BOUNDARY = 4 * _NX_TRAIN
_NUM_TEST = _NX_TEST**2

_SIN = dde.backend.sin


def geometry() -> dde.geometry.Rectangle:
    return _GEOMETRY


def wavenumber() -> float:
    return _WAVENUMBER


_SIN = dde.backend.sin


def source_term(x: np.ndarray) -> np.ndarray:
    return (_WAVENUMBER**2) * _SIN(_WAVENUMBER * x[:, 0:1]) * _SIN(
        _WAVENUMBER * x[:, 1:2]
    )


def pde(x: np.ndarray, y: np.ndarray) -> List[np.ndarray]:
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    dy_yy = dde.grad.hessian(y, x, i=1, j=1)

    # JAX backend returns arrays with an extra leading dimension.
    if dde.backend.backend_name == "jax":
        y = y[0]
        dy_xx = dy_xx[0]
        dy_yy = dy_yy[0]

    source = source_term(x)
    return [-dy_xx - dy_yy - (_WAVENUMBER**2) * y - source]


def boundary(_x: np.ndarray, on_boundary: bool) -> bool:
    return on_boundary


def dirichlet_target(x: np.ndarray) -> np.ndarray:
    return np.zeros((x.shape[0], 1))


def reference_solution(x: np.ndarray) -> np.ndarray:
    return np.sin(_WAVENUMBER * x[:, 0:1]) * np.sin(_WAVENUMBER * x[:, 1:2])


def output_transform(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    envelope = x[:, 0:1] * (1.0 - x[:, 0:1]) * x[:, 1:2] * (1.0 - x[:, 1:2])
    return envelope * y


def initial_conditions() -> List[dde.icbc.IC]:
    return []


def boundary_conditions() -> List[dde.icbc.DirichletBC]:
    if _HARD_CONSTRAINT:
        return []
    return [dde.icbc.DirichletBC(_GEOMETRY, dirichlet_target, boundary)]


def create_data() -> dde.data.PDE:
    return dde.data.PDE(
        _GEOMETRY,
        pde,
        boundary_conditions(),
        num_domain=_NUM_DOMAIN,
        num_boundary=_NUM_BOUNDARY,
        solution=reference_solution,
        num_test=_NUM_TEST,
    )


def create_network(num_dense_layers: int, num_dense_nodes: int) -> dde.maps.NeuralNetwork:
    """Creates the neural network map."""
    layer_sizes: Sequence[int] = [2] + [num_dense_nodes] * num_dense_layers + [1]
    network = dde.maps.FNN(layer_sizes, _ACTIVATION, "Glorot uniform")
    if _HARD_CONSTRAINT:
        network.apply_output_transform(output_transform)
    return network


def build_model(
    num_dense_layers: int = _NUM_DENSE_LAYERS,
    num_dense_nodes: int = _NUM_DENSE_NODES,
    learning_rate: float = _LEARNING_RATE,
) -> dde.Model:
    """Builds the DDE model with a configurable network and learning rate."""
    model = dde.Model(create_data(), create_network(num_dense_layers, num_dense_nodes))
    model.compile("adam", lr=learning_rate, metrics=["l2 relative error"])
    return model


def evaluation_domain() -> Tuple[np.ndarray, np.ndarray]:
    return _DOMAIN_MIN, _DOMAIN_MAX


__all__ = [
    "boundary",
    "boundary_conditions",
    "build_model",
    "create_data",
    "create_network",
    "evaluation_domain",
    "geometry",
    "initial_conditions",
    "output_transform",
    "pde",
    "reference_solution",
    "source_term",
    "wavenumber",
]
