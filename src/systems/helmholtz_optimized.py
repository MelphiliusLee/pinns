"""
Definitions for an OPTIMIZED 2D Helmholtz PINN setup.

This configuration uses a wider network and a much denser grid of
collocation points to improve accuracy over the basic setup.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import deepxde as dde
import numpy as np

# --- Domain and Geometry ---
_DOMAIN_MIN = np.array([0.0, 0.0])
_DOMAIN_MAX = np.array([1.0, 1.0])
_GEOMETRY = dde.geometry.Rectangle(_DOMAIN_MIN, _DOMAIN_MAX)

# --- PDE Parameters ---
_MODE_NUMBER = 2
_WAVENUMBER = 2.0 * np.pi * _MODE_NUMBER
_WAVELENGTH = 1.0 / _MODE_NUMBER

# --- Optimized Training Hyperparameters ---
# Denser grid for training (100x100 = 10000 points)
_PRECISION_TRAIN = 50
# Wider network architecture
_NUM_DENSE_LAYERS = 8
_NUM_DENSE_NODES = 256

# --- Basic Hyperparameters (largely unchanged) ---
_PRECISION_TEST = 30  # For testing/validation set
_HARD_CONSTRAINT = True
_LEARNING_RATE = 1.0e-3
_ACTIVATION = "sin"

_HX_TRAIN = _WAVELENGTH / _PRECISION_TRAIN
_HX_TEST = _WAVELENGTH / _PRECISION_TEST

_NX_TRAIN = int(1.0 / _HX_TRAIN)
_NX_TEST = int(1.0 / _HX_TEST)

# Total number of training points
_NUM_DOMAIN = _NX_TRAIN**2
_NUM_BOUNDARY = 4 * _NX_TRAIN
_NUM_TEST = _NX_TEST**2

# Backend-agnostic sin function
_SIN = dde.backend.sin


def geometry() -> dde.geometry.Rectangle:
    return _GEOMETRY


def wavenumber() -> float:
    return _WAVENUMBER


def source_term(x: np.ndarray) -> np.ndarray:
    """Computes the source term f(x, y) for the PDE."""
    return (_WAVENUMBER**2) * _SIN(_WAVENUMBER * x[:, 0:1]) * _SIN(
        _WAVENUMBER * x[:, 1:2]
    )


def pde(x: np.ndarray, y: np.ndarray) -> List[np.ndarray]:
    """Defines the Helmholtz residual: Δu + k²u + f = 0."""
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    dy_yy = dde.grad.hessian(y, x, i=1, j=1)

    # JAX backend can have an extra leading dimension
    if dde.backend.backend_name == "jax":
        y = y[0]
        dy_xx = dy_xx[0]
        dy_yy = dy_yy[0]

    # The PDE is formulated as: -Δu - k²u - source = 0
    source = source_term(x)
    return [-dy_xx - dy_yy - (_WAVENUMBER**2) * y - source]


def boundary(_x: np.ndarray, on_boundary: bool) -> bool:
    """Identifies points on the boundary."""
    return on_boundary


def dirichlet_target(x: np.ndarray) -> np.ndarray:
    """Returns the zero-Dirichlet boundary condition target."""
    return np.zeros((x.shape[0], 1))


def reference_solution(x: np.ndarray) -> np.ndarray:
    """The analytical solution to the problem."""
    return np.sin(_WAVENUMBER * x[:, 0:1]) * np.sin(_WAVENUMBER * x[:, 1:2])


def output_transform(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Enforces hard boundary constraints by scaling the network output."""
    envelope = x[:, 0:1] * (1.0 - x[:, 0:1]) * x[:, 1:2] * (1.0 - x[:, 1:2])
    return envelope * y


def initial_conditions() -> List[dde.icbc.IC]:
    return []


def boundary_conditions() -> List[dde.icbc.DirichletBC]:
    """Returns the list of boundary conditions (empty if using hard constraints)."""
    if _HARD_CONSTRAINT:
        return []
    return [dde.icbc.DirichletBC(_GEOMETRY, dirichlet_target, boundary)]


def create_data() -> dde.data.PDE:
    """Creates the PDE data object for training."""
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
    """Creates the fully-connected neural network."""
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


# Expose public functions and variables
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
