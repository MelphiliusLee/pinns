import numpy as np
import torch
import torch.nn as nn


class DirichletBoundaryLayer(nn.Module):
    """Enforce zero Dirichlet boundary conditions on a chosen coordinate.

    The layer wraps the raw neural network output with a multiplicative mask
    of the form ``(\hat{x})(1-\hat{x})`` where ``\hat{x}`` is the normalised
    coordinate. This guarantees that the solution is zero at the lower and
    upper bounds of the chosen coordinate, which is a common physics-informed
    inductive bias for PDEs with homogeneous boundary conditions.
    """

    def __init__(self, coordinate_index: int = 0, lower_bound: float = 0.0, upper_bound: float = 1.0):
        super().__init__()
        if lower_bound >= upper_bound:
            raise ValueError("lower_bound must be strictly less than upper_bound")
        self.coordinate_index = coordinate_index
        self.register_buffer("lower_bound", torch.tensor(lower_bound, dtype=torch.float32))
        self.register_buffer("upper_bound", torch.tensor(upper_bound, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor, raw_output: torch.Tensor) -> torch.Tensor:
        coord = inputs[..., self.coordinate_index : self.coordinate_index + 1]
        span = self.upper_bound - self.lower_bound
        scaled = (coord - self.lower_bound) / span
        mask = scaled * (1.0 - scaled)
        return mask * raw_output


class SimpleMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, enforce_boundary: bool = True, coordinate_index: int = 0,
                 lower_bound: float = 0.0, upper_bound: float = 1.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
        self.physics_layer = None
        if enforce_boundary:
            self.physics_layer = DirichletBoundaryLayer(
                coordinate_index=coordinate_index,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
            )

    def forward(self, x):
        raw = self.layers(x)
        if self.physics_layer is not None:
            raw = self.physics_layer(x, raw)
        return raw


model = SimpleMLP(in_dim=2, hidden_dim=64, out_dim=1)
print(model)
