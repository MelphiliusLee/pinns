"""
Classical Finite Difference Method (FDM) solver for the 2D Helmholtz equation.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

# Import the problem definition from the existing systems module to ensure
# we are solving the exact same problem.
from src.systems.helmholtz import _WAVENUMBER, _DOMAIN_MIN, _DOMAIN_MAX, source_term

def solve_helmholtz_fdm(grid_resolution: int = 256):
    """
    Solves the 2D Helmholtz equation using the Finite Difference Method
    on a uniform square grid.

    The equation is: Δu + k^2 * u = f(x, y)
    with zero Dirichlet boundary conditions on a square domain.

    Args:
        grid_resolution (int): The number of points in each dimension of the grid.
                               The total number of points will be grid_resolution^2.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: A tuple containing:
            - X (np.ndarray): 2D array of x-coordinates of the grid.
            - Y (np.ndarray): 2D array of y-coordinates of the grid.
            - u (np.ndarray): 2D array representing the solution on the grid.
    """
    k = _WAVENUMBER
    xmin, ymin = _DOMAIN_MIN
    xmax, ymax = _DOMAIN_MAX
    
    # 1. Create the grid
    N = grid_resolution
    x = np.linspace(xmin, xmax, N)
    y = np.linspace(ymin, ymax, N)
    h = x[1] - x[0]  # Grid spacing, assuming dx = dy
    
    X, Y = np.meshgrid(x, y)

    # We only solve for the interior points, as boundary points are 0.
    N_interior = N - 2
    
    if N_interior <= 0:
        raise ValueError("grid_resolution must be at least 3 for FDM solver.")

    # 2. Construct the finite difference matrix A
    # The matrix represents the discretized Laplacian operator (Δ) plus the k^2 term.
    # Using a 5-point stencil for the Laplacian: (u_i-1,j + u_i+1,j + u_i,j-1 + u_i,j+1 - 4*u_i,j) / h^2
    
    n_unknowns = N_interior * N_interior
    
    # Main diagonal: (-4/h^2 + k^2)
    main_diag = np.ones(n_unknowns) * (-4 / h**2 + k**2)
    
    # Off-diagonals for x-derivatives: (1/h^2)
    side_diag = np.ones(n_unknowns - 1) * (1 / h**2)
    # Need to remove connections at the "wrap-around" points of the grid
    side_diag[N_interior-1::N_interior] = 0

    # Off-diagonals for y-derivatives: (1/h^2)
    far_diag = np.ones(n_unknowns - N_interior) * (1 / h**2)

    # Construct the sparse matrix A
    A = sp.diags(
        [far_diag, side_diag, main_diag, side_diag, far_diag],
        [-N_interior, -1, 0, 1, N_interior],
        format="csc"
    )

    # 3. Construct the right-hand side vector b (the source term)
    # We evaluate the source term f(x, y) at each interior grid point.
    f_vec = np.zeros(n_unknowns)
    pts = []
    for j in range(N_interior):
        for i in range(N_interior):
            pts.append([x[i+1], y[j+1]])
    
    # Convert numpy points to a tensor for the source_term function,
    # which expects a backend-specific tensor.
    pts_tensor = torch.from_numpy(np.array(pts)).float()
    f_vals_tensor = source_term(pts_tensor)
    
    # Convert the result back to a numpy array for the FDM solver,
    # negating it to match the equation Au = -f.
    f_vec = -f_vals_tensor.cpu().numpy().flatten()

    # 4. Solve the linear system Au = b
    u_interior_flat = spla.spsolve(A, f_vec)
    
    if np.any(np.isnan(u_interior_flat)) or np.any(np.isinf(u_interior_flat)):
        raise RuntimeError("FDM solver failed. The solution contains NaNs or Infs.")

    # 5. Reshape the solution back into a 2D grid including boundaries
    u = np.zeros((N, N))
    u[1:-1, 1:-1] = u_interior_flat.reshape((N_interior, N_interior))

    return X, Y, u
