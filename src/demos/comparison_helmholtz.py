# Python script skeleton

"""
Comparison of a classical FDM solver and an OPTIMIZED PINN
for the Helmholtz equation.

This script uses an optimized PINN configuration and an early stopping
strategy to efficiently train a more accurate model.

It performs the following steps:
1.  Trains a single, optimized PINN model, stopping early if loss stagnates.
2.  Solves the Helmholtz equation using the classical Finite Difference Method (FDM).
3.  Calculates the analytical reference solution.
4.  Compares the methods based on accuracy (L2 error, max error).
5.  Generates and saves a 2x2 plot (`helmholtz_comparison_optimized.png`)
    showing the solutions and their corresponding error maps.
"""
import sys
import time
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import deepxde as dde

# Fix Python path to allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# --- Use the Optimized PINN Configuration ---
from src.systems.helmholtz_optimized import build_model, reference_solution, _DOMAIN_MIN, _DOMAIN_MAX
from src.systems.deepxde_workflow import train_model, predict
from src.classical_solvers.helmholtz_solver import solve_helmholtz_fdm
from src.util.checkpointing import latest_checkpoint

# --- Configuration ---
MODEL_NAME = "helmholtz_optimized_v1"
CHECKPOINT_DIR = Path("checkpoints")
RUN_ROOT_DIR = Path("runs")
GRID_RESOLUTION = 256  # For both FDM and PINN evaluation

# PINN Training Hyperparameters
# Max iterations, but EarlyStopping will likely stop it sooner.
PINN_MAX_TRAINING_ITERATIONS = 50000


def get_model_factory():
    """Returns a factory function for creating a new, optimized PINN model."""
    # The architecture/hyperparameters are now defined in helmholtz_optimized.py
    return lambda: build_model()


def ensure_trained_pinn_model():
    """
    Trains an optimized PINN model if it doesn't already exist.
    Uses an EarlyStopping callback to finish training when loss plateaus.
    """
    model_checkpoint_dir = CHECKPOINT_DIR / MODEL_NAME
    
    if latest_checkpoint(model_checkpoint_dir) is None:
        print(f"--- No checkpoint found. Training optimized PINN model: {MODEL_NAME} ---")
        
        # Set up Early Stopping
        # Stop training if the test loss does not improve for 2000 steps.
        early_stopping = dde.callbacks.EarlyStopping(patience=2000)
        
        # Set the seed for reproducibility
        dde.config.set_random_seed(42)
        
        train_model(
            model_factory=get_model_factory(),
            iterations=PINN_MAX_TRAINING_ITERATIONS,
            checkpoint_dir=model_checkpoint_dir,
            run_root=(RUN_ROOT_DIR / MODEL_NAME),
            callbacks=[early_stopping], # Pass the callback here
            plot=False
        )
        print(f"--- Finished Training ---")
    else:
        print(f"Found existing checkpoint for optimized PINN: {MODEL_NAME}.")
        
    return model_checkpoint_dir


def main():
    """Main function to run the full comparison."""
    print("--- Starting Optimized Comparison Script ---")
    
    # 1. Ensure a trained PINN model is available
    pinn_checkpoint_dir = ensure_trained_pinn_model()

    # 2. Define the evaluation grid
    print("Setting up evaluation grid...")
    xmin, ymin = _DOMAIN_MIN
    xmax, ymax = _DOMAIN_MAX
    x = np.linspace(xmin, xmax, GRID_RESOLUTION)
    y = np.linspace(ymin, ymax, GRID_RESOLUTION)
    eval_points = np.vstack((np.meshgrid(x, y)[0].ravel(), np.meshgrid(x, y)[1].ravel())).T
    
    # 3. Get all three solutions
    print("\nCalculating all solutions...")
    u_ref = reference_solution(eval_points).reshape(GRID_RESOLUTION, GRID_RESOLUTION)
    _, _, u_fdm = solve_helmholtz_fdm(grid_resolution=GRID_RESOLUTION)
    u_pinn = predict(
        model_factory=get_model_factory(),
        checkpoint_dir=pinn_checkpoint_dir,
        x=eval_points
    ).reshape(GRID_RESOLUTION, GRID_RESOLUTION)
    print("...done.")

    # 4. Calculate Errors
    err_fdm = u_fdm - u_ref
    err_pinn = u_pinn - u_ref
    
    l2_error_fdm = np.linalg.norm(err_fdm) / np.linalg.norm(u_ref)
    l2_error_pinn = np.linalg.norm(err_pinn) / np.linalg.norm(u_ref)

    max_error_fdm = np.max(np.abs(err_fdm))
    max_error_pinn = np.max(np.abs(err_pinn))
    
    # 5. Print Metrics Summary
    print("\n--- Optimized Comparison Summary ---")
    print(f"| Method      | L2 Relative Error | Max Absolute Error |")
    print(f"|-------------|-------------------|--------------------|")
    print(f"| FDM         | {l2_error_fdm:^17.5e} | {max_error_fdm:^18.5e} |")
    print(f"| PINN (Opt.) | {l2_error_pinn:^17.5e} | {max_error_pinn:^18.5e} |")
    print("------------------------------------\n")

    # 6. Generate Plots
    print("Generating plots...")
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    plt.suptitle("Optimized PINN vs. FDM Comparison", fontsize=16)
    
    sol_vmin, sol_vmax = u_ref.min(), u_ref.max()
    err_vmax = max(max_error_fdm, max_error_pinn)

    # Top Row: Solutions
    ax1 = axes[0, 0]
    im1 = ax1.imshow(u_fdm, extent=[xmin, xmax, ymin, ymax], cmap='viridis', origin='lower', vmin=sol_vmin, vmax=sol_vmax)
    ax1.set_title(f"FDM Solution (L2 err: {l2_error_fdm:.2e})")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04).set_label("u(x,y)")

    ax2 = axes[0, 1]
    im2 = ax2.imshow(u_pinn, extent=[xmin, xmax, ymin, ymax], cmap='viridis', origin='lower', vmin=sol_vmin, vmax=sol_vmax)
    ax2.set_title(f"PINN Solution (L2 err: {l2_error_pinn:.2e})")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04).set_label("u(x,y)")
    
    # Bottom Row: Errors
    ax3 = axes[1, 0]
    im3 = ax3.imshow(np.abs(err_fdm), extent=[xmin, xmax, ymin, ymax], cmap='inferno', origin='lower', vmin=0, vmax=err_vmax)
    ax3.set_title(f"FDM Absolute Error (Max: {max_error_fdm:.2e})")
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04).set_label("|error|")
    
    ax4 = axes[1, 1]
    im4 = ax4.imshow(np.abs(err_pinn), extent=[xmin, xmax, ymin, ymax], cmap='inferno', origin='lower', vmin=0, vmax=err_vmax)
    ax4.set_title(f"PINN Absolute Error (Max: {max_error_pinn:.2e})")
    fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04).set_label("|error|")

    for ax in axes.flat:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_filename = "helmholtz_comparison_optimized.png"
    plt.savefig(output_filename)
    print(f"Plots saved to {output_filename}")
    print("\nNote: I was unable to rename 'src/systems/helmholtz.py'. You may wish to rename it to 'helmholtz_basic.py' manually.")

if __name__ == "__main__":
    main()
