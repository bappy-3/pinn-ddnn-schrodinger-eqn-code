#!/usr/bin/env python3
"""
Extrapolation Study: Test model generalization beyond training domain.

Train on [-3, 3], test on [-5, 5] for QHO ground state.

Author: Research Team
Date: 2026-07-19
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from data_generation.generator import SchrodingerDataGenerator
from pinns.pinn_model import PINN, SchrodingerPINNTrainer
from ddnns.ddnn_model import DDNN, SchrodingerDDNNTrainer
from evaluation.metrics import SchrodingerMetrics
from utils import set_seed, get_device, potential_qho, potential_to_torch


def main():
    set_seed(42)
    device = get_device()

    print("="*60)
    print("EXTRAPOLATION STUDY")
    print("="*60)

    # Generate full ground truth
    generator = SchrodingerDataGenerator(N_grid=10000)
    qho_data = generator.quantum_harmonic_oscillator(omega=1.0, n_states=1, x_max=10.0, N_grid=10000)
    x_full = qho_data[0]['x']
    psi_full = qho_data[0]['psi']
    E_exact = qho_data[0]['E']

    # Training domain: [-3, 3]
    # Test domain: [-5, 5]
    train_mask = (x_full >= -3) & (x_full <= 3)
    x_train_domain = x_full[train_mask]
    psi_train_domain = psi_full[train_mask]

    # Interpolation region: [-3, 3]
    # Extrapolation region: [-5, -3) U (3, 5]
    extrap_mask = ((x_full >= -5) & (x_full < -3)) | ((x_full > 3) & (x_full <= 5))
    x_extrap = x_full[extrap_mask]
    psi_extrap = psi_full[extrap_mask]

    # PINN: trained on collocation points in [-3, 3]
    x_colloc = generator.generate_collocation_points((-3, 3), 1000, 'uniform', 42)
    x_norm = np.linspace(-3, 3, 5000)

    pinn = PINN([64, 64, 64, 64], 'sine', (-10, 10))  # Full domain for prediction
    pinn_trainer = SchrodingerPINNTrainer(pinn, potential_to_torch(potential_qho), str(device))
    pinn_trainer.train(x_colloc, x_norm, epochs=10000, lr=1e-3, lr_decay_step=2000,
                       lr_decay_factor=0.5, print_interval=9999, early_stopping_patience=3000)

    psi_pinn_full = pinn_trainer.predict(x_full)
    psi_pinn_interp = psi_pinn_full[train_mask]
    psi_pinn_extrap = psi_pinn_full[extrap_mask]

    # DDNN: trained on subsampled points in [-3, 3]
    x_train, psi_train = generator.subsample_for_ddnn(x_train_domain, psi_train_domain, 500, 42)

    ddnn = DDNN([64, 64, 64, 64], 'tanh', (-10, 10))
    ddnn_trainer = SchrodingerDDNNTrainer(ddnn, str(device))
    ddnn_trainer.train(x_train, psi_train, epochs=10000, lr=1e-3, batch_size=32,
                       lr_decay_step=2000, lr_decay_factor=0.5, print_interval=9999,
                       early_stopping_patience=2000)

    psi_ddnn_full = ddnn_trainer.predict(x_full)
    psi_ddnn_interp = psi_ddnn_full[train_mask]
    psi_ddnn_extrap = psi_ddnn_full[extrap_mask]

    # Compute errors
    pinn_interp_err = SchrodingerMetrics.wavefunction_l2_error(psi_pinn_interp, psi_train_domain, x_train_domain)
    pinn_extrap_err = SchrodingerMetrics.wavefunction_l2_error(psi_pinn_extrap, psi_extrap, x_extrap)

    ddnn_interp_err = SchrodingerMetrics.wavefunction_l2_error(psi_ddnn_interp, psi_train_domain, x_train_domain)
    ddnn_extrap_err = SchrodingerMetrics.wavefunction_l2_error(psi_ddnn_extrap, psi_extrap, x_extrap)

    print(f"
Interpolation Errors (domain [-3, 3]):")
    print(f"  PINN: {pinn_interp_err:.2e}")
    print(f"  DDNN: {ddnn_interp_err:.2e}")

    print(f"
Extrapolation Errors (domain [-5, -3) U (3, 5]):")
    print(f"  PINN: {pinn_extrap_err:.2e}")
    print(f"  DDNN: {ddnn_extrap_err:.2e}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Full domain comparison
    ax = axes[0]
    ax.plot(x_full, psi_full, 'k-', linewidth=2, label='Exact', alpha=0.8)
    ax.plot(x_full, psi_pinn_full, 'b--', linewidth=2, label='PINN', alpha=0.7)
    ax.plot(x_full, psi_ddnn_full, 'r-.', linewidth=2, label='DDNN', alpha=0.7)
    ax.axvline(-3, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(3, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('x')
    ax.set_ylabel('ψ(x)')
    ax.set_title('Extrapolation: Full Domain [-5, 5]')
    ax.legend()
    ax.set_xlim(-5, 5)
    ax.grid(True, alpha=0.3)

    # Extrapolation region zoom
    ax = axes[1]
    ax.semilogy(x_extrap, np.abs(psi_pinn_extrap - psi_extrap), 'b-', label='PINN error', alpha=0.7)
    ax.semilogy(x_extrap, np.abs(psi_ddnn_extrap - psi_extrap), 'r-', label='DDNN error', alpha=0.7)
    ax.set_xlabel('x')
    ax.set_ylabel('|ψ_pred - ψ_exact| (log scale)')
    ax.set_title('Extrapolation Region Error')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_dir = Path('../experiments/results/extrapolation')
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / 'extrapolation_results.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Save results
    results = pd.DataFrame({
        'Method': ['PINN', 'DDNN'],
        'Interpolation_Error': [pinn_interp_err, ddnn_interp_err],
        'Extrapolation_Error': [pinn_extrap_err, ddnn_extrap_err]
    })
    results.to_csv(output_dir / 'results.csv', index=False)

    print(f"
Results saved to: {output_dir}")


if __name__ == '__main__':
    main()
