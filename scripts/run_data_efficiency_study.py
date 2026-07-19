#!/usr/bin/env python3
"""
Data Efficiency Study: Compare PINN and DDNN performance across different dataset sizes.

This script systematically varies the number of training points and measures
the resulting accuracy for both methods.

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
    print("DATA EFFICIENCY STUDY")
    print("="*60)

    # Generate ground truth
    generator = SchrodingerDataGenerator(N_grid=10000)
    qho_data = generator.quantum_harmonic_oscillator(omega=1.0, n_states=1, x_max=10.0, N_grid=10000)
    x_exact = qho_data[0]['x']
    psi_exact = qho_data[0]['psi']
    E_exact = qho_data[0]['E']

    # Vary data sizes
    N_values = [50, 100, 500, 1000, 5000]

    results = []

    for N in N_values:
        print(f"
--- N = {N} ---")

        # PINN
        x_colloc = generator.generate_collocation_points((-10, 10), N, 'uniform', 42)
        x_norm = np.linspace(-10, 10, 10000)

        pinn = PINN([64, 64, 64, 64], 'sine', (-10, 10))
        pinn_trainer = SchrodingerPINNTrainer(pinn, potential_to_torch(potential_qho), str(device))
        pinn_trainer.train(x_colloc, x_norm, epochs=10000, lr=1e-3, lr_decay_step=2000,
                           lr_decay_factor=0.5, print_interval=9999, early_stopping_patience=3000)

        psi_pinn = pinn_trainer.predict(x_exact)
        E_pinn = pinn.get_energy().item()

        pinn_err = SchrodingerMetrics.eigenvalue_relative_error(E_pinn, E_exact)
        pinn_l2 = SchrodingerMetrics.wavefunction_l2_error(psi_pinn, psi_exact, x_exact)

        # DDNN
        x_train, psi_train = generator.subsample_for_ddnn(x_exact, psi_exact, N, 42)

        ddnn = DDNN([64, 64, 64, 64], 'tanh', (-10, 10))
        ddnn_trainer = SchrodingerDDNNTrainer(ddnn, str(device))
        ddnn_trainer.train(x_train, psi_train, epochs=10000, lr=1e-3, batch_size=min(32, N),
                           lr_decay_step=2000, lr_decay_factor=0.5, print_interval=9999,
                           early_stopping_patience=2000)

        psi_ddnn = ddnn_trainer.predict(x_exact)
        E_ddnn = ddnn_trainer.compute_energy(x_exact, potential_qho)

        ddnn_err = SchrodingerMetrics.eigenvalue_relative_error(E_ddnn, E_exact)
        ddnn_l2 = SchrodingerMetrics.wavefunction_l2_error(psi_ddnn, psi_exact, x_exact)

        results.append({
            'N': N,
            'PINN_E_error': pinn_err,
            'PINN_L2_error': pinn_l2,
            'DDNN_E_error': ddnn_err,
            'DDNN_L2_error': ddnn_l2,
            'PINN_E': E_pinn,
            'DDNN_E': E_ddnn,
            'Exact_E': E_exact
        })

        print(f"  PINN: E_err={pinn_err:.2e}, L2_err={pinn_l2:.2e}")
        print(f"  DDNN: E_err={ddnn_err:.2e}, L2_err={ddnn_l2:.2e}")

    # Save results
    df = pd.DataFrame(results)
    output_dir = Path('../experiments/results/data_efficiency')
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'results.csv', index=False)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].loglog(df['N'], df['PINN_E_error'], 'bo-', label='PINN', markersize=8)
    axes[0].loglog(df['N'], df['DDNN_E_error'], 'rs-', label='DDNN', markersize=8)
    axes[0].set_xlabel('Number of Points')
    axes[0].set_ylabel('Eigenvalue Relative Error')
    axes[0].set_title('Data Efficiency: Eigenvalue Error')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].loglog(df['N'], df['PINN_L2_error'], 'bo-', label='PINN', markersize=8)
    axes[1].loglog(df['N'], df['DDNN_L2_error'], 'rs-', label='DDNN', markersize=8)
    axes[1].set_xlabel('Number of Points')
    axes[1].set_ylabel('Wave Function L2 Error')
    axes[1].set_title('Data Efficiency: Wave Function Error')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'data_efficiency.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"
Results saved to: {output_dir}")


if __name__ == '__main__':
    main()
