#!/usr/bin/env python3
"""
Noise Robustness Study: Test model performance under Gaussian noise in training data.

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
    print("NOISE ROBUSTNESS STUDY")
    print("="*60)

    # Generate ground truth
    generator = SchrodingerDataGenerator(N_grid=10000)
    qho_data = generator.quantum_harmonic_oscillator(omega=1.0, n_states=1, x_max=10.0, N_grid=10000)
    x_exact = qho_data[0]['x']
    psi_exact = qho_data[0]['psi']
    E_exact = qho_data[0]['E']

    # Noise levels
    noise_levels = [0.0, 0.01, 0.02, 0.05, 0.1]

    results = []

    for sigma in noise_levels:
        print(f"
--- Noise σ = {sigma} ---")

        # PINN (uses collocation points, noise affects less)
        x_colloc = generator.generate_collocation_points((-10, 10), 1000, 'uniform', 42)
        x_norm = np.linspace(-10, 10, 10000)

        pinn = PINN([64, 64, 64, 64], 'sine', (-10, 10))
        pinn_trainer = SchrodingerPINNTrainer(pinn, potential_to_torch(potential_qho), str(device))
        pinn_trainer.train(x_colloc, x_norm, epochs=10000, lr=1e-3, lr_decay_step=2000,
                           lr_decay_factor=0.5, print_interval=9999, early_stopping_patience=3000)

        E_pinn = pinn.get_energy().item()
        pinn_err = SchrodingerMetrics.eigenvalue_relative_error(E_pinn, E_exact)

        # DDNN with noisy data
        x_train, psi_train = generator.subsample_for_ddnn(x_exact, psi_exact, 1000, 42)
        if sigma > 0:
            psi_train = generator.add_gaussian_noise(psi_train, sigma, 42)

        ddnn = DDNN([64, 64, 64, 64], 'tanh', (-10, 10))
        ddnn_trainer = SchrodingerDDNNTrainer(ddnn, str(device))
        ddnn_trainer.train(x_train, psi_train, epochs=10000, lr=1e-3, batch_size=32,
                           lr_decay_step=2000, lr_decay_factor=0.5, print_interval=9999,
                           early_stopping_patience=2000)

        E_ddnn = ddnn_trainer.compute_energy(x_exact, potential_qho)
        ddnn_err = SchrodingerMetrics.eigenvalue_relative_error(E_ddnn, E_exact)

        results.append({
            'sigma': sigma,
            'PINN_E_error': pinn_err,
            'DDNN_E_error': ddnn_err,
            'PINN_E': E_pinn,
            'DDNN_E': E_ddnn,
            'Exact_E': E_exact
        })

        print(f"  PINN: E_err={pinn_err:.2e}")
        print(f"  DDNN: E_err={ddnn_err:.2e}")

    # Save and plot
    df = pd.DataFrame(results)
    output_dir = Path('../experiments/results/noise_robustness')
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'results.csv', index=False)

    plt.figure(figsize=(10, 6))
    plt.semilogy(df['sigma'], df['PINN_E_error'], 'bo-', markersize=8, label='PINN')
    plt.semilogy(df['sigma'], df['DDNN_E_error'], 'rs-', markersize=8, label='DDNN')
    plt.xlabel('Noise Level σ')
    plt.ylabel('Eigenvalue Relative Error')
    plt.title('Noise Robustness: PINN vs DDNN (QHO Ground State)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / 'noise_robustness.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"
Results saved to: {output_dir}")


if __name__ == '__main__':
    main()
