#!/usr/bin/env python3
"""
Generate all datasets for the PINN-DDNN Schrodinger benchmark.

This script generates:
  - Exact solutions for ISW and QHO
  - FDM numerical solutions for QAO
  - Collocation points for PINN training
  - Subsampled datasets for DDNN training
  - Noisy variants for robustness testing

Usage:
    python generate_all_datasets.py [--output_dir ./datasets/raw]

Author: Research Team
Date: 2026-07-19
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import numpy as np
import pandas as pd
from src.data_generation.generator import SchrodingerDataGenerator


def main():
    parser = argparse.ArgumentParser(description='Generate all benchmark datasets')
    parser.add_argument('--output_dir', type=str, default='./datasets/raw', help='Output directory')
    parser.add_argument('--N_grid', type=int, default=10000, help='Grid resolution')
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print(f"{'='*60}")
    print("GENERATING ALL BENCHMARK DATASETS")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir}")
    print(f"Grid resolution: N={args.N_grid}")
    print()

    generator = SchrodingerDataGenerator(N_grid=args.N_grid)

    # ============================================================
    # 1. INFINITE SQUARE WELL (ISW)
    # ============================================================
    print("1. Infinite Square Well (ISW)")
    print("-" * 40)

    isw_data = generator.infinite_square_well(L=1.0, n_states=5, N_grid=args.N_grid)
    generator.save_to_csv(isw_data, 'ISW', output_dir)

    # Collocation points
    for N in [100, 500, 1000, 5000]:
        for sampling in ['uniform', 'LHS']:
            x_colloc = generator.generate_collocation_points(
                domain=(0.0, 1.0), N=N, sampling=sampling, seed=42
            )
            df = pd.DataFrame({'x': x_colloc, 'sampling': sampling})
            df.to_csv(os.path.join(output_dir, f'ISW_collocation_N{N}_{sampling}.csv'), index=False)
            print(f"  Collocation N={N} ({sampling}) saved")

    # DDNN training data
    for n in range(1, 3):
        x_full = isw_data[n]['x']
        psi_full = isw_data[n]['psi']
        for N in [50, 100, 500, 1000, 5000]:
            x_train, psi_train = generator.subsample_for_ddnn(x_full, psi_full, N, seed=42)
            df = pd.DataFrame({
                'x': x_train,
                'psi_real': psi_train,
                'psi_imag': np.zeros(N),
                'quantum_number_n': n
            })
            df.to_csv(os.path.join(output_dir, f'ISW_n{n}_DDNN_train_N{N}.csv'), index=False)
            print(f"  DDNN train n={n}, N={N} saved")

    print()

    # ============================================================
    # 2. QUANTUM HARMONIC OSCILLATOR (QHO)
    # ============================================================
    print("2. Quantum Harmonic Oscillator (QHO)")
    print("-" * 40)

    qho_data = generator.quantum_harmonic_oscillator(
        omega=1.0, n_states=5, x_max=10.0, N_grid=args.N_grid
    )
    generator.save_to_csv(qho_data, 'QHO', output_dir)

    # Collocation points
    for N in [100, 500, 1000, 5000]:
        for sampling in ['uniform', 'LHS']:
            x_colloc = generator.generate_collocation_points(
                domain=(-10.0, 10.0), N=N, sampling=sampling, seed=42
            )
            df = pd.DataFrame({'x': x_colloc, 'sampling': sampling})
            df.to_csv(os.path.join(output_dir, f'QHO_collocation_N{N}_{sampling}.csv'), index=False)
            print(f"  Collocation N={N} ({sampling}) saved")

    # DDNN training data
    for n in range(3):
        x_full = qho_data[n]['x']
        psi_full = qho_data[n]['psi']
        for N in [50, 100, 500, 1000, 5000]:
            x_train, psi_train = generator.subsample_for_ddnn(x_full, psi_full, N, seed=42)
            df = pd.DataFrame({
                'x': x_train,
                'psi_real': psi_train,
                'psi_imag': np.zeros(N),
                'quantum_number_n': n
            })
            df.to_csv(os.path.join(output_dir, f'QHO_n{n}_DDNN_train_N{N}.csv'), index=False)
            print(f"  DDNN train n={n}, N={N} saved")

    # Noisy datasets
    for sigma in [0.01, 0.02, 0.05, 0.1]:
        psi_noisy = generator.add_gaussian_noise(qho_data[0]['psi'], sigma, seed=42)
        df = pd.DataFrame({
            'x': qho_data[0]['x'],
            'psi_clean': qho_data[0]['psi'],
            'psi_noisy': psi_noisy,
            'noise_sigma': sigma,
            'quantum_number_n': 0
        })
        df.to_csv(os.path.join(output_dir, f'QHO_n0_noisy_sigma{sigma}.csv'), index=False)
        print(f"  Noisy sigma={sigma} saved")

    print()

    # ============================================================
    # 3. QUARTIC ANHARMONIC OSCILLATOR (QAO)
    # ============================================================
    print("3. Quartic Anharmonic Oscillator (QAO)")
    print("-" * 40)

    qao_data = generator.anharmonic_oscillator(
        lam=0.1, n_states=5, x_max=10.0, N_grid=args.N_grid
    )
    generator.save_to_csv(qao_data, 'QAO', output_dir)

    # Collocation points
    for N in [100, 500, 1000, 5000]:
        for sampling in ['uniform', 'LHS']:
            x_colloc = generator.generate_collocation_points(
                domain=(-10.0, 10.0), N=N, sampling=sampling, seed=42
            )
            df = pd.DataFrame({'x': x_colloc, 'sampling': sampling})
            df.to_csv(os.path.join(output_dir, f'QAO_collocation_N{N}_{sampling}.csv'), index=False)
            print(f"  Collocation N={N} ({sampling}) saved")

    # DDNN training data
    for n in range(3):
        x_full = qao_data[n]['x']
        psi_full = qao_data[n]['psi']
        for N in [50, 100, 500, 1000, 5000]:
            x_train, psi_train = generator.subsample_for_ddnn(x_full, psi_full, N, seed=42)
            df = pd.DataFrame({
                'x': x_train,
                'psi_real': psi_train,
                'psi_imag': np.zeros(N),
                'quantum_number_n': n
            })
            df.to_csv(os.path.join(output_dir, f'QAO_n{n}_DDNN_train_N{N}.csv'), index=False)
            print(f"  DDNN train n={n}, N={N} saved")

    print()
    print(f"{'='*60}")
    print("ALL DATASETS GENERATED SUCCESSFULLY")
    print(f"{'='*60}")
    print(f"Total files in {output_dir}: {len(os.listdir(output_dir))}")


if __name__ == '__main__':
    main()
