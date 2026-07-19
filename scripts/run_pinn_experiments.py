#!/usr/bin/env python3
"""
Run PINN experiments from configuration file.

Usage:
    python run_pinn_experiments.py --config experiments/configs/pinn_qho.yaml

Author: Research Team
Date: 2026-07-19
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import yaml
import numpy as np
import torch
import pandas as pd
from datetime import datetime

from src.pinns.pinn_model import PINN, SchrodingerPINNTrainer
from src.data_generation.generator import SchrodingerDataGenerator
from src.evaluation.metrics import SchrodingerMetrics
from src.utils import set_seed, get_device, potential_qho, potential_isw, potential_qao, potential_to_torch


def load_potential(config):
    """Load potential function based on configuration."""
    potential_type = config['potential']

    if potential_type == 'qho':
        omega = config.get('omega', 1.0)
        return lambda x: potential_qho(x, omega), f"QHO (\u03c9={omega})"
    elif potential_type == 'isw':
        L = config.get('L', 1.0)
        return lambda x: potential_isw(x, L), f"ISW (L={L})"
    elif potential_type == 'qao':
        lam = config.get('lambda', 0.1)
        return lambda x: potential_qao(x, lam), f"QAO (\u03bb={lam})"
    else:
        raise ValueError(f"Unknown potential: {potential_type}")


def main():
    parser = argparse.ArgumentParser(description='Run PINN experiment')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Set seed and device
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # Load potential
    potential_fn, potential_name = load_potential(config)
    potential_fn_torch = potential_to_torch(potential_fn)

    print(f"\n{'='*60}")
    print(f"PINN Experiment: {config['experiment_name']}")
    print(f"Potential: {potential_name}")
    print(f"Quantum Number: n={config['quantum_number']}")
    print(f"{'='*60}")

    # Generate exact solution for comparison
    generator = SchrodingerDataGenerator(N_grid=config['N_grid'])

    if config['potential'] == 'qho':
        exact_data = generator.quantum_harmonic_oscillator(
            omega=config.get('omega', 1.0),
            n_states=config['quantum_number'] + 1,
            x_max=config['domain'][1],
            N_grid=config['N_grid']
        )
    elif config['potential'] == 'isw':
        exact_data = generator.infinite_square_well(
            L=config.get('L', 1.0),
            n_states=config['quantum_number'] + 1,
            N_grid=config['N_grid']
        )
    elif config['potential'] == 'qao':
        exact_data = generator.anharmonic_oscillator(
            lam=config.get('lambda', 0.1),
            n_states=config['quantum_number'] + 1,
            x_max=config['domain'][1],
            N_grid=config['N_grid']
        )

    exact_state = exact_data[config['quantum_number']]
    x_exact = exact_state['x']
    psi_exact = exact_state['psi']
    E_exact = exact_state['E']

    print(f"Exact energy: E = {E_exact:.6f}")

    # Generate collocation points
    domain = tuple(config['domain'])
    x_collocation = SchrodingerDataGenerator.generate_collocation_points(
        domain=domain,
        N=config['collocation']['N'],
        sampling=config['collocation']['sampling'],
        seed=args.seed
    )

    # Generate normalization points
    x_norm = np.linspace(domain[0], domain[1], config['normalization']['N'])

    # Initialize model
    model = PINN(
        hidden_layers=config['model']['hidden_layers'],
        activation=config['model']['activation'],
        domain=domain
    )

    # Initialize trainer
    trainer = SchrodingerPINNTrainer(
        model=model,
        potential_fn=potential_fn_torch,
        device=str(device),
        lambda_pde=config['loss_weights']['lambda_pde'],
        lambda_bc=config['loss_weights']['lambda_bc'],
        lambda_norm=config['loss_weights']['lambda_norm'],
        lambda_ortho=config['loss_weights'].get('lambda_ortho', 0.0)
    )

    # Train
    history = trainer.train(
        x_collocation=x_collocation,
        x_norm=x_norm,
        epochs=config['training']['epochs'],
        lr=config['training']['lr'],
        lr_decay_step=config['training']['lr_decay_step'],
        lr_decay_factor=config['training']['lr_decay_factor'],
        print_interval=config['training']['print_interval'],
        early_stopping_patience=config['training']['early_stopping_patience']
    )

    # Predict
    psi_pred = trainer.predict(x_exact)
    E_pred = model.get_energy().item()

    # Evaluate
    metrics = SchrodingerMetrics.compute_all_metrics(
        psi_pred, psi_exact, x_exact, E_pred, E_exact
    )

    SchrodingerMetrics.print_metrics(metrics, f"PINN Results - {potential_name}")

    # Save results
    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    # Save predictions
    df_pred = pd.DataFrame({
        'x': x_exact,
        'psi_pred': psi_pred,
        'psi_exact': psi_exact,
        'E_pred': E_pred,
        'E_exact': E_exact
    })
    df_pred.to_csv(os.path.join(output_dir, 'predictions.csv'), index=False)

    # Save metrics
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        import json
        json.dump(metrics, f, indent=2)

    # Save model
    if config.get('save_checkpoint', True):
        trainer.save_model(os.path.join(output_dir, 'model.pth'))

    # Save training history
    df_history = pd.DataFrame(history)
    df_history.to_csv(os.path.join(output_dir, 'training_history.csv'), index=False)

    print(f"\nResults saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
