#!/usr/bin/env python3
"""
Run DDNN experiments from configuration file.

Usage:
    python run_ddnn_experiments.py --config experiments/configs/ddnn_qho.yaml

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

from src.ddnns.ddnn_model import DDNN, SchrodingerDDNNTrainer
from src.data_generation.generator import SchrodingerDataGenerator
from src.evaluation.metrics import SchrodingerMetrics
from src.utils import set_seed, get_device, potential_qho, potential_isw, potential_qao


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
    parser = argparse.ArgumentParser(description='Run DDNN experiment')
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

    print(f"\n{'='*60}")
    print(f"DDNN Experiment: {config['experiment_name']}")
    print(f"Potential: {potential_name}")
    print(f"Quantum Number: n={config['quantum_number']}")
    print(f"{'='*60}")

    # Generate exact solution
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

    # Subsample training data
    x_train, psi_train = SchrodingerDataGenerator.subsample_for_ddnn(
        x_exact, psi_exact,
        N=config['data']['N_train'],
        seed=args.seed
    )

    # Add noise if specified
    if config['data'].get('noise_level', 0.0) > 0:
        psi_train = SchrodingerDataGenerator.add_gaussian_noise(
            psi_train,
            sigma=config['data']['noise_level'],
            seed=args.seed
        )
        print(f"Added noise: \u03c3 = {config['data']['noise_level']}")

    # Validation split
    val_split = config['training'].get('validation_split', 0.2)
    if val_split > 0:
        N_val = config['data'].get('N_val', int(len(x_train) * val_split))
        x_val = x_train[-N_val:]
        psi_val = psi_train[-N_val:]
        x_train = x_train[:-N_val]
        psi_train = psi_train[:-N_val]
    else:
        x_val, psi_val = None, None

    print(f"Training samples: {len(x_train)}")
    if x_val is not None:
        print(f"Validation samples: {len(x_val)}")

    # Initialize model
    domain = tuple(config['domain'])
    model = DDNN(
        hidden_layers=config['model']['hidden_layers'],
        activation=config['model']['activation'],
        domain=domain
    )

    # Initialize trainer
    trainer = SchrodingerDDNNTrainer(
        model=model,
        device=str(device)
    )

    # Train
    history = trainer.train(
        x_train=x_train,
        psi_train=psi_train,
        x_val=x_val,
        psi_val=psi_val,
        epochs=config['training']['epochs'],
        lr=config['training']['lr'],
        batch_size=config['training']['batch_size'],
        lr_decay_step=config['training']['lr_decay_step'],
        lr_decay_factor=config['training']['lr_decay_factor'],
        print_interval=config['training']['print_interval'],
        early_stopping_patience=config['training']['early_stopping_patience']
    )

    # Predict on full grid
    psi_pred = trainer.predict(x_exact)

    # Compute energy via Rayleigh quotient
    E_pred = trainer.compute_energy(x_exact, potential_fn)

    # Evaluate
    metrics = SchrodingerMetrics.compute_all_metrics(
        psi_pred, psi_exact, x_exact, E_pred, E_exact
    )

    SchrodingerMetrics.print_metrics(metrics, f"DDNN Results - {potential_name}")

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
