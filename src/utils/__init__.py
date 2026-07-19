"""
Utility functions for the PINN-DDNN Schrodinger project.

Author: Research Team
Date: 2026-07-19
"""

import numpy as np
import torch
import json
import yaml
from typing import Dict, Any
import os


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Get the best available device."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_config(config_path: str) -> Dict[str, Any]:
    """Load experiment configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_config(config: Dict[str, Any], output_path: str):
    """Save experiment configuration to YAML file."""
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def create_experiment_dir(base_dir: str, experiment_name: str) -> str:
    """Create timestamped experiment directory."""
    from datetime import datetime
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, 'logs'), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, 'figures'), exist_ok=True)
    return exp_dir


def potential_isw(x: np.ndarray, L: float = 1.0) -> np.ndarray:
    """Infinite Square Well potential (0 inside, infinity outside)."""
    V = np.zeros_like(x)
    V[(x <= 0) | (x >= L)] = 1e10  # Large value for numerical stability
    return V


def potential_qho(x: np.ndarray, omega: float = 1.0) -> np.ndarray:
    """Quantum Harmonic Oscillator potential: V = 1/2 * omega^2 * x^2."""
    return 0.5 * omega**2 * x**2


def potential_qao(x: np.ndarray, lam: float = 0.1) -> np.ndarray:
    """Quartic Anharmonic Oscillator potential: V = 1/2 * x^2 + lambda * x^4."""
    return 0.5 * x**2 + lam * x**4


def potential_to_torch(potential_fn):
    """Convert numpy potential function to torch-compatible function."""
    def torch_potential(x):
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
            V_np = potential_fn(x_np)
            return torch.tensor(V_np, dtype=torch.float32, device=x.device)
        return potential_fn(x)
    return torch_potential
