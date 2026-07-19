"""
Data generation utilities for 1D Schrödinger equation benchmarks.

Provides exact analytical solutions and high-accuracy FDM numerical solutions
for three canonical potentials.

Author: Research Team
Date: 2026-07-19
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import hermite
from math import factorial
import pandas as pd
from typing import Dict, Tuple, List


class SchrodingerDataGenerator:
    """
    Generates datasets for 1D Schrödinger equation benchmarks.

    Supports:
        - Infinite Square Well (exact analytical)
        - Quantum Harmonic Oscillator (exact analytical)
        - Quartic Anharmonic Oscillator (FDM numerical)
    """

    def __init__(self, N_grid: int = 10000):
        self.N_grid = N_grid

    @staticmethod
    def infinite_square_well(
        L: float = 1.0,
        n_states: int = 5,
        N_grid: int = 10000
    ) -> Dict[int, Dict]:
        """
        Generate exact solutions for Infinite Square Well.

        V(x) = 0 for 0 < x < L, infinity otherwise

        Args:
            L: Well width
            n_states: Number of states to generate
            N_grid: Number of spatial grid points

        Returns:
            Dictionary keyed by quantum number n
        """
        x = np.linspace(0, L, N_grid)
        results = {}

        for n in range(1, n_states + 1):
            psi = np.sqrt(2/L) * np.sin(n * np.pi * x / L)
            E = (n**2 * np.pi**2) / (2 * L**2)
            V = np.zeros_like(x)

            results[n] = {
                'x': x,
                'psi': psi,
                'V': V,
                'E': E,
                'n': n
            }

        return results

    @staticmethod
    def quantum_harmonic_oscillator(
        omega: float = 1.0,
        n_states: int = 5,
        x_max: float = 10.0,
        N_grid: int = 10000
    ) -> Dict[int, Dict]:
        """
        Generate exact solutions for Quantum Harmonic Oscillator.

        V(x) = 1/2 * omega^2 * x^2

        Args:
            omega: Oscillator frequency
            n_states: Number of states
            x_max: Spatial domain half-width
            N_grid: Number of grid points

        Returns:
            Dictionary keyed by quantum number n (0-indexed)
        """
        x = np.linspace(-x_max, x_max, N_grid)
        V = 0.5 * omega**2 * x**2
        results = {}

        for n in range(n_states):
            alpha = np.sqrt(omega)
            norm = (omega / np.pi)**(1/4) / np.sqrt(2**n * factorial(n))
            H_n = hermite(n)
            psi = norm * H_n(alpha * x) * np.exp(-0.5 * omega * x**2)
            E = (n + 0.5) * omega

            results[n] = {
                'x': x,
                'psi': psi,
                'V': V,
                'E': E,
                'n': n
            }

        return results

    @staticmethod
    def anharmonic_oscillator(
        lam: float = 0.1,
        n_states: int = 5,
        x_max: float = 10.0,
        N_grid: int = 10000
    ) -> Dict[int, Dict]:
        """
        Generate high-accuracy FDM solutions for Quartic Anharmonic Oscillator.

        V(x) = 1/2 * x^2 + lambda * x^4

        Uses scipy.linalg.eigh_tridiagonal for symmetric tridiagonal eigenvalue problem.

        Args:
            lam: Quartic coupling constant
            n_states: Number of states
            x_max: Spatial domain half-width
            N_grid: Number of grid points

        Returns:
            Dictionary keyed by state index
        """
        x = np.linspace(-x_max, x_max, N_grid)
        dx = x[1] - x[0]

        # Potential
        V = 0.5 * x**2 + lam * x**4

        # FDM discretization: -1/2 * d²ψ/dx² + Vψ = Eψ
        # Tridiagonal matrix: main diag = 1/dx² + V_i, off diag = -1/(2*dx²)
        main_diag = 1.0/dx**2 + V
        off_diag = -0.5/dx**2 * np.ones(N_grid - 1)

        # Solve eigenvalue problem
        E_vals, E_vecs = eigh_tridiagonal(main_diag, off_diag)

        results = {}
        for n in range(n_states):
            psi = E_vecs[:, n]

            # Normalize
            psi = psi / np.sqrt(np.trapezoid(psi**2, x))

            # Fix sign convention
            if n % 2 == 0:  # even state
                if psi[N_grid//2] < 0:
                    psi = -psi
            else:  # odd state
                if psi[N_grid//2 + 1] < psi[N_grid//2 - 1]:
                    psi = -psi

            results[n] = {
                'x': x,
                'psi': psi,
                'V': V,
                'E': E_vals[n],
                'n': n
            }

        return results

    @staticmethod
    def save_to_csv(data: Dict[int, Dict], prefix: str, output_dir: str = './'):
        """
        Save generated data to CSV files.

        Args:
            data: Dictionary of state data
            prefix: Filename prefix (e.g., 'ISW', 'QHO', 'QAO')
            output_dir: Output directory
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        for n, state_data in data.items():
            df = pd.DataFrame({
                'x': state_data['x'],
                'psi_real': state_data['psi'],
                'psi_imag': np.zeros_like(state_data['psi']),
                'potential_V': state_data['V'],
                'energy_E': state_data['E'],
                'quantum_number_n': state_data['n']
            })

            filename = f"{prefix}_n{n}_exact.csv" if prefix != 'QAO' else f"{prefix}_n{n}_FDM.csv"
            filepath = os.path.join(output_dir, filename)
            df.to_csv(filepath, index=False)
            print(f"Saved: {filepath}")

    @staticmethod
    def generate_collocation_points(
        domain: Tuple[float, float],
        N: int,
        sampling: str = 'uniform',
        seed: int = 42
    ) -> np.ndarray:
        """
        Generate collocation points for PINN training.

        Args:
            domain: (x_min, x_max)
            N: Number of points
            sampling: 'uniform' or 'LHS' (Latin Hypercube Sampling)
            seed: Random seed

        Returns:
            Array of collocation points
        """
        x_min, x_max = domain

        if sampling == 'uniform':
            return np.linspace(x_min, x_max, N)
        elif sampling == 'LHS':
            np.random.seed(seed)
            points = np.random.rand(N) * (x_max - x_min) + x_min
            return np.sort(points)
        else:
            raise ValueError(f"Unknown sampling: {sampling}")

    @staticmethod
    def subsample_for_ddnn(
        x_full: np.ndarray,
        psi_full: np.ndarray,
        N: int,
        seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Subsample full-resolution data for DDNN training.

        Args:
            x_full: Full spatial grid
            psi_full: Full wave function
            N: Number of training points
            seed: Random seed

        Returns:
            (x_train, psi_train)
        """
        np.random.seed(seed)
        indices = np.linspace(0, len(x_full) - 1, N, dtype=int)
        return x_full[indices], psi_full[indices]

    @staticmethod
    def add_gaussian_noise(
        psi_clean: np.ndarray,
        sigma: float,
        seed: int = 42
    ) -> np.ndarray:
        """
        Add Gaussian noise to wave function for robustness testing.

        Args:
            psi_clean: Clean wave function
            sigma: Noise standard deviation
            seed: Random seed

        Returns:
            Noisy wave function
        """
        np.random.seed(seed)
        noise = np.random.normal(0, sigma, len(psi_clean))
        return psi_clean + noise
