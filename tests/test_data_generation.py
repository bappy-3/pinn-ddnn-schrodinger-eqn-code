"""
Unit tests for the PINN-DDNN Schrödinger project.

Run with: pytest tests/

Author: Research Team
Date: 2026-07-19
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest
import torch

from data_generation.generator import SchrodingerDataGenerator
from evaluation.metrics import SchrodingerMetrics
from utils import set_seed, potential_qho, potential_isw, potential_qao


class TestDataGeneration:
    """Tests for data generation utilities."""

    def test_isw_exact_solution(self):
        """Test ISW exact solution normalization."""
        generator = SchrodingerDataGenerator(N_grid=1000)
        data = generator.infinite_square_well(L=1.0, n_states=3, N_grid=1000)

        for n in range(1, 4):
            x = data[n]['x']
            psi = data[n]['psi']

            # Check normalization
            integral = np.trapezoid(psi**2, x)
            assert np.abs(integral - 1.0) < 1e-10, f"ISW n={n} not normalized"

            # Check boundary conditions
            assert np.abs(psi[0]) < 1e-10, f"ISW n={n} ψ(0) ≠ 0"
            assert np.abs(psi[-1]) < 1e-10, f"ISW n={n} ψ(L) ≠ 0"

            # Check energy
            expected_E = (n**2 * np.pi**2) / 2.0
            assert np.abs(data[n]['E'] - expected_E) < 1e-10, f"ISW n={n} energy incorrect"

    def test_qho_exact_solution(self):
        """Test QHO exact solution properties."""
        generator = SchrodingerDataGenerator(N_grid=1000)
        data = generator.quantum_harmonic_oscillator(omega=1.0, n_states=3, x_max=10.0, N_grid=1000)

        for n in range(3):
            x = data[n]['x']
            psi = data[n]['psi']

            # Check normalization
            integral = np.trapezoid(psi**2, x)
            assert np.abs(integral - 1.0) < 1e-6, f"QHO n={n} not normalized (integral={integral})"

            # Check energy
            expected_E = (n + 0.5)
            assert np.abs(data[n]['E'] - expected_E) < 1e-10, f"QHO n={n} energy incorrect"

    def test_qao_fdm_solution(self):
        """Test QAO FDM solution properties."""
        generator = SchrodingerDataGenerator(N_grid=1000)
        data = generator.anharmonic_oscillator(lam=0.1, n_states=2, x_max=10.0, N_grid=1000)

        for n in range(2):
            x = data[n]['x']
            psi = data[n]['psi']

            # Check normalization
            integral = np.trapezoid(psi**2, x)
            assert np.abs(integral - 1.0) < 1e-6, f"QAO n={n} not normalized"

            # Check boundary decay
            assert np.abs(psi[0]) < 0.1, f"QAO n={n} not decaying at boundary"
            assert np.abs(psi[-1]) < 0.1, f"QAO n={n} not decaying at boundary"

    def test_collocation_points(self):
        """Test collocation point generation."""
        generator = SchrodingerDataGenerator()

        # Uniform sampling
        x_uniform = generator.generate_collocation_points((0, 1), 100, 'uniform')
        assert len(x_uniform) == 100
        assert np.isclose(x_uniform[0], 0.0)
        assert np.isclose(x_uniform[-1], 1.0)

        # LHS sampling
        x_lhs = generator.generate_collocation_points((0, 1), 100, 'LHS', seed=42)
        assert len(x_lhs) == 100
        assert np.all(x_lhs >= 0) and np.all(x_lhs <= 1)

    def test_subsampling(self):
        """Test DDNN subsampling."""
        generator = SchrodingerDataGenerator()
        x = np.linspace(0, 1, 1000)
        psi = np.sin(np.pi * x)

        x_sub, psi_sub = generator.subsample_for_ddnn(x, psi, 100, seed=42)
        assert len(x_sub) == 100
        assert len(psi_sub) == 100


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_eigenvalue_relative_error(self):
        """Test eigenvalue error calculation."""
        assert SchrodingerMetrics.eigenvalue_relative_error(1.0, 1.0) == 0.0
        assert SchrodingerMetrics.eigenvalue_relative_error(1.1, 1.0) == 0.1
        assert SchrodingerMetrics.eigenvalue_relative_error(0.9, 1.0) == 0.1

    def test_normalization_drift(self):
        """Test normalization drift calculation."""
        x = np.linspace(0, 1, 1000)
        psi_normalized = np.sqrt(2) * np.sin(np.pi * x)
        drift = SchrodingerMetrics.normalization_drift(psi_normalized, x)
        assert drift < 1e-6

        psi_unnormalized = 2 * psi_normalized
        drift = SchrodingerMetrics.normalization_drift(psi_unnormalized, x)
        assert np.abs(drift - 3.0) < 1e-6  # ∫|2ψ|² = 4, |4-1| = 3

    def test_wavefunction_l2_error(self):
        """Test L2 error calculation."""
        x = np.linspace(0, 1, 1000)
        psi_exact = np.sqrt(2) * np.sin(np.pi * x)
        psi_pred = psi_exact.copy()

        err = SchrodingerMetrics.wavefunction_l2_error(psi_pred, psi_exact, x)
        assert err < 1e-10

        psi_pred = 0.9 * psi_exact
        err = SchrodingerMetrics.wavefunction_l2_error(psi_pred, psi_exact, x)
        assert 0.09 < err < 0.11  # ~10% error


class TestPotentialFunctions:
    """Tests for potential functions."""

    def test_qho_potential(self):
        """Test QHO potential."""
        x = np.array([0.0, 1.0, 2.0])
        V = potential_qho(x, omega=1.0)
        expected = np.array([0.0, 0.5, 2.0])
        assert np.allclose(V, expected)

    def test_isw_potential(self):
        """Test ISW potential."""
        x = np.array([0.5, -0.1, 1.1])
        V = potential_isw(x, L=1.0)
        assert V[0] == 0.0  # Inside well
        assert V[1] > 1e9   # Outside well (left)
        assert V[2] > 1e9   # Outside well (right)

    def test_qao_potential(self):
        """Test QAO potential."""
        x = np.array([0.0, 1.0, 2.0])
        V = potential_qao(x, lam=0.1)
        expected = 0.5 * x**2 + 0.1 * x**4
        assert np.allclose(V, expected)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
