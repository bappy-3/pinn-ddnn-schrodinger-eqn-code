"""
Evaluation metrics for comparing PINN and DDNN performance on 
1D Schrödinger equation solutions.

Author: Research Team
Date: 2026-07-19
"""

import numpy as np
from scipy.integrate import trapezoid
from typing import Dict, Tuple, Optional


class SchrodingerMetrics:
    """
    Comprehensive evaluation metrics for quantum mechanical predictions.
    """

    @staticmethod
    def eigenvalue_relative_error(
        E_pred: float,
        E_exact: float
    ) -> float:
        """
        Relative error in energy eigenvalue.

        Args:
            E_pred: Predicted energy
            E_exact: Exact/reference energy

        Returns:
            Relative error |E_pred - E_exact| / |E_exact|
        """
        return abs(E_pred - E_exact) / abs(E_exact)

    @staticmethod
    def wavefunction_l2_error(
        psi_pred: np.ndarray,
        psi_exact: np.ndarray,
        x: np.ndarray
    ) -> float:
        """
        Normalized L2 error between predicted and exact wave functions.

        ||ψ_pred - ψ_exact||_L2 / ||ψ_exact||_L2

        Args:
            psi_pred: Predicted wave function
            psi_exact: Exact wave function
            x: Spatial grid

        Returns:
            Normalized L2 error
        """
        diff = psi_pred - psi_exact
        l2_diff = np.sqrt(trapezoid(diff**2, x))
        l2_exact = np.sqrt(trapezoid(psi_exact**2, x))

        if l2_exact == 0:
            return float('inf')

        return l2_diff / l2_exact

    @staticmethod
    def wavefunction_mse(
        psi_pred: np.ndarray,
        psi_exact: np.ndarray
    ) -> float:
        """
        Mean squared error between wave functions.

        Args:
            psi_pred: Predicted wave function
            psi_exact: Exact wave function

        Returns:
            MSE
        """
        return np.mean((psi_pred - psi_exact)**2)

    @staticmethod
    def wavefunction_mae(
        psi_pred: np.ndarray,
        psi_exact: np.ndarray
    ) -> float:
        """
        Mean absolute error between wave functions.

        Args:
            psi_pred: Predicted wave function
            psi_exact: Exact wave function

        Returns:
            MAE
        """
        return np.mean(np.abs(psi_pred - psi_exact))

    @staticmethod
    def normalization_drift(
        psi: np.ndarray,
        x: np.ndarray
    ) -> float:
        """
        Deviation from normalization condition: |∫|ψ|²dx - 1|.

        Args:
            psi: Wave function
            x: Spatial grid

        Returns:
            Normalization drift
        """
        integral = trapezoid(psi**2, x)
        return abs(integral - 1.0)

    @staticmethod
    def boundary_violation(
        psi: np.ndarray,
        x: np.ndarray,
        boundary_width: float = 0.01
    ) -> float:
        """
        Measure boundary condition violation at domain edges.

        Args:
            psi: Wave function
            x: Spatial grid
            boundary_width: Fraction of domain to check at boundaries

        Returns:
            Maximum absolute value at boundaries
        """
        N = len(x)
        n_boundary = max(1, int(N * boundary_width))

        left_boundary = np.abs(psi[:n_boundary])
        right_boundary = np.abs(psi[-n_boundary:])

        return max(np.max(left_boundary), np.max(right_boundary))

    @staticmethod
    def max_absolute_error(
        psi_pred: np.ndarray,
        psi_exact: np.ndarray
    ) -> float:
        """
        Maximum absolute error.

        Args:
            psi_pred: Predicted wave function
            psi_exact: Exact wave function

        Returns:
            Max absolute error
        """
        return np.max(np.abs(psi_pred - psi_exact))

    @staticmethod
    def compute_all_metrics(
        psi_pred: np.ndarray,
        psi_exact: np.ndarray,
        x: np.ndarray,
        E_pred: Optional[float] = None,
        E_exact: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics.

        Args:
            psi_pred: Predicted wave function
            psi_exact: Exact/reference wave function
            x: Spatial grid
            E_pred: Predicted energy (optional)
            E_exact: Exact energy (optional)

        Returns:
            Dictionary of all metrics
        """
        metrics = {
            'l2_error': SchrodingerMetrics.wavefunction_l2_error(psi_pred, psi_exact, x),
            'mse': SchrodingerMetrics.wavefunction_mse(psi_pred, psi_exact),
            'mae': SchrodingerMetrics.wavefunction_mae(psi_pred, psi_exact),
            'max_error': SchrodingerMetrics.max_absolute_error(psi_pred, psi_exact),
            'normalization_drift': SchrodingerMetrics.normalization_drift(psi_pred, x),
            'boundary_violation': SchrodingerMetrics.boundary_violation(psi_pred, x)
        }

        if E_pred is not None and E_exact is not None:
            metrics['eigenvalue_relative_error'] = SchrodingerMetrics.eigenvalue_relative_error(E_pred, E_exact)

        return metrics

    @staticmethod
    def print_metrics(metrics: Dict[str, float], title: str = "Metrics"):
        """
        Pretty print metrics.

        Args:
            metrics: Metrics dictionary
            title: Section title
        """
        print(f"\n{'='*60}")
        print(f"{title}")
        print(f"{'='*60}")

        for key, value in metrics.items():
            if 'error' in key or 'drift' in key or 'violation' in key:
                print(f"  {key:30s}: {value:.6e}")
            else:
                print(f"  {key:30s}: {value:.6f}")

        print(f"{'='*60}")


def compare_methods(
    psi_pinn: np.ndarray,
    psi_ddnn: np.ndarray,
    psi_exact: np.ndarray,
    x: np.ndarray,
    E_pinn: Optional[float] = None,
    E_ddnn: Optional[float] = None,
    E_exact: Optional[float] = None
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compare PINN and DDNN against exact solution.

    Args:
        psi_pinn: PINN prediction
        psi_ddnn: DDNN prediction
        psi_exact: Exact/reference solution
        x: Spatial grid
        E_pinn: PINN energy
        E_ddnn: DDNN energy
        E_exact: Exact energy

    Returns:
        (pinn_metrics, ddnn_metrics)
    """
    pinn_metrics = SchrodingerMetrics.compute_all_metrics(
        psi_pinn, psi_exact, x, E_pinn, E_exact
    )

    ddnn_metrics = SchrodingerMetrics.compute_all_metrics(
        psi_ddnn, psi_exact, x, E_ddnn, E_exact
    )

    SchrodingerMetrics.print_metrics(pinn_metrics, "PINN Metrics")
    SchrodingerMetrics.print_metrics(ddnn_metrics, "DDNN Metrics")

    # Comparison summary
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")

    for key in pinn_metrics:
        if key in ddnn_metrics:
            ratio = pinn_metrics[key] / ddnn_metrics[key] if ddnn_metrics[key] != 0 else float('inf')
            winner = "PINN" if pinn_metrics[key] < ddnn_metrics[key] else "DDNN"
            print(f"  {key:30s}: PINN={pinn_metrics[key]:.6e}, DDNN={ddnn_metrics[key]:.6e} -> {winner} wins (ratio: {ratio:.2f})")

    print(f"{'='*60}")

    return pinn_metrics, ddnn_metrics
