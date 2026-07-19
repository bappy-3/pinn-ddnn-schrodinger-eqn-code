"""
Physics-Informed Neural Network (PINN) for 1D Schrödinger Equation

Solves: -1/2 * d²ψ/dx² + V(x)ψ = Eψ
with boundary conditions and normalization constraints.

Author: Research Team
Date: 2026-07-19
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
import warnings

warnings.filterwarnings('ignore')


class SineActivation(nn.Module):
    """Sine activation function for oscillatory wave functions."""
    def forward(self, x):
        return torch.sin(x)


class PINN(nn.Module):
    """
    Physics-Informed Neural Network for 1D Schrödinger Equation.

    Architecture:
        - Input: spatial coordinate x
        - Hidden layers: configurable depth and width
        - Activation: Sine (for oscillatory behavior) or Tanh
        - Output: wave function ψ(x) and energy eigenvalue E

    Args:
        hidden_layers: List of integers defining layer widths
        activation: Activation function ('sine' or 'tanh')
        domain: Tuple (x_min, x_max) defining spatial domain
    """

    def __init__(
        self,
        hidden_layers: List[int] = [64, 64, 64, 64],
        activation: str = 'sine',
        domain: Tuple[float, float] = (-5.0, 5.0)
    ):
        super(PINN, self).__init__()

        self.domain = domain
        self.x_min, self.x_max = domain

        # Choose activation
        if activation == 'sine':
            act = SineActivation()
        elif activation == 'tanh':
            act = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build network layers with skip connections
        layers = []
        input_dim = 1

        for i, hidden_dim in enumerate(hidden_layers):
            if i == 0:
                layers.append(nn.Linear(input_dim, hidden_dim))
            else:
                layers.append(nn.Linear(hidden_layers[i-1], hidden_dim))
            layers.append(act)

        layers.append(nn.Linear(hidden_layers[-1], 1))

        self.network = nn.Sequential(*layers)

        # Energy eigenvalue as trainable parameter
        self.energy = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Xavier initialization for stable training."""
        for m in self.network.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input spatial coordinates, shape (N, 1)

        Returns:
            ψ(x): Wave function values, shape (N, 1)
        """
        # Normalize input to [-1, 1] for better training stability
        x_norm = 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0
        return self.network(x_norm)

    def get_energy(self) -> torch.Tensor:
        """Get current energy eigenvalue estimate."""
        return self.energy


class SchrodingerPINNTrainer:
    """
    Trainer for PINN solving the 1D Schrödinger equation.

    Loss function components:
        1. PDE residual: || -1/2 * ψ'' + Vψ - Eψ ||²
        2. Boundary conditions: ψ(x_boundary) ≈ 0
        3. Normalization: ∫|ψ|²dx ≈ 1

    Args:
        model: PINN instance
        potential_fn: Function V(x) returning potential values
        device: torch device ('cuda' or 'cpu')
    """

    def __init__(
        self,
        model: PINN,
        potential_fn: Callable,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        lambda_pde: float = 1.0,
        lambda_bc: float = 100.0,
        lambda_norm: float = 10.0,
        lambda_ortho: float = 0.0,
        previous_states: Optional[List] = None
    ):
        self.model = model.to(device)
        self.potential_fn = potential_fn
        self.device = device

        # Loss weights
        self.lambda_pde = lambda_pde
        self.lambda_bc = lambda_bc
        self.lambda_norm = lambda_norm
        self.lambda_ortho = lambda_ortho

        # For excited states (Gram-Schmidt orthogonalization)
        self.previous_states = previous_states or []

        # Training history
        self.history = {
            'total_loss': [],
            'pde_loss': [],
            'bc_loss': [],
            'norm_loss': [],
            'energy': []
        }

    def compute_pde_residual(
        self,
        x: torch.Tensor,
        require_grad: bool = True
    ) -> torch.Tensor:
        """
        Compute PDE residual: -1/2 * ψ'' + V(x)ψ - Eψ

        Args:
            x: Collocation points, shape (N, 1)

        Returns:
            PDE residual, shape (N, 1)
        """
        x = x.requires_grad_(True)

        psi = self.model(x)

        # First derivative
        psi_x = torch.autograd.grad(
            psi, x,
            grad_outputs=torch.ones_like(psi),
            create_graph=True,
            retain_graph=True
        )[0]

        # Second derivative
        psi_xx = torch.autograd.grad(
            psi_x, x,
            grad_outputs=torch.ones_like(psi_x),
            create_graph=True,
            retain_graph=True
        )[0]

        # Potential
        V = self.potential_fn(x)

        # Energy
        E = self.model.get_energy()

        # PDE residual: -1/2 * ψ'' + Vψ - Eψ = 0
        residual = -0.5 * psi_xx + V * psi - E * psi

        return residual

    def compute_boundary_loss(self) -> torch.Tensor:
        """
        Enforce boundary conditions: ψ(x_boundary) = 0 and ψ'(x_boundary) = 0.

        Returns:
            Boundary condition loss
        """
        x_left = torch.tensor([[self.model.x_min]], dtype=torch.float32, device=self.device)
        x_right = torch.tensor([[self.model.x_max]], dtype=torch.float32, device=self.device)

        # Wave function at boundaries
        psi_left = self.model(x_left)
        psi_right = self.model(x_right)

        # First derivative at boundaries
        x_left.requires_grad_(True)
        x_right.requires_grad_(True)

        psi_left_grad = torch.autograd.grad(
            self.model(x_left), x_left,
            grad_outputs=torch.ones_like(psi_left),
            create_graph=True
        )[0]

        psi_right_grad = torch.autograd.grad(
            self.model(x_right), x_right,
            grad_outputs=torch.ones_like(psi_right),
            create_graph=True
        )[0]

        bc_loss = (
            torch.mean(psi_left**2) +
            torch.mean(psi_right**2) +
            torch.mean(psi_left_grad**2) +
            torch.mean(psi_right_grad**2)
        )

        return bc_loss

    def compute_normalization_loss(
        self,
        x_norm: torch.Tensor,
        dx: float
    ) -> torch.Tensor:
        """
        Enforce normalization: ∫|ψ|²dx = 1 using trapezoidal rule.

        Args:
            x_norm: Points for numerical integration
            dx: Grid spacing

        Returns:
            Normalization loss
        """
        psi = self.model(x_norm)
        integral = torch.trapezoid(psi**2, x_norm.squeeze(), dim=0)
        norm_loss = (integral - 1.0)**2

        return norm_loss

    def compute_orthogonality_loss(self, x: torch.Tensor) -> torch.Tensor:
        """
        For excited states: enforce orthogonality with lower states.

        Args:
            x: Spatial points for integration

        Returns:
            Orthogonality loss
        """
        if not self.previous_states or self.lambda_ortho == 0:
            return torch.tensor(0.0, device=self.device)

        psi_current = self.model(x)
        ortho_loss = 0.0

        for prev_model in self.previous_states:
            with torch.no_grad():
                psi_prev = prev_model(x)
            overlap = torch.trapezoid(psi_current * psi_prev, x.squeeze(), dim=0)
            ortho_loss += overlap**2

        return self.lambda_ortho * ortho_loss

    def train_step(
        self,
        x_collocation: torch.Tensor,
        x_norm: torch.Tensor,
        dx: float,
        optimizer: torch.optim.Optimizer
    ) -> Dict[str, float]:
        """
        Single training step.

        Args:
            x_collocation: Collocation points for PDE residual
            x_norm: Points for normalization integration
            dx: Grid spacing for integration
            optimizer: PyTorch optimizer

        Returns:
            Dictionary of loss components
        """
        optimizer.zero_grad()

        # PDE residual loss
        residual = self.compute_pde_residual(x_collocation)
        pde_loss = torch.mean(residual**2)

        # Boundary condition loss
        bc_loss = self.compute_boundary_loss()

        # Normalization loss
        norm_loss = self.compute_normalization_loss(x_norm, dx)

        # Orthogonality loss (for excited states)
        ortho_loss = self.compute_orthogonality_loss(x_norm)

        # Total loss
        total_loss = (
            self.lambda_pde * pde_loss +
            self.lambda_bc * bc_loss +
            self.lambda_norm * norm_loss +
            ortho_loss
        )

        total_loss.backward()
        optimizer.step()

        # Record
        losses = {
            'total_loss': total_loss.item(),
            'pde_loss': pde_loss.item(),
            'bc_loss': bc_loss.item(),
            'norm_loss': norm_loss.item(),
            'energy': self.model.get_energy().item()
        }

        for key, value in losses.items():
            self.history[key].append(value)

        return losses

    def train(
        self,
        x_collocation: np.ndarray,
        x_norm: np.ndarray,
        epochs: int = 50000,
        lr: float = 1e-3,
        lr_decay_step: int = 5000,
        lr_decay_factor: float = 0.5,
        print_interval: int = 1000,
        early_stopping_patience: int = 5000
    ) -> Dict[str, List[float]]:
        """
        Full training loop.

        Args:
            x_collocation: Collocation points (N_colloc,)
            x_norm: Normalization integration points (N_norm,)
            epochs: Number of training epochs
            lr: Initial learning rate
            lr_decay_step: Step interval for learning rate decay
            lr_decay_factor: Learning rate decay factor
            print_interval: Print loss every N epochs
            early_stopping_patience: Stop if no improvement for N epochs

        Returns:
            Training history dictionary
        """
        # Convert to tensors
        x_colloc_tensor = torch.tensor(
            x_collocation.reshape(-1, 1),
            dtype=torch.float32,
            device=self.device
        )
        x_norm_tensor = torch.tensor(
            x_norm.reshape(-1, 1),
            dtype=torch.float32,
            device=self.device
        )
        dx = float(x_norm[1] - x_norm[0])

        # Optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=lr_decay_step, gamma=lr_decay_factor
        )

        # Early stopping
        best_loss = float('inf')
        patience_counter = 0

        print(f"Training PINN on {self.device}")
        print(f"Collocation points: {len(x_collocation)}")
        print(f"Normalization points: {len(x_norm)}")
        print(f"Initial energy estimate: {self.model.get_energy().item():.6f}")
        print("-" * 60)

        for epoch in range(epochs):
            losses = self.train_step(x_colloc_tensor, x_norm_tensor, dx, optimizer)
            scheduler.step()

            # Early stopping check
            if losses['total_loss'] < best_loss:
                best_loss = losses['total_loss']
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break

            # Print progress
            if epoch % print_interval == 0 or epoch == epochs - 1:
                print(
                    f"Epoch {epoch:5d}/{epochs} | "
                    f"Loss: {losses['total_loss']:.6e} | "
                    f"PDE: {losses['pde_loss']:.6e} | "
                    f"BC: {losses['bc_loss']:.6e} | "
                    f"Norm: {losses['norm_loss']:.6e} | "
                    f"E: {losses['energy']:.6f}"
                )

        print("-" * 60)
        print(f"Final energy estimate: {self.model.get_energy().item():.6f}")

        return self.history

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Predict wave function values.

        Args:
            x: Input coordinates (N,)

        Returns:
            ψ(x): Wave function values (N,)
        """
        self.model.eval()
        with torch.no_grad():
            x_tensor = torch.tensor(
                x.reshape(-1, 1),
                dtype=torch.float32,
                device=self.device
            )
            psi = self.model(x_tensor).cpu().numpy().flatten()
        return psi

    def save_model(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'energy': self.model.get_energy().item(),
            'history': self.history,
            'domain': self.model.domain
        }, path)

    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.energy.data = torch.tensor([checkpoint['energy']], dtype=torch.float32)
        self.history = checkpoint['history']
