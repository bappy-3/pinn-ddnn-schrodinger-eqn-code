"""
Data-Driven Neural Network (DDNN) for 1D Schrödinger Equation

Learns the mapping x -> ψ(x) from labeled training data (wave function values
from exact/FDM solutions) without explicit knowledge of the PDE.

Author: Research Team
Date: 2026-07-19
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class DDNN(nn.Module):
    """
    Data-Driven Neural Network for wave function prediction.

    Architecture:
        - Input: spatial coordinate x
        - Hidden layers: configurable depth and width
        - Activation: Tanh (default) or ReLU
        - Output: wave function ψ(x)

    Args:
        hidden_layers: List of integers defining layer widths
        activation: Activation function ('tanh', 'relu', 'sigmoid')
        domain: Tuple (x_min, x_max) for input normalization
    """

    def __init__(
        self,
        hidden_layers: List[int] = [64, 64, 64, 64],
        activation: str = 'tanh',
        domain: Tuple[float, float] = (-5.0, 5.0)
    ):
        super(DDNN, self).__init__()

        self.domain = domain
        self.x_min, self.x_max = domain

        # Choose activation
        if activation == 'tanh':
            act = nn.Tanh()
        elif activation == 'relu':
            act = nn.ReLU()
        elif activation == 'sigmoid':
            act = nn.Sigmoid()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build network
        layers = []
        input_dim = 1

        for i, hidden_dim in enumerate(hidden_layers):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_layers[i-1], hidden_dim))
            layers.append(act)

        layers.append(nn.Linear(hidden_layers[-1], 1))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Xavier initialization."""
        for m in self.network.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input coordinates, shape (N, 1)

        Returns:
            ψ(x): Predicted wave function, shape (N, 1)
        """
        # Normalize input
        x_norm = 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0
        return self.network(x_norm)


class SchrodingerDDNNTrainer:
    """
    Trainer for DDNN on 1D Schrödinger equation data.

    Uses supervised learning: minimize MSE between predicted and true ψ(x).
    Energy is computed post-training via Rayleigh quotient.

    Args:
        model: DDNN instance
        device: torch device
    """

    def __init__(
        self,
        model: DDNN,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.model = model.to(device)
        self.device = device

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'lr': []
        }

    def train(
        self,
        x_train: np.ndarray,
        psi_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        psi_val: Optional[np.ndarray] = None,
        epochs: int = 20000,
        lr: float = 1e-3,
        batch_size: int = 32,
        lr_decay_step: int = 5000,
        lr_decay_factor: float = 0.5,
        print_interval: int = 1000,
        early_stopping_patience: int = 2000
    ) -> Dict[str, List[float]]:
        """
        Train DDNN on labeled data.

        Args:
            x_train: Training coordinates (N_train,)
            psi_train: Training wave function values (N_train,)
            x_val: Validation coordinates (N_val,)
            psi_val: Validation wave function values (N_val,)
            epochs: Number of epochs
            lr: Initial learning rate
            batch_size: Batch size
            lr_decay_step: LR decay interval
            lr_decay_factor: LR decay factor
            print_interval: Print frequency
            early_stopping_patience: Early stopping patience

        Returns:
            Training history
        """
        # Convert to tensors
        x_train_tensor = torch.tensor(
            x_train.reshape(-1, 1),
            dtype=torch.float32,
            device=self.device
        )
        psi_train_tensor = torch.tensor(
            psi_train.reshape(-1, 1),
            dtype=torch.float32,
            device=self.device
        )

        has_val = x_val is not None and psi_val is not None
        if has_val:
            x_val_tensor = torch.tensor(
                x_val.reshape(-1, 1),
                dtype=torch.float32,
                device=self.device
            )
            psi_val_tensor = torch.tensor(
                psi_val.reshape(-1, 1),
                dtype=torch.float32,
                device=self.device
            )

        # Optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=lr_decay_step, gamma=lr_decay_factor
        )

        # Loss function
        criterion = nn.MSELoss()

        # Create data loader
        dataset = torch.utils.data.TensorDataset(x_train_tensor, psi_train_tensor)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )

        # Early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        print(f"Training DDNN on {self.device}")
        print(f"Training samples: {len(x_train)}")
        if has_val:
            print(f"Validation samples: {len(x_val)}")
        print(f"Batch size: {batch_size}")
        print("-" * 60)

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for x_batch, psi_batch in dataloader:
                optimizer.zero_grad()

                psi_pred = self.model(x_batch)
                loss = criterion(psi_pred, psi_batch)

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / n_batches
            self.history['train_loss'].append(avg_train_loss)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            # Validation
            if has_val:
                self.model.eval()
                with torch.no_grad():
                    psi_val_pred = self.model(x_val_tensor)
                    val_loss = criterion(psi_val_pred, psi_val_tensor).item()
                self.history['val_loss'].append(val_loss)

            scheduler.step()

            # Early stopping
            if has_val:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1

                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch}")
                    if best_model_state is not None:
                        self.model.load_state_dict(best_model_state)
                    break

            # Print progress
            if epoch % print_interval == 0 or epoch == epochs - 1:
                msg = f"Epoch {epoch:5d}/{epochs} | Train Loss: {avg_train_loss:.6e}"
                if has_val:
                    msg += f" | Val Loss: {val_loss:.6e}"
                print(msg)

        print("-" * 60)
        print("Training complete.")

        return self.history

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Predict wave function values.

        Args:
            x: Input coordinates (N,)

        Returns:
            ψ(x): Predicted values (N,)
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

    def compute_energy(
        self,
        x: np.ndarray,
        potential_fn: callable
    ) -> float:
        """
        Compute energy eigenvalue via Rayleigh quotient post-training.

        E = <ψ|H|ψ> / <ψ|ψ> = ∫ψ*(-1/2 d²/dx² + V)ψ dx / ∫|ψ|² dx

        Args:
            x: Spatial grid for integration
            potential_fn: Potential function V(x)

        Returns:
            Energy estimate
        """
        self.model.eval()

        x_tensor = torch.tensor(
            x.reshape(-1, 1),
            dtype=torch.float32,
            device=self.device
        )
        x_tensor.requires_grad_(True)

        psi = self.model(x_tensor).squeeze()

        # First derivative
        psi_x = torch.autograd.grad(
            psi, x_tensor,
            grad_outputs=torch.ones_like(psi),
            create_graph=True
        )[0].squeeze()

        # Second derivative
        psi_xx = torch.autograd.grad(
            psi_x, x_tensor,
            grad_outputs=torch.ones_like(psi_x),
            create_graph=True
        )[0].squeeze()

        # Potential
        V = torch.tensor(potential_fn(x), dtype=torch.float32, device=self.device)

        # Hamiltonian acting on ψ
        H_psi = -0.5 * psi_xx + V * psi

        # Numerical integration (trapezoidal rule)
        dx = float(x[1] - x[0])
        numerator = torch.trapezoid(psi * H_psi, torch.tensor(x, dtype=torch.float32, device=self.device))
        denominator = torch.trapezoid(psi**2, torch.tensor(x, dtype=torch.float32, device=self.device))

        energy = (numerator / denominator).item()

        return energy

    def save_model(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': self.history,
            'domain': self.model.domain
        }, path)

    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint['history']
