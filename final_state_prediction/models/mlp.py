"""MLP architectures with optional residual connections."""

import torch
import torch.nn as nn
from torch import Tensor
from typing import List


class ResidualBlock(nn.Module):
    """
    Residual block with optional projection for dimension matching.

    If input and output dimensions differ, uses a linear projection for the skip connection.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        activation: str = "relu",
        dropout: float = 0.0,
        batch_norm: bool = False,
    ):
        super().__init__()

        layers = [nn.Linear(in_dim, out_dim)]

        if batch_norm:
            layers.append(nn.BatchNorm1d(out_dim))

        if activation == "relu":
            layers.append(nn.ReLU())
        elif activation == "tanh":
            layers.append(nn.Tanh())
        elif activation == "gelu":
            layers.append(nn.GELU())
        else:
            raise ValueError(f"Unknown activation: {activation}")

        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        self.block = nn.Sequential(*layers)

        # Projection for skip connection if dimensions don't match
        self.skip = (
            nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x) + self.skip(x)


class MLP(nn.Module):
    """
    Multi-layer perceptron with optional residual connections.

    Args:
        input_dim: Input dimension
        output_dim: Output dimension
        hidden_dims: List of hidden layer dimensions
        activation: Activation function ('relu', 'tanh', 'gelu')
        dropout: Dropout probability
        batch_norm: Whether to use batch normalization
        use_residual: Whether to use residual connections
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int],
        activation: str = "relu",
        dropout: float = 0.0,
        batch_norm: bool = False,
        use_residual: bool = False,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_residual = use_residual

        if use_residual:
            # Build residual blocks
            layers = []
            in_dim = input_dim

            for h_dim in hidden_dims:
                layers.append(
                    ResidualBlock(
                        in_dim, h_dim, activation, dropout, batch_norm
                    )
                )
                in_dim = h_dim

            # Final output layer (no residual, no activation)
            layers.append(nn.Linear(in_dim, output_dim))

        else:
            # Build standard MLP
            layers = []
            in_dim = input_dim

            for h_dim in hidden_dims:
                layers.append(nn.Linear(in_dim, h_dim))

                if batch_norm:
                    layers.append(nn.BatchNorm1d(h_dim))

                if activation == "relu":
                    layers.append(nn.ReLU())
                elif activation == "tanh":
                    layers.append(nn.Tanh())
                elif activation == "gelu":
                    layers.append(nn.GELU())
                else:
                    raise ValueError(f"Unknown activation: {activation}")

                if dropout > 0:
                    layers.append(nn.Dropout(dropout))

                in_dim = h_dim

            # Final output layer
            layers.append(nn.Linear(in_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


def create_mlp(
    input_dim: int,
    output_dim: int,
    config,
) -> MLP:
    """
    Factory function to create MLP from configuration.

    Args:
        input_dim: Input dimension
        output_dim: Output dimension
        config: Architecture configuration

    Returns:
        mlp: MLP instance
    """
    return MLP(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dims=config.hidden_dims,
        activation=config.activation,
        dropout=config.get("dropout", 0.0),
        batch_norm=config.get("batch_norm", False),
        use_residual=config.get("use_residual", False),
    )
