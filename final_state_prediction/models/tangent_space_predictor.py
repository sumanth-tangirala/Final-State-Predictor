"""Tangent space predictor with exponential map."""

import torch
import torch.nn as nn
from torch import Tensor

from final_state_prediction.systems.base import System
from final_state_prediction.models.mlp import create_mlp


class TangentSpacePredictor(nn.Module):
    """
    Tangent space prediction with exponential map to manifold.

    Architecture:
        Input (encoded state) -> MLP -> Normalized tangent -> Denormalize -> Project -> Expmap

    The model predicts a normalized tangent vector (in [-1, 1] range), denormalizes it
    to actual tangent magnitudes, projects it to the tangent space at x_t, then uses
    the exponential map to get the endpoint on the manifold.

    Tangent normalization bounds:
    - Euclidean: ±(max_state - min_state)
    - FlatTorus: [-π, π]
    - SO3: [-π, π] per component
    """

    def __init__(self, system: System, config):
        """
        Initialize tangent space predictor.

        Args:
            system: System instance defining state space and manifold
            config: Model configuration
        """
        super().__init__()

        self.system = system
        self.config = config

        # Build MLP: input_dim -> hidden -> ... -> tangent_dim
        # Output is normalized tangent vector
        self.mlp = create_mlp(
            input_dim=system.input_dim,
            output_dim=system.tangent_dim,
            config=config.architecture,
        )

    def forward(self, x_t_enc: Tensor, x_t_raw: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x_t_enc: Encoded start states (batch, input_dim)
            x_t_raw: Raw start states (batch, state_dim) - needed for expmap

        Returns:
            y_pred: Predicted end states (batch, state_dim)
        """
        # Predict normalized tangent vector
        u_norm = self.mlp(x_t_enc)

        # Denormalize tangent to actual magnitudes
        u_raw = self.system.decode_tangent(u_norm)

        # Project tangent to tangent space at x_t
        u = self.system.project_tangent(x_t_raw, u_raw)

        # Map to state space using exponential map
        y_pred = self.system.expmap(x_t_raw, u)

        return y_pred

    def predict(self, x_t_enc: Tensor, x_t_raw: Tensor) -> Tensor:
        """
        Inference mode prediction.

        Args:
            x_t_enc: Encoded start states (batch, input_dim)
            x_t_raw: Raw start states (batch, state_dim)

        Returns:
            y_pred: Predicted end states (batch, state_dim)
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x_t_enc, x_t_raw)
