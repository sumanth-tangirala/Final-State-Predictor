"""Direct state predictor with manifold decoding."""

import torch
import torch.nn as nn
from torch import Tensor

from final_state_prediction.systems.base import System
from final_state_prediction.models.mlp import create_mlp


class DirectStatePredictor(nn.Module):
    """
    Direct endpoint state prediction with manifold decoding.

    Architecture:
        Input (encoded state) -> MLP -> Embedded output -> Decode -> Manifold projection

    The model predicts the endpoint in the embedded space (same dimension as input),
    then decodes it back to state space:
    - FlatTorus: atan2(sin, cos) -> angle
    - Euclidean: denormalize [-1, 1] -> original scale
    - SO3: normalize quaternion to unit length

    Finally, the state is projected onto the manifold using projx.
    """

    def __init__(self, system: System, config):
        """
        Initialize direct state predictor.

        Args:
            system: System instance defining state space and manifold
            config: Model configuration
        """
        super().__init__()

        self.system = system
        self.config = config

        # Build MLP: input_dim -> hidden -> ... -> input_dim
        # Output is in embedded space (same dim as input)
        self.mlp = create_mlp(
            input_dim=system.input_dim,
            output_dim=system.input_dim,  # Output in embedded space
            config=config.architecture,
        )

    def forward(self, x_t_enc: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x_t_enc: Encoded start states (batch, input_dim)

        Returns:
            y_pred: Predicted end states (batch, state_dim), decoded and projected
        """
        # Predict in embedded space
        y_enc = self.mlp(x_t_enc)

        # Decode to state space and project to manifold
        y_pred = self.system.decode_state(y_enc)

        return y_pred

    def predict(self, x_t_enc: Tensor) -> Tensor:
        """
        Inference mode prediction.

        Args:
            x_t_enc: Encoded start states (batch, input_dim)

        Returns:
            y_pred: Predicted end states (batch, state_dim)
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x_t_enc)
