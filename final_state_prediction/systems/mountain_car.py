"""Mountain Car system: [position, velocity]."""

from typing import List, Tuple

import torch
from torch import Tensor
from flow_matching.utils.manifolds import Product, Euclidean

from final_state_prediction.systems.base import System


class MountainCarSystem(System):
    """
    Mountain Car system with 2D state space.

    State: [position, velocity]
    - position: Euclidean (bounded by walls at [-2, 1])
    - velocity: Euclidean (bounded at [-0.1, 0.1])

    Manifold structure: Euclidean(2)
    Input encoding: z-score normalization for both dims (dim 2)
    """

    def _create_manifold(self) -> Product:
        """Create Euclidean(2) manifold."""
        return Product(
            input_dim=2,
            manifolds=[
                (Euclidean(), 2),  # position, velocity
            ],
        )

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """
        Get initialization bounds for mountain car state.

        Returns:
            Bounds for [position, velocity].
        """
        return [
            (-2.0, 1.0),      # position: bounded by walls
            (-0.1, 0.1),      # velocity: bounded
        ]

    def _get_euclidean_mask(self) -> List[bool]:
        """
        Get mask indicating Euclidean dimensions.

        Returns:
            [True, True] - both position and velocity are Euclidean.
        """
        return [True, True]

    def _get_component_names(self) -> List[str]:
        """
        Get names for each distance component.

        Returns:
            ["pos", "vel"] matching dist() output.
        """
        return ["pos", "vel"]

    def is_success(self, state: Tensor) -> Tensor:
        """
        Check if state is in the goal region.

        Success: |position - π/6| < 0.05 AND |velocity| < 0.02

        Args:
            state: Single state (state_dim,) or batch (N, state_dim)

        Returns:
            success: Single bool or tensor of bools (N,)
        """
        is_batched = state.ndim > 1
        if not is_batched:
            state = state.unsqueeze(0)

        success_cfg = self.config.success

        if success_cfg.type == "position_and_velocity":
            goal_position = success_cfg.goal_position  # π/6 ≈ 0.5236
            position_threshold = success_cfg.position_threshold
            velocity_threshold = success_cfg.velocity_threshold

            position = state[..., 0]
            velocity = state[..., 1]

            position_ok = torch.abs(position - goal_position) < position_threshold
            velocity_ok = torch.abs(velocity) < velocity_threshold
            result = position_ok & velocity_ok
        else:
            # Fall back to parent implementation
            return super().is_success(state)

        if not is_batched:
            return result.item()
        return result
