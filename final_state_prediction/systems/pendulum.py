"""Pendulum system: [theta, theta_dot]."""

import math
from typing import List, Tuple

from flow_matching.utils.manifolds import Product, FlatTorus, Euclidean

from final_state_prediction.systems.base import System


class PendulumSystem(System):
    """
    Pendulum system with 2D state space.

    State: [theta, theta_dot]
    - theta: FlatTorus (angle in [-π, π], wraps)
    - theta_dot: Euclidean (angular velocity)

    Manifold structure: FlatTorus(1) + Euclidean(1)
    Input encoding: [sin(theta), cos(theta), theta_dot_norm] (dim 3)
    """

    def _create_manifold(self) -> Product:
        """Create FlatTorus(1) + Euclidean(1) manifold."""
        return Product(
            input_dim=2,
            manifolds=[
                (FlatTorus(), 1),  # theta
                (Euclidean(), 1),  # theta_dot
            ],
        )

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """
        Get initialization bounds for pendulum state.

        Returns:
            Bounds for [theta, theta_dot].
        """
        return [
            (-math.pi, math.pi),      # theta: full angle range
            (-2 * math.pi, 2 * math.pi),  # theta_dot: angular velocity range
        ]

    def _get_euclidean_mask(self) -> List[bool]:
        """
        Get mask indicating Euclidean dimensions.

        Returns:
            [False, True] - theta is FlatTorus, theta_dot is Euclidean.
        """
        return [False, True]

    def _get_component_names(self) -> List[str]:
        """
        Get names for each distance component.

        Returns:
            ["theta", "theta_dot"] matching dist() output.
        """
        return ["theta", "theta_dot"]
