"""CartPole systems: DMControl and PyBullet variants."""

from typing import List, Tuple

import torch
from torch import Tensor
from flow_matching.utils.manifolds import Product, FlatTorus, Euclidean

from final_state_prediction.systems.base import System


class CartPoleDMControlSystem(System):
    """
    CartPole system from DeepMind Control Suite.

    State: [x, theta, x_dot, theta_dot]
    - All dimensions are Euclidean because theta is UNWRAPPED (can exceed ±π)

    Manifold structure: Euclidean(4)
    Input encoding: z-score normalization for all dims (dim 4)
    """

    def _create_manifold(self) -> Product:
        """Create Euclidean(4) manifold (theta is unwrapped)."""
        return Product(
            input_dim=4,
            manifolds=[
                (Euclidean(), 4),  # x, theta, x_dot, theta_dot (all unwrapped)
            ],
        )

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """Get initialization bounds for cartpole state."""
        return [
            (-2.4, 2.4),           # x: cart position
            (-12.0, 12.0),         # theta: pole angle (unwrapped)
            (-10.0, 10.0),         # x_dot: cart velocity
            (-10.0, 10.0),         # theta_dot: angular velocity
        ]

    def _get_euclidean_mask(self) -> List[bool]:
        """All dimensions are Euclidean (theta is unwrapped)."""
        return [True, True, True, True]

    def _get_component_names(self) -> List[str]:
        """Get names for each distance component."""
        return ["x", "theta", "x_dot", "theta_dot"]


class CartPolePyBulletSystem(System):
    """
    CartPole system from PyBullet simulation.

    State: [x, theta, x_dot, theta_dot]
    - x: Euclidean position
    - theta: FlatTorus angle (wrapped to ±π)
    - x_dot, theta_dot: Euclidean velocities

    Manifold structure: Euclidean(1) + FlatTorus(1) + Euclidean(2)
    Input encoding: [x_norm, sin(theta), cos(theta), x_dot_norm, theta_dot_norm] (dim 5)
    """

    def _create_manifold(self) -> Product:
        """Create Euclidean(1) + FlatTorus(1) + Euclidean(2) manifold."""
        return Product(
            input_dim=4,
            manifolds=[
                (Euclidean(), 1),  # x position
                (FlatTorus(), 1),  # theta angle
                (Euclidean(), 2),  # x_dot, theta_dot velocities
            ],
        )

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """Get initialization bounds for cartpole state."""
        import math
        return [
            (-2.4, 2.4),           # x: cart position
            (-math.pi, math.pi),   # theta: pole angle (FlatTorus)
            (-10.0, 10.0),         # x_dot: cart velocity
            (-10.0, 10.0),         # theta_dot: angular velocity
        ]

    def _get_euclidean_mask(self) -> List[bool]:
        """Theta is FlatTorus, others are Euclidean."""
        return [True, False, True, True]

    def _get_component_names(self) -> List[str]:
        """Get names for each distance component."""
        return ["x", "theta", "x_dot", "theta_dot"]
