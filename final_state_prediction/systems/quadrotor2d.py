"""Quadrotor 2D system: [x, z, theta, x_dot, z_dot, theta_dot]."""

import math
from typing import List, Tuple

from flow_matching.utils.manifolds import Product, FlatTorus, Euclidean

from final_state_prediction.systems.base import System


class Quadrotor2DSystem(System):
    """
    Quadrotor 2D system with 6D state space.

    State: [x, z, theta, x_dot, z_dot, theta_dot]
    - [x, z]: Euclidean positions
    - theta: FlatTorus angle
    - [x_dot, z_dot, theta_dot]: Euclidean velocities

    Manifold structure: Euclidean(2) + FlatTorus(1) + Euclidean(3)
    Input encoding: [x_norm, z_norm, sin(theta), cos(theta), vel_norm...] (dim 7)
    """

    def _create_manifold(self) -> Product:
        """Create Euclidean(2) + FlatTorus(1) + Euclidean(3) manifold."""
        return Product(
            input_dim=6,
            manifolds=[
                (Euclidean(), 2),  # x, z positions
                (FlatTorus(), 1),  # theta angle
                (Euclidean(), 3),  # x_dot, z_dot, theta_dot velocities
            ],
        )

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """
        Get initialization bounds for quadrotor 2D state.

        Bounds from dataset_description.json.

        Returns:
            Bounds for [x, z, theta, x_dot, z_dot, theta_dot].
        """
        return [
            (-1.0, 1.0),           # x: horizontal position
            (0.1, 1.5),            # z: altitude
            (-math.pi, math.pi),   # theta: pitch angle (FlatTorus)
            (-1.0, 1.0),           # x_dot: horizontal velocity
            (-1.0, 1.0),           # z_dot: vertical velocity
            (-8.0, 8.0),           # theta_dot: pitch angular velocity
        ]

    def _get_euclidean_mask(self) -> List[bool]:
        """
        Get mask indicating Euclidean dimensions.

        Returns:
            [True, True, False, True, True, True] - theta is FlatTorus, others Euclidean.
        """
        return [True, True, False, True, True, True]

    def _get_component_names(self) -> List[str]:
        """
        Get names for each distance component.

        Returns:
            Names for [x, z, theta, x_dot, z_dot, theta_dot] matching dist() output.
        """
        return ["x", "z", "theta", "x_dot", "z_dot", "theta_dot"]
