"""Pendulum Cartesian system: 4D state in Cartesian coordinates."""

from typing import List, Tuple

from flow_matching.utils.manifolds import Product, Euclidean

from final_state_prediction.systems.base import System


class PendulumCartesianSystem(System):
    """
    Pendulum system in Cartesian coordinates with 4D state space.

    State: [px, py, vx, vy] - position and velocity in Cartesian frame
    All dimensions are Euclidean.

    Manifold structure: Euclidean(4)
    Input encoding: z-score normalization for all dims (dim 4)
    """

    def _create_manifold(self) -> Product:
        """Create Euclidean(4) manifold."""
        return Product(
            input_dim=4,
            manifolds=[
                (Euclidean(), 4),  # px, py, vx, vy
            ],
        )

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """Get initialization bounds for pendulum Cartesian state."""
        return [
            (-1.0, 1.0),   # px: x position (pendulum length ~1)
            (-1.0, 1.0),   # py: y position
            (-10.0, 10.0), # vx: x velocity
            (-10.0, 10.0), # vy: y velocity
        ]

    def _get_euclidean_mask(self) -> List[bool]:
        """All dimensions are Euclidean."""
        return [True, True, True, True]

    def _get_component_names(self) -> List[str]:
        """Get names for each distance component."""
        return ["px", "py", "vx", "vy"]
