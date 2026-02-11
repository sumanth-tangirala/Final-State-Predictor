"""Humanoid Get Up system: 67D state space."""

from typing import List, Tuple

import torch
from torch import Tensor
from flow_matching.utils.manifolds import Product, Euclidean, Sphere

from final_state_prediction.systems.base import System


class HumanoidGetUpSystem(System):
    """
    Humanoid Get Up system with 67D state space.

    State structure (67 dimensions):
    - joint_angles (0-20): 21 joint angles (Euclidean)
    - head_height (21): 1 head height (Euclidean)
    - extremities (22-33): 12 extremity positions (Euclidean)
    - torso_vertical (34-36): 3D unit sphere embedding for 2 angular DOF (Sphere)
    - com_velocity (37-39): 3D center of mass velocity (Euclidean)
    - velocity (40-66): 27 velocity measurements (Euclidean)

    Manifold structure: Euclidean(34) + Sphere(3D embedding) + Euclidean(30)
    Input encoding: z-score normalization for Euclidean dims, sphere coords kept as-is
    """

    def _create_manifold(self) -> Product:
        """Create Euclidean(34) + Sphere(3D) + Euclidean(30) manifold."""
        return Product(
            input_dim=67,
            manifolds=[
                (Euclidean(), 34),  # joint_angles, head_height, extremities
                (Sphere(), 3),      # torso_vertical (unit sphere)
                (Euclidean(), 30),  # com_velocity, velocity
            ],
        )

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """Get initialization bounds for humanoid state."""
        bounds = []
        # joint_angles (21 dims): typical joint angle range
        bounds.extend([(-3.14, 3.14)] * 21)
        # head_height (1 dim)
        bounds.append((0.0, 2.0))
        # extremities (12 dims): position range
        bounds.extend([(-2.0, 2.0)] * 12)
        # torso_vertical (3 dims): unit sphere, placeholder bounds
        bounds.extend([(-1.0, 1.0)] * 3)
        # com_velocity (3 dims)
        bounds.extend([(-5.0, 5.0)] * 3)
        # velocity (27 dims)
        bounds.extend([(-10.0, 10.0)] * 27)
        return bounds

    def _get_euclidean_mask(self) -> List[bool]:
        """Torso vertical is Sphere, others are Euclidean."""
        mask = []
        mask.extend([True] * 34)   # joint_angles, head_height, extremities
        mask.extend([False] * 3)   # torso_vertical (Sphere)
        mask.extend([True] * 30)   # com_velocity, velocity
        return mask

    def _get_component_names(self) -> List[str]:
        """
        Get names for each distance component.

        Note: Sphere(3) returns 1 distance, so total is 34 + 1 + 30 = 65.
        """
        names = []
        # joint_angles (21 dims)
        for i in range(21):
            names.append(f"joint_{i}")
        # head_height (1 dim)
        names.append("head_height")
        # extremities (12 dims)
        for i in range(12):
            names.append(f"extrem_{i}")
        # torso_vertical (1 distance from Sphere)
        names.append("torso_vertical")
        # com_velocity (3 dims)
        names.extend(["com_vx", "com_vy", "com_vz"])
        # velocity (27 dims)
        for i in range(27):
            names.append(f"vel_{i}")
        return names

    def is_success(self, state: Tensor) -> Tensor:
        """
        Check if humanoid has successfully stood up.

        Success criteria (composite):
        - head_height (index 21) >= threshold (default 1.4m)
        - torso_vertical_z (index 36) >= threshold (default 0.9)
        - com_horizontal_speed (indices 37, 38) < threshold (default 0.2)

        Args:
            state: Single state (state_dim,) or batch (N, state_dim)

        Returns:
            success: Single bool or tensor of bools (N,)
        """
        is_batched = state.ndim > 1
        if not is_batched:
            state = state.unsqueeze(0)

        success_cfg = self.config.success

        if success_cfg.type == "composite":
            # Head height check
            head_height = state[..., 21]
            head_ok = head_height >= success_cfg.head_height_threshold

            # Torso vertical check (z-component of torso_vertical)
            torso_z = state[..., 36]
            torso_ok = torso_z >= success_cfg.torso_vertical_threshold

            # COM horizontal speed check
            com_vx = state[..., 37]
            com_vy = state[..., 38]
            com_horizontal_speed = torch.sqrt(com_vx**2 + com_vy**2)
            com_ok = com_horizontal_speed < success_cfg.com_speed_threshold

            result = head_ok & torso_ok & com_ok
        elif success_cfg.type == "head_height_only":
            # Simple head height threshold (for some datasets)
            head_height = state[..., 21]
            result = head_height >= success_cfg.threshold
        else:
            return super().is_success(state)

        if not is_batched:
            return result.item()
        return result
