"""Quadrotor 3D system: [x, y, z, qw, qx, qy, qz, x_dot, y_dot, z_dot, p, q, r]."""

import math
from typing import List, Tuple

import torch
from torch import Tensor
from flow_matching.utils.manifolds import Product, Euclidean, SO3

from final_state_prediction.systems.base import System


def euler_to_quaternion(euler: Tensor) -> Tensor:
    """
    Convert Euler angles (ZYX convention) to quaternion.

    Args:
        euler: Euler angles (..., 3) as [phi (roll), theta (pitch), psi (yaw)]

    Returns:
        quat: Quaternion (..., 4) as [qw, qx, qy, qz]
    """
    phi = euler[..., 0]    # roll (about x)
    theta = euler[..., 1]  # pitch (about y)
    psi = euler[..., 2]    # yaw (about z)

    # Half angles
    c_phi = torch.cos(phi / 2)
    s_phi = torch.sin(phi / 2)
    c_theta = torch.cos(theta / 2)
    s_theta = torch.sin(theta / 2)
    c_psi = torch.cos(psi / 2)
    s_psi = torch.sin(psi / 2)

    # ZYX convention quaternion
    qw = c_phi * c_theta * c_psi + s_phi * s_theta * s_psi
    qx = s_phi * c_theta * c_psi - c_phi * s_theta * s_psi
    qy = c_phi * s_theta * c_psi + s_phi * c_theta * s_psi
    qz = c_phi * c_theta * s_psi - s_phi * s_theta * c_psi

    return torch.stack([qw, qx, qy, qz], dim=-1)


def convert_euler_state_to_quaternion(state_euler: Tensor) -> Tensor:
    """
    Convert Quadrotor3D state from Euler angles to quaternion representation.

    Args:
        state_euler: State with Euler angles (..., 12)
            [x, y, z, phi, theta, psi, x_dot, y_dot, z_dot, p, q, r]

    Returns:
        state_quat: State with quaternion (..., 13)
            [x, y, z, qw, qx, qy, qz, x_dot, y_dot, z_dot, p, q, r]
    """
    pos = state_euler[..., 0:3]      # x, y, z
    euler = state_euler[..., 3:6]    # phi, theta, psi
    vel = state_euler[..., 6:12]     # x_dot, y_dot, z_dot, p, q, r

    quat = euler_to_quaternion(euler)

    return torch.cat([pos, quat, vel], dim=-1)


class Quadrotor3DSystem(System):
    """
    Quadrotor 3D system with 13D state space (quaternion representation).

    State: [x, y, z, qw, qx, qy, qz, x_dot, y_dot, z_dot, p, q, r]
    - [x, y, z]: Euclidean positions (3D)
    - [qw, qx, qy, qz]: SO3 unit quaternion orientation (4D state, 3D tangent)
    - [x_dot, y_dot, z_dot, p, q, r]: Euclidean velocities (6D)

    Manifold structure: Euclidean(3) + SO3(state=4, tangent=3) + Euclidean(6)
    - State dim: 13
    - Tangent dim: 12

    Input encoding: [pos_norm (3), quat (4), vel_norm (6)] = 13D
    """

    def _create_manifold(self) -> Product:
        """Create Euclidean(3) + SO3 + Euclidean(6) manifold."""
        return Product(
            input_dim=13,
            manifolds=[
                (Euclidean(), 3),     # x, y, z positions
                (SO3(), 4, 3),        # quaternion: state_dim=4, tangent_dim=3
                (Euclidean(), 6),     # x_dot, y_dot, z_dot, p, q, r velocities
            ],
        )

    def _get_bounds(self) -> List[Tuple[float, float]]:
        """
        Get initialization bounds for quadrotor 3D state.

        Note: SO3 quaternion dimensions have placeholder bounds (not used for
        normalization since euclidean_mask is False for those dimensions).

        Returns:
            Bounds for [x, y, z, qw, qx, qy, qz, x_dot, y_dot, z_dot, p, q, r].
        """
        return [
            # Positions (Euclidean)
            (-1.8, 1.8),           # x
            (-1.8, 1.8),           # y
            (0.1, 3.0),            # z
            # Quaternion (SO3) - placeholder bounds, not used
            (-1.0, 1.0),           # qw
            (-1.0, 1.0),           # qx
            (-1.0, 1.0),           # qy
            (-1.0, 1.0),           # qz
            # Velocities (Euclidean)
            (-3.0, 3.0),           # x_dot
            (-3.0, 3.0),           # y_dot
            (-3.0, 3.0),           # z_dot
            (-24.0, 24.0),         # p (roll rate)
            (-24.0, 24.0),         # q (pitch rate)
            (-24.0, 24.0),         # r (yaw rate)
        ]

    def _get_euclidean_mask(self) -> List[bool]:
        """
        Get mask indicating Euclidean dimensions.

        Returns:
            Mask with True for Euclidean, False for SO3 quaternion.
            [True, True, True, False, False, False, False, True, True, True, True, True, True]
        """
        return [
            True, True, True,           # x, y, z (Euclidean)
            False, False, False, False, # qw, qx, qy, qz (SO3)
            True, True, True,           # x_dot, y_dot, z_dot (Euclidean)
            True, True, True,           # p, q, r (Euclidean)
        ]

    def _get_component_names(self) -> List[str]:
        """
        Get names for each distance component.

        Note: SO3 has 4D state but returns 1D distance (geodesic angle).

        Returns:
            Names for [x, y, z, rotation, x_dot, y_dot, z_dot, p, q, r] matching dist() output.
        """
        return ["x", "y", "z", "rotation", "x_dot", "y_dot", "z_dot", "p", "q", "r"]

    def _get_component_bounds(self) -> List[Tuple[float, float]]:
        """
        Get bounds for each distance component.

        Note: SO3 rotation distance is geodesic angle in [0, π], so we use (0, π) as bounds.
        Other components use their state bounds.

        Returns:
            Bounds for [x, y, z, rotation, x_dot, y_dot, z_dot, p, q, r].
        """
        return [
            # Positions (Euclidean)
            (-1.8, 1.8),           # x
            (-1.8, 1.8),           # y
            (0.1, 3.0),            # z
            # Rotation (SO3 geodesic distance is in [0, π])
            (0.0, math.pi),        # rotation angle
            # Velocities (Euclidean)
            (-3.0, 3.0),           # x_dot
            (-3.0, 3.0),           # y_dot
            (-3.0, 3.0),           # z_dot
            (-24.0, 24.0),         # p (roll rate)
            (-24.0, 24.0),         # q (pitch rate)
            (-24.0, 24.0),         # r (yaw rate)
        ]
