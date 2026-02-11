"""System implementations for different dynamical systems."""

from final_state_prediction.systems.base import System
from final_state_prediction.systems.pendulum import PendulumSystem
from final_state_prediction.systems.pendulum_cartesian import PendulumCartesianSystem
from final_state_prediction.systems.quadrotor2d import Quadrotor2DSystem
from final_state_prediction.systems.quadrotor3d import Quadrotor3DSystem
from final_state_prediction.systems.cartpole import CartPoleDMControlSystem, CartPolePyBulletSystem
from final_state_prediction.systems.mountain_car import MountainCarSystem
from final_state_prediction.systems.humanoid import HumanoidGetUpSystem

__all__ = [
    "System",
    "PendulumSystem",
    "PendulumCartesianSystem",
    "Quadrotor2DSystem",
    "Quadrotor3DSystem",
    "CartPoleDMControlSystem",
    "CartPolePyBulletSystem",
    "MountainCarSystem",
    "HumanoidGetUpSystem",
]


def create_system(config) -> System:
    """
    Factory function to create a system from configuration.

    Args:
        config: OmegaConf configuration with system parameters

    Returns:
        system: Instantiated System subclass
    """
    system_name = config.name.lower()

    if system_name == "pendulum":
        return PendulumSystem(config)
    elif system_name == "pendulum_cartesian":
        return PendulumCartesianSystem(config)
    elif system_name == "quadrotor2d":
        return Quadrotor2DSystem(config)
    elif system_name == "quadrotor3d":
        return Quadrotor3DSystem(config)
    elif system_name == "cartpole_dmcontrol":
        return CartPoleDMControlSystem(config)
    elif system_name == "cartpole_pybullet":
        return CartPolePyBulletSystem(config)
    elif system_name == "mountain_car":
        return MountainCarSystem(config)
    elif system_name == "humanoid_get_up":
        return HumanoidGetUpSystem(config)
    else:
        raise ValueError(f"Unknown system: {system_name}")
