"""
Endpoint prediction baselines for trajectory forecasting on Riemannian manifolds.
"""

__version__ = "0.1.0"

from final_state_prediction.systems import (
    System,
    PendulumSystem,
    Quadrotor2DSystem,
    Quadrotor3DSystem,
    create_system,
)
from final_state_prediction.models import (
    DirectStatePredictor,
    TangentSpacePredictor,
    create_model,
)
from final_state_prediction.data import (
    TrajectoryEndpointDataset,
    load_trajectory,
    load_shuffled_indices,
)
from final_state_prediction.classification import StateClassifier, ROAEvaluator

__all__ = [
    "System",
    "PendulumSystem",
    "Quadrotor2DSystem",
    "Quadrotor3DSystem",
    "create_system",
    "DirectStatePredictor",
    "TangentSpacePredictor",
    "create_model",
    "TrajectoryEndpointDataset",
    "load_trajectory",
    "load_shuffled_indices",
    "StateClassifier",
    "ROAEvaluator",
]
