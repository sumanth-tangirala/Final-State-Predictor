"""Model implementations."""

from final_state_prediction.models.direct_state_predictor import DirectStatePredictor
from final_state_prediction.models.tangent_space_predictor import TangentSpacePredictor

__all__ = [
    "DirectStatePredictor",
    "TangentSpacePredictor",
]


def create_model(model_config, system):
    """
    Factory function to create a model from configuration.

    Args:
        model_config: Model configuration
        system: System instance

    Returns:
        model: Instantiated model
    """
    model_type = model_config.type

    if model_type == "DirectStatePredictor":
        return DirectStatePredictor(system, model_config)
    elif model_type == "TangentSpacePredictor":
        return TangentSpacePredictor(system, model_config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
