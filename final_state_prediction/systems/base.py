"""Base System class for dynamical systems with manifold structure."""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Union
import math
import torch
from torch import Tensor
from flow_matching.utils.manifolds import Product

from final_state_prediction.utils.normalizer import BoundsNormalizer
from final_state_prediction.utils.manifold_embedding import (
    ManifoldEmbedding,
    ManifoldDecoder,
    TangentNormalizer,
)


class System(ABC):
    """
    Base class for dynamical systems with Product manifold structure.

    Each system encapsulates:
    - Product manifold defining geometric structure
    - Input encoding (sin/cos for angles, z-score for Euclidean)
    - Success/failure classification criteria
    - Loss computation using manifold distances
    """

    def __init__(self, config):
        """
        Initialize system from configuration.

        Args:
            config: OmegaConf configuration with system parameters
        """
        self.config = config
        self.name = config.name

        # Create manifold (must be done first as other things depend on it)
        self.manifold = self._create_manifold()
        self.state_dim = self.manifold.total_state_dim
        self.tangent_dim = self.manifold.total_tangent_dim

        # Get bounds and create normalizer
        bounds = self._get_bounds()
        euclidean_mask = self._get_euclidean_mask()
        self.normalizer = BoundsNormalizer(bounds, euclidean_mask)

        # Create manifold embedding and decoder layers
        self.embedding = ManifoldEmbedding(self.manifold)
        self.decoder = ManifoldDecoder(self.manifold, self.normalizer)
        self.input_dim = self.embedding.output_dim

        # Create tangent normalizer for TangentSpacePredictor
        self.tangent_normalizer = TangentNormalizer(
            self.manifold, bounds, euclidean_mask
        )

        # Compute loss weights based on log(range) of each dimension
        self.loss_weights = self._compute_loss_weights(bounds)

    @abstractmethod
    def _create_manifold(self) -> Product:
        """Create the Product manifold for this system."""
        pass

    @abstractmethod
    def _get_bounds(self) -> List[Tuple[float, float]]:
        """
        Get initialization bounds for each state dimension.

        Returns:
            List of (min, max) tuples for each state dimension.
        """
        pass

    @abstractmethod
    def _get_euclidean_mask(self) -> List[bool]:
        """
        Get mask indicating which dimensions are Euclidean.

        Returns:
            List of booleans, True for Euclidean dimensions.
        """
        pass

    @abstractmethod
    def _get_component_names(self) -> List[str]:
        """
        Get names for each distance component returned by manifold.dist().

        Note: For manifolds like SO3, the distance dimension may differ from
        the state dimension (e.g., SO3 has 4D quaternion state but 1D distance).

        Returns:
            List of component names matching manifold.dist() output dimension.
        """
        pass

    def _get_component_bounds(self) -> List[Tuple[float, float]]:
        """
        Get bounds for each distance component returned by manifold.dist().

        Override this in subclasses to provide component-specific bounds.
        Default implementation uses state bounds directly.

        Returns:
            List of (min_range, max_range) for each distance component.
        """
        return self._get_bounds()

    def _compute_loss_weights(self, bounds: List[Tuple[float, float]]) -> Tensor:
        """
        Compute loss weights proportional to log(range) for each distance component.

        Dimensions with larger ranges get higher weights. This helps balance
        the contribution of each dimension to the loss.

        Args:
            bounds: List of (min, max) tuples (unused, kept for compatibility).

        Returns:
            weights: Tensor of weights (num_components,) normalized to sum to num_components.
        """
        # Get bounds per distance component
        component_bounds = self._get_component_bounds()

        # Compute range for each component
        ranges = []
        for lower, upper in component_bounds:
            range_val = abs(upper - lower)
            # Use log(1 + range) to handle small ranges and avoid log(0)
            ranges.append(math.log(1.0 + range_val))

        # Convert to tensor
        weights = torch.tensor(ranges, dtype=torch.float32)

        # Normalize so weights sum to num_components (preserves loss scale)
        weights = weights * (len(weights) / weights.sum())

        return weights

    @property
    def component_names(self) -> List[str]:
        """Names for each distance component (for logging)."""
        return self._get_component_names()

    def encode_state(self, x: Tensor) -> Tensor:
        """
        Encode state for network input.

        Pipeline: raw_state → normalize → embed → network input

        Args:
            x: Raw states (..., state_dim)

        Returns:
            x_enc: Encoded states (..., input_dim)
        """
        x_norm = self.normalizer.normalize(x)
        x_enc = self.embedding(x_norm)
        return x_enc

    def decode_state(self, x_enc: Tensor) -> Tensor:
        """
        Decode network output back to state space.

        Pipeline: network output → decode → projx → final state

        Args:
            x_enc: Encoded states from network (..., input_dim)

        Returns:
            x: Decoded and projected states (..., state_dim)
        """
        x_raw = self.decoder(x_enc)
        x_proj = self.manifold.projx(x_raw)
        return x_proj

    def decode_tangent(self, u_norm: Tensor) -> Tensor:
        """
        Decode normalized tangent vector from network output.

        Args:
            u_norm: Normalized tangent vectors (..., tangent_dim)

        Returns:
            u: Denormalized tangent vectors (..., tangent_dim)
        """
        return self.tangent_normalizer.denormalize(u_norm)

    def project_state(self, x: Tensor) -> Tensor:
        """
        Project state to manifold.

        Args:
            x: States (..., state_dim)

        Returns:
            x_proj: Projected states (..., state_dim)
        """
        return self.manifold.projx(x)

    def project_tangent(self, x: Tensor, u: Tensor) -> Tensor:
        """
        Project tangent vector at state x.

        Args:
            x: States (..., state_dim)
            u: Tangent vectors (..., tangent_dim)

        Returns:
            u_proj: Projected tangent vectors (..., tangent_dim)
        """
        return self.manifold.proju(x, u)

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        """
        Exponential map: move from x along tangent u.

        Args:
            x: States (..., state_dim)
            u: Tangent vectors (..., tangent_dim)

        Returns:
            y: New states (..., state_dim)
        """
        return self.manifold.expmap(x, u)

    def compute_loss(self, y_pred: Tensor, y_true: Tensor, use_weights: bool = True) -> Tensor:
        """
        Compute geodesic loss using Product manifold distances.

        Args:
            y_pred: Predicted endpoint states (..., state_dim)
            y_true: True endpoint states (..., state_dim)
            use_weights: Whether to apply loss weights (default: True)

        Returns:
            loss: Scalar loss (weighted mean squared geodesic distance)
        """
        # Get per-manifold distances: (..., num_components)
        dists = self.manifold.dist(y_pred, y_true)

        if use_weights:
            # Move weights to same device as dists
            weights = self.loss_weights.to(dists.device)
            # Weighted squared distances
            weighted_sq_dists = weights * (dists ** 2)
            return weighted_sq_dists.sum(dim=-1).mean()
        else:
            # Unweighted (original behavior)
            return (dists ** 2).sum(dim=-1).mean()

    def compute_per_component_errors(
        self, y_pred: Tensor, y_true: Tensor, use_weights: bool = False
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute per-component geodesic errors.

        Args:
            y_pred: Predicted states (N, state_dim)
            y_true: True states (N, state_dim)
            use_weights: Whether to apply loss weights (default: False for interpretability)

        Returns:
            mse_per_component: Mean squared error per component (num_components,)
            mae_per_component: Mean absolute error per component (num_components,)
        """
        dists = self.manifold.dist(y_pred, y_true)  # (N, num_components)

        if use_weights:
            weights = self.loss_weights.to(dists.device)
            mse = (weights * (dists ** 2)).mean(dim=0)
            mae = (weights * dists).mean(dim=0)
        else:
            mse = (dists ** 2).mean(dim=0)  # (num_components,)
            mae = dists.mean(dim=0)  # (num_components,)

        return mse, mae

    def get_loss_weights(self) -> dict:
        """
        Get loss weights as a dictionary mapping component names to weights.

        Returns:
            Dictionary of {component_name: weight}
        """
        return {
            name: weight
            for name, weight in zip(self.component_names, self.loss_weights.tolist())
        }

    def is_success(self, state: Union[Tensor, Tensor]) -> Union[bool, Tensor]:
        """
        Check if a state (or batch of states) satisfies success criterion.

        Args:
            state: Single state (state_dim,) or batch (N, state_dim)

        Returns:
            success: Single bool or tensor of bools (N,)
        """
        # Check if single state or batch
        is_batched = state.ndim > 1
        if not is_batched:
            state = state.unsqueeze(0)

        success_cfg = self.config.success

        if success_cfg.type == "euclidean_norm":
            # Distance from goal state
            goal = torch.tensor(
                success_cfg.goal_state, device=state.device, dtype=state.dtype
            )
            dist = torch.norm(state - goal, dim=-1)
            result = dist < success_cfg.threshold
        else:
            raise ValueError(f"Unknown success type: {success_cfg.type}")

        # Return scalar bool if input was single state
        if not is_batched:
            return result.item()
        return result

    def is_failure(self, state: Union[Tensor, Tensor]) -> Union[bool, Tensor]:
        """
        Check if a state (or batch of states) satisfies failure criterion.

        Args:
            state: Single state (state_dim,) or batch (N, state_dim)

        Returns:
            failure: Single bool or tensor of bools (N,)
        """
        # Check if single state or batch
        is_batched = state.ndim > 1
        if not is_batched:
            state = state.unsqueeze(0)

        failure_cfg = self.config.failure

        if not failure_cfg.enabled:
            # No explicit failure criterion; return all False
            result = torch.zeros(state.shape[0], dtype=torch.bool, device=state.device)
        elif failure_cfg.type == "bounds":
            # Check if any coordinate exceeds bounds
            result = torch.zeros(state.shape[0], dtype=torch.bool, device=state.device)

            for i, (name, bounds) in enumerate(failure_cfg.bounds.items()):
                if bounds is None:  # Skip periodic dimensions
                    continue

                lower, upper = bounds
                # State exceeds bounds if outside [lower, upper]
                out_of_bounds = (state[:, i] < lower) | (state[:, i] > upper)
                result = result | out_of_bounds
        else:
            raise ValueError(f"Unknown failure type: {failure_cfg.type}")

        # Return scalar bool if input was single state
        if not is_batched:
            return result.item()
        return result

    def is_invalid(self, state: Union[Tensor, Tensor]) -> Union[bool, Tensor]:
        """
        Check if a state is invalid (neither success nor failure).

        Only applicable for systems with explicit failure criteria.

        Args:
            state: Single state (state_dim,) or batch (N, state_dim)

        Returns:
            invalid: Single bool or tensor of bools (N,)
        """
        if not self.config.failure.enabled:
            # No trichotomy; everything is either success or failure
            return False if isinstance(state, Tensor) and state.ndim == 1 else \
                   torch.zeros(state.shape[0], dtype=torch.bool, device=state.device)

        success = self.is_success(state)
        failure = self.is_failure(state)

        # Invalid = not success and not failure
        return ~success & ~failure

    def classify_state(self, state: Union[Tensor, Tensor]) -> Union[str, Tensor]:
        """
        Classify a state as 'success', 'failure', or 'invalid'.

        Args:
            state: Single state (state_dim,) or batch (N, state_dim)

        Returns:
            label: Single string or tensor of integers (N,)
                   0 = failure, 1 = success, 2 = invalid (if applicable)
        """
        is_batched = state.ndim > 1

        success = self.is_success(state)
        failure = self.is_failure(state)

        if is_batched:
            # Return tensor of class labels
            # 0 = failure, 1 = success, 2 = invalid
            labels = torch.zeros(state.shape[0], dtype=torch.long, device=state.device)
            labels[success] = 1

            if self.config.failure.enabled:
                invalid = ~success & ~failure
                labels[invalid] = 2

            return labels
        else:
            # Return string for single state
            if success:
                return "success"
            elif failure:
                return "failure"
            else:
                return "invalid"

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"state_dim={self.state_dim}, "
            f"tangent_dim={self.tangent_dim}, "
            f"input_dim={self.input_dim})"
        )
