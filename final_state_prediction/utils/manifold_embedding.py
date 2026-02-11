"""Manifold-aware input embedding and output decoding layers."""

import math
from typing import List, Tuple
import torch
import torch.nn as nn
from torch import Tensor

from flow_matching.utils.manifolds import Product, Euclidean, FlatTorus, Sphere, SO3
from final_state_prediction.utils.normalizer import BoundsNormalizer


class ManifoldEmbedding(nn.Module):
    """Embeds normalized states based on manifold structure.

    Applies appropriate embedding for each manifold component:
    - FlatTorus: θ → (sin θ, cos θ) - doubles dimension
    - Euclidean: pass-through (already normalized to [-1, 1])
    - Sphere: pass-through (already unit normalized)
    - SO3: pass-through (quaternions already unit normalized)

    This layer is parameter-free and differentiable.
    """

    def __init__(self, manifold: Product):
        """
        Initialize embedding layer from Product manifold.

        Args:
            manifold: Product manifold defining the state space structure.
        """
        super().__init__()
        self.manifold = manifold

        # Analyze manifold structure
        self.component_info = self._analyze_manifold()
        self.output_dim = self._compute_output_dim()

    def _analyze_manifold(self) -> List[Tuple[str, int, int]]:
        """
        Analyze manifold to get component information.

        Returns:
            List of (manifold_type, start_idx, dim) tuples for each component.
            manifold_type is one of: 'Euclidean', 'FlatTorus', 'Sphere', 'SO3'
        """
        info = []
        idx = 0

        for component, state_dim in zip(
            self.manifold.manifolds, self.manifold.dimensions
        ):
            if isinstance(component, Euclidean):
                manifold_type = "Euclidean"
            elif isinstance(component, FlatTorus):
                manifold_type = "FlatTorus"
            elif isinstance(component, Sphere):
                manifold_type = "Sphere"
            elif isinstance(component, SO3):
                manifold_type = "SO3"
            else:
                raise ValueError(
                    f"Unsupported manifold type: {type(component).__name__}"
                )

            info.append((manifold_type, idx, state_dim))
            idx += state_dim

        return info

    def _compute_output_dim(self) -> int:
        """
        Compute output dimension after embedding.

        FlatTorus doubles dimension (θ → sin, cos).
        Others keep same dimension.
        """
        output_dim = 0
        for manifold_type, _, dim in self.component_info:
            if manifold_type == "FlatTorus":
                output_dim += dim * 2  # sin and cos for each angle
            else:
                output_dim += dim
        return output_dim

    def forward(self, x: Tensor) -> Tensor:
        """
        Embed normalized state based on manifold structure.

        Args:
            x: Normalized state tensor (..., state_dim)

        Returns:
            Embedded state tensor (..., output_dim)
        """
        outputs = []

        for manifold_type, start_idx, dim in self.component_info:
            component = x[..., start_idx : start_idx + dim]

            if manifold_type == "FlatTorus":
                # Encode angles as sin/cos pairs
                outputs.append(torch.sin(component))
                outputs.append(torch.cos(component))
            else:
                # Euclidean, Sphere, SO3: pass-through
                outputs.append(component)

        return torch.cat(outputs, dim=-1)

    def extra_repr(self) -> str:
        components = [f"{t}({d})" for t, _, d in self.component_info]
        return f"components=[{', '.join(components)}], output_dim={self.output_dim}"


class ManifoldDecoder(nn.Module):
    """Decodes network outputs back to state space.

    Reverses the ManifoldEmbedding transformation:
    - FlatTorus: (sin, cos) → atan2(sin, cos) — halves dimension
    - Euclidean: denormalize [-1, 1] → original scale
    - Sphere: pass-through (already unit normalized by network)
    - SO3: normalize quaternion to unit length

    This layer is parameter-free and differentiable.
    """

    def __init__(self, manifold: Product, normalizer: BoundsNormalizer):
        """
        Initialize decoder from Product manifold and normalizer.

        Args:
            manifold: Product manifold defining the state space structure.
            normalizer: BoundsNormalizer for denormalizing Euclidean dimensions.
        """
        super().__init__()
        self.manifold = manifold
        self.normalizer = normalizer

        # Analyze manifold structure (for embedded space)
        self.component_info = self._analyze_manifold()

        # Compute embedded dimension (input to this decoder)
        self.embedded_dim = self._compute_embedded_dim()

    def _analyze_manifold(self) -> List[Tuple[str, int, int, int]]:
        """
        Analyze manifold to get component information.

        Returns:
            List of (manifold_type, embedded_start_idx, embedded_dim, state_dim) tuples.
        """
        info = []
        embedded_idx = 0
        state_idx = 0

        for component, state_dim in zip(
            self.manifold.manifolds, self.manifold.dimensions
        ):
            if isinstance(component, Euclidean):
                manifold_type = "Euclidean"
                embedded_dim = state_dim
            elif isinstance(component, FlatTorus):
                manifold_type = "FlatTorus"
                embedded_dim = state_dim * 2  # sin and cos
            elif isinstance(component, Sphere):
                manifold_type = "Sphere"
                embedded_dim = state_dim
            elif isinstance(component, SO3):
                manifold_type = "SO3"
                embedded_dim = state_dim  # quaternion (4D)
            else:
                raise ValueError(
                    f"Unsupported manifold type: {type(component).__name__}"
                )

            info.append((manifold_type, embedded_idx, embedded_dim, state_dim))
            embedded_idx += embedded_dim
            state_idx += state_dim

        return info

    def _compute_embedded_dim(self) -> int:
        """Compute embedded dimension (input to decoder)."""
        return sum(ed for _, _, ed, _ in self.component_info)

    def forward(self, x_embedded: Tensor) -> Tensor:
        """
        Decode embedded network output back to state space.

        Args:
            x_embedded: Embedded tensor from network (..., embedded_dim)

        Returns:
            x_state: Decoded state tensor (..., state_dim)
        """
        outputs = []

        for manifold_type, emb_start, emb_dim, state_dim in self.component_info:
            component = x_embedded[..., emb_start : emb_start + emb_dim]

            if manifold_type == "FlatTorus":
                # Decode sin/cos pairs back to angles using atan2
                # Component has shape (..., 2*n_angles) as [sin1, cos1, sin2, cos2, ...]
                # Wait, we embedded as [sin(all), cos(all)], not interleaved
                # Let's check the embedding: outputs.append(sin), outputs.append(cos)
                # So it's [sin_all, cos_all]
                n_angles = state_dim
                sin_vals = component[..., :n_angles]
                cos_vals = component[..., n_angles:]
                angles = torch.atan2(sin_vals, cos_vals)
                outputs.append(angles)

            elif manifold_type == "SO3":
                # Normalize quaternion to unit length
                quat = component / (torch.norm(component, dim=-1, keepdim=True) + 1e-8)
                outputs.append(quat)

            else:
                # Euclidean, Sphere: pass-through (denormalization happens later)
                outputs.append(component)

        # Concatenate to get state
        x_state = torch.cat(outputs, dim=-1)

        # Denormalize Euclidean dimensions
        x_state = self.normalizer.denormalize(x_state)

        return x_state

    def extra_repr(self) -> str:
        return f"embedded_dim={self.embedded_dim}, state_dim={self.manifold.total_state_dim}"


class TangentNormalizer:
    """Normalizer for tangent vectors based on state space bounds.

    Tangent bounds are derived from state space bounds:
    - Euclidean: max_tangent = max_state - min_state (max displacement)
    - FlatTorus: [-π, π] (shortest angular path)
    - SO3: [-π, π] per axis (max rotation angle)
    """

    def __init__(
        self,
        manifold: Product,
        bounds: List[Tuple[float, float]],
        euclidean_mask: List[bool],
    ):
        """
        Initialize tangent normalizer.

        Args:
            manifold: Product manifold defining the state space structure.
            bounds: List of (min, max) tuples for each state dimension.
            euclidean_mask: Boolean mask indicating which dimensions are Euclidean.
        """
        self.manifold = manifold
        self.bounds = bounds
        self.euclidean_mask = euclidean_mask

        # Compute tangent bounds for each component
        self.tangent_bounds = self._compute_tangent_bounds()
        self.tangent_dim = manifold.total_tangent_dim

        # Precompute normalization tensors
        self._mins = torch.tensor(
            [b[0] for b in self.tangent_bounds], dtype=torch.float32
        )
        self._maxs = torch.tensor(
            [b[1] for b in self.tangent_bounds], dtype=torch.float32
        )
        self._ranges = self._maxs - self._mins

    def _compute_tangent_bounds(self) -> List[Tuple[float, float]]:
        """
        Compute tangent bounds for each tangent dimension.

        Returns:
            List of (min, max) tuples for each tangent dimension.
        """
        tangent_bounds = []
        state_idx = 0

        for component, state_dim, tangent_dim in zip(
            self.manifold.manifolds,
            self.manifold.dimensions,
            self.manifold.tangent_dims,
        ):
            if isinstance(component, Euclidean):
                # Tangent bounds = state bounds range
                for i in range(state_dim):
                    state_min, state_max = self.bounds[state_idx + i]
                    max_disp = state_max - state_min
                    tangent_bounds.append((-max_disp, max_disp))

            elif isinstance(component, FlatTorus):
                # Tangent bounds = [-π, π] for angular displacement
                for _ in range(tangent_dim):
                    tangent_bounds.append((-math.pi, math.pi))

            elif isinstance(component, SO3):
                # SO3 tangent is 3D rotation vector, magnitude bounded by π
                for _ in range(tangent_dim):
                    tangent_bounds.append((-math.pi, math.pi))

            elif isinstance(component, Sphere):
                # Sphere tangent bounded by π (max geodesic distance)
                for _ in range(tangent_dim):
                    tangent_bounds.append((-math.pi, math.pi))

            else:
                raise ValueError(
                    f"Unsupported manifold type: {type(component).__name__}"
                )

            state_idx += state_dim

        return tangent_bounds

    def _ensure_device(self, x: Tensor) -> None:
        """Move precomputed tensors to same device as input if needed."""
        if self._mins.device != x.device:
            self._mins = self._mins.to(x.device, dtype=x.dtype)
            self._maxs = self._maxs.to(x.device, dtype=x.dtype)
            self._ranges = self._ranges.to(x.device, dtype=x.dtype)

    def normalize(self, u: Tensor) -> Tensor:
        """
        Normalize tangent vectors to [-1, 1].

        Args:
            u: Tangent vectors (..., tangent_dim)

        Returns:
            u_norm: Normalized tangent vectors (..., tangent_dim)
        """
        self._ensure_device(u)
        return 2 * (u - self._mins) / self._ranges - 1

    def denormalize(self, u_norm: Tensor) -> Tensor:
        """
        Denormalize tangent vectors from [-1, 1].

        Args:
            u_norm: Normalized tangent vectors (..., tangent_dim)

        Returns:
            u: Denormalized tangent vectors (..., tangent_dim)
        """
        self._ensure_device(u_norm)
        return (u_norm + 1) / 2 * self._ranges + self._mins

    def __repr__(self) -> str:
        return f"TangentNormalizer(tangent_dim={self.tangent_dim})"
