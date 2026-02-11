"""Bounds-based normalizer for Euclidean dimensions."""

from typing import List, Tuple
import torch
from torch import Tensor


class BoundsNormalizer:
    """Min-max normalizer using initialization bounds for Euclidean dimensions.

    Normalizes Euclidean dimensions to [-1, 1] using the formula:
        x_norm = 2 * (x - min) / (max - min) - 1

    Non-Euclidean dimensions (FlatTorus, Sphere, SO3) are left unchanged.
    """

    def __init__(
        self,
        bounds: List[Tuple[float, float]],
        euclidean_mask: List[bool],
    ):
        """
        Initialize normalizer with bounds and mask indicating Euclidean dimensions.

        Args:
            bounds: List of (min, max) tuples for each state dimension.
            euclidean_mask: Boolean mask indicating which dimensions are Euclidean
                           (True = Euclidean, needs normalization).
        """
        if len(bounds) != len(euclidean_mask):
            raise ValueError(
                f"Length mismatch: bounds has {len(bounds)} elements, "
                f"euclidean_mask has {len(euclidean_mask)}"
            )

        self.bounds = bounds
        self.euclidean_mask = euclidean_mask
        self.state_dim = len(bounds)

        # Identify Euclidean dimension indices
        self.euclidean_indices = [
            i for i, is_euc in enumerate(euclidean_mask) if is_euc
        ]
        self.num_euclidean = len(self.euclidean_indices)

        # Precompute normalization parameters for Euclidean dims only
        if self.num_euclidean > 0:
            self._mins = torch.tensor(
                [bounds[i][0] for i in self.euclidean_indices],
                dtype=torch.float32,
            )
            self._maxs = torch.tensor(
                [bounds[i][1] for i in self.euclidean_indices],
                dtype=torch.float32,
            )
            self._ranges = self._maxs - self._mins

            # Check for zero ranges
            if (self._ranges <= 0).any():
                bad_indices = [
                    self.euclidean_indices[i]
                    for i, r in enumerate(self._ranges)
                    if r <= 0
                ]
                raise ValueError(
                    f"Invalid bounds: min >= max for dimensions {bad_indices}"
                )
        else:
            self._mins = None
            self._maxs = None
            self._ranges = None

    def _ensure_device(self, x: Tensor) -> None:
        """Move precomputed tensors to same device as input if needed."""
        if self._mins is not None and self._mins.device != x.device:
            self._mins = self._mins.to(x.device, dtype=x.dtype)
            self._maxs = self._maxs.to(x.device, dtype=x.dtype)
            self._ranges = self._ranges.to(x.device, dtype=x.dtype)

    def normalize(self, x: Tensor) -> Tensor:
        """
        Normalize Euclidean dimensions to [-1, 1]. Non-Euclidean dims unchanged.

        Args:
            x: States tensor (..., state_dim)

        Returns:
            x_norm: Normalized states (..., state_dim)
        """
        if self.num_euclidean == 0:
            return x

        self._ensure_device(x)

        x_out = x.clone()
        euc_vals = x[..., self.euclidean_indices]

        # Min-max normalization to [-1, 1]
        # x_norm = 2 * (x - min) / (max - min) - 1
        x_out[..., self.euclidean_indices] = (
            2 * (euc_vals - self._mins) / self._ranges - 1
        )

        return x_out

    def denormalize(self, x_norm: Tensor) -> Tensor:
        """
        Inverse transform: [-1, 1] back to original scale.

        Args:
            x_norm: Normalized states (..., state_dim)

        Returns:
            x: Denormalized states (..., state_dim)
        """
        if self.num_euclidean == 0:
            return x_norm

        self._ensure_device(x_norm)

        x_out = x_norm.clone()
        euc_vals = x_norm[..., self.euclidean_indices]

        # Inverse: x = (x_norm + 1) / 2 * (max - min) + min
        x_out[..., self.euclidean_indices] = (
            (euc_vals + 1) / 2 * self._ranges + self._mins
        )

        return x_out

    def __repr__(self) -> str:
        return (
            f"BoundsNormalizer(state_dim={self.state_dim}, "
            f"num_euclidean={self.num_euclidean})"
        )
