"""Utilities for loading trajectory files and shuffled indices."""

from pathlib import Path
from typing import List, Tuple
import torch
from torch import Tensor
import numpy as np


def load_trajectory(data_dir: Path, trajectory_id: int, trajectory_dir: str = None) -> Tensor:
    """
    Load a single trajectory from file.

    Tries multiple possible directory names:
    - trajectories/
    - split_trajectories/

    Args:
        data_dir: Path to dataset directory (e.g., pendulum_lqr_5k)
        trajectory_id: Trajectory ID number
        trajectory_dir: Optional specific trajectory directory name

    Returns:
        trajectory: Tensor of shape (T, state_dim) where T is trajectory length
    """
    # Try multiple possible trajectory directories
    if trajectory_dir:
        dir_candidates = [trajectory_dir]
    else:
        dir_candidates = ["trajectories", "split_trajectories"]

    for dir_name in dir_candidates:
        traj_file = data_dir / dir_name / f"sequence_{trajectory_id}.txt"
        if traj_file.exists():
            # Load CSV file (no header)
            data = np.loadtxt(traj_file, delimiter=",", dtype=np.float32)
            # Convert to torch tensor
            return torch.from_numpy(data)

    # If not found, raise error
    raise FileNotFoundError(
        f"Trajectory file not found for id {trajectory_id} in {data_dir}. "
        f"Tried directories: {', '.join(dir_candidates)}"
    )


def load_shuffled_indices(data_dir: Path, indices_file: str = "shuffled_indices.txt") -> List[int]:
    """
    Load shuffled trajectory indices from file.

    Looks in train_test_splits/ directory first, then falls back to root.

    Args:
        data_dir: Path to dataset directory
        indices_file: Name of shuffled indices file

    Returns:
        indices: List of trajectory IDs in shuffled order
    """
    # Build list of candidate paths to try
    candidates = []

    # Try train_test_splits directory first (new structure)
    train_test_splits_dir = data_dir / "train_test_splits"
    if train_test_splits_dir.exists():
        candidates.append(train_test_splits_dir / indices_file)
        candidates.append(train_test_splits_dir / "shuffled_indices.txt")
        candidates.append(train_test_splits_dir / "shuffled_indices_0.txt")

    # Fall back to root directory (old structure)
    candidates.append(data_dir / indices_file)
    candidates.append(data_dir / "shuffled_indices.txt")
    candidates.append(data_dir / "shuffled_indices_0.txt")

    for indices_path in candidates:
        if indices_path.exists():
            # Load indices (one per line)
            # Handles both formats:
            # - Plain integers: "1755"
            # - Filenames: "sequence_1755.txt"
            with open(indices_path, "r") as f:
                indices = []
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # Try to parse as integer first
                    try:
                        indices.append(int(line))
                    except ValueError:
                        # Extract integer from filename like "sequence_1755.txt"
                        if line.startswith("sequence_") and line.endswith(".txt"):
                            idx = int(line[len("sequence_"):-len(".txt")])
                            indices.append(idx)
                        else:
                            raise ValueError(f"Cannot parse index from line: {line}")
            return indices

    # If none found, raise error with helpful message
    raise FileNotFoundError(
        f"No shuffled indices file found in {data_dir}. "
        f"Tried train_test_splits/ directory and root directory."
    )


def load_final_states(data_dir: Path, state_dim: int) -> Tuple[Tensor, Tensor]:
    """
    Load evaluation pairs from final_states.txt.

    The file contains (start_state, final_state) pairs, one per line.
    Each line has 2 * state_dim comma-separated values.

    Args:
        data_dir: Path to dataset directory
        state_dim: Dimension of the state space

    Returns:
        start_states: Tensor of start states (N, state_dim)
        final_states: Tensor of final states (N, state_dim)
    """
    # Look in train_test_splits directory
    final_states_path = data_dir / "train_test_splits" / "final_states.txt"

    if not final_states_path.exists():
        raise FileNotFoundError(
            f"final_states.txt not found at {final_states_path}"
        )

    # Load all data
    data = np.loadtxt(final_states_path, delimiter=",", dtype=np.float32)

    # Verify shape
    expected_cols = 2 * state_dim
    if data.shape[1] != expected_cols:
        raise ValueError(
            f"final_states.txt has {data.shape[1]} columns, "
            f"expected {expected_cols} (2 * state_dim={state_dim})"
        )

    # Split into start and final states
    start_states = torch.from_numpy(data[:, :state_dim])
    final_states = torch.from_numpy(data[:, state_dim:])

    return start_states, final_states


def load_test_set(data_dir: Path) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Load test set from test_set.txt.

    Format: init_state, final_state, label (one per line)

    Args:
        data_dir: Path to dataset directory

    Returns:
        init_states: Tensor of initial states (N, state_dim)
        final_states: Tensor of final states (N, state_dim)
        labels: Tensor of ground truth labels (N,) - 0=failure, 1=success
    """
    test_set_path = data_dir / "test_set.txt"

    if not test_set_path.exists():
        raise FileNotFoundError(f"test_set.txt not found at {test_set_path}")

    # Load all data
    data = np.loadtxt(test_set_path, delimiter=",", dtype=np.float32)

    # Format: init_state (state_dim) + final_state (state_dim) + label (1)
    # So state_dim = (num_cols - 1) / 2
    num_cols = data.shape[1]
    state_dim = (num_cols - 1) // 2

    init_states = torch.from_numpy(data[:, :state_dim])
    final_states = torch.from_numpy(data[:, state_dim : 2 * state_dim])
    labels = torch.from_numpy(data[:, -1]).long()

    return init_states, final_states, labels


def compute_normalization_stats(
    trajectories: List[Tensor], euclidean_dims: List[int]
) -> Tuple[Tensor, Tensor]:
    """
    Compute mean and std for Euclidean dimensions across trajectories.

    Args:
        trajectories: List of trajectory tensors (each of shape (T, state_dim))
        euclidean_dims: Indices of Euclidean dimensions to normalize

    Returns:
        mean: Mean values for Euclidean dims (len(euclidean_dims),)
        std: Std values for Euclidean dims (len(euclidean_dims),)
    """
    # Concatenate all trajectories
    all_states = torch.cat(trajectories, dim=0)  # (total_T, state_dim)

    # Extract Euclidean dimensions
    euclidean_states = all_states[:, euclidean_dims]  # (total_T, len(euclidean_dims))

    # Compute statistics
    mean = euclidean_states.mean(dim=0)
    std = euclidean_states.std(dim=0)

    # Avoid division by zero
    std = torch.clamp(std, min=1e-6)

    return mean, std
