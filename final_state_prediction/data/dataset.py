"""Trajectory endpoint pair dataset."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple
import torch
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

from final_state_prediction.data.trajectory_loader import (
    load_trajectory,
    load_shuffled_indices,
    load_test_set,
)
from final_state_prediction.systems.base import System


def _maybe_convert_euler_to_quaternion(traj: Tensor, system: System) -> Tensor:
    """
    Convert Euler angle trajectory to quaternion if needed for Quadrotor3D.

    Args:
        traj: Loaded trajectory (T, loaded_dim)
        system: System instance

    Returns:
        Converted trajectory (T, state_dim)
    """
    # Check if this is Quadrotor3D with SO3 (expects 13D state but data is 12D Euler)
    from final_state_prediction.systems.quadrotor3d import (
        Quadrotor3DSystem,
        convert_euler_state_to_quaternion,
    )

    if isinstance(system, Quadrotor3DSystem) and traj.shape[-1] == 12:
        # Convert from Euler (12D) to quaternion (13D)
        traj = convert_euler_state_to_quaternion(traj)

    return traj


class TrajectoryEndpointDataset(Dataset):
    """
    Dataset of (start_state, end_state) pairs from trajectories.

    Used for training and validation. Loads trajectories by ID and creates
    all (intermediate_state, final_state) pairs from each trajectory.

    Args:
        data_dir: Path to dataset directory
        system: System instance for manifold operations
        split: 'train' or 'val'
        config: Dataset configuration
        trajectory_ids: List of trajectory IDs for this split
    """

    def __init__(
        self,
        data_dir: Path,
        system: System,
        split: str,
        config,
        trajectory_ids: List[int],
    ):
        self.data_dir = Path(data_dir)
        self.system = system
        self.split = split
        self.config = config
        self.trajectory_ids = trajectory_ids

        # Load and process all trajectories for this split
        # Stored as contiguous tensors for efficiency
        self.x_t_enc, self.x_t_raw, self.x_T = self._load_data()

    def _load_single_trajectory(self, traj_id: int) -> Tensor:
        """Load and preprocess a single trajectory."""
        # Load trajectory
        traj = load_trajectory(self.data_dir, traj_id)  # (T, loaded_dim)

        # Convert Euler to quaternion if needed (for Quadrotor3D)
        traj = _maybe_convert_euler_to_quaternion(traj, self.system)

        # Project to manifold if enabled
        if self.config.project_to_manifold:
            traj = self.system.project_state(traj)

        return traj

    def _load_data(self) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Load all data from trajectories using parallel I/O.

        Returns:
            x_t_enc: Encoded start states (N, input_dim)
            x_t_raw: Raw start states (N, state_dim)
            x_T: Target end states (N, state_dim)
        """
        # Determine number of workers (limited by CPU cores and number of trajectories)
        num_workers = min(os.cpu_count() or 16, len(self.trajectory_ids))

        # Load trajectories in parallel
        trajectories = {}
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all loading tasks
            future_to_id = {
                executor.submit(self._load_single_trajectory, traj_id): traj_id
                for traj_id in self.trajectory_ids
            }

            # Collect results with progress bar
            for future in tqdm(
                as_completed(future_to_id),
                total=len(self.trajectory_ids),
                desc=f"Loading {self.split} trajectories",
            ):
                traj_id = future_to_id[future]
                trajectories[traj_id] = future.result()

        # Create pairs from loaded trajectories (preserving order)
        # Batch encode all states at once for efficiency
        all_x_t_raw = []
        all_x_T = []

        for traj_id in self.trajectory_ids:
            traj = trajectories[traj_id]
            x_T = traj[-1]  # Final state

            # All intermediate states become start states
            for t in range(len(traj) - 1):
                all_x_t_raw.append(traj[t])
                all_x_T.append(x_T)

        # Stack into contiguous tensors
        all_x_t_raw = torch.stack(all_x_t_raw)  # (N, state_dim)
        all_x_T = torch.stack(all_x_T)  # (N, state_dim)

        # Batch encode all states at once
        all_x_t_enc = self.system.encode_state(all_x_t_raw)  # (N, input_dim)

        return all_x_t_enc, all_x_t_raw, all_x_T

    def __len__(self) -> int:
        return len(self.x_t_enc)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Get a single (start, start_raw, end) pair.

        Returns:
            x_t_enc: Encoded start state (input_dim,)
            x_t_raw: Raw start state (state_dim,)
            x_T: Target end state (state_dim,)
        """
        return self.x_t_enc[idx], self.x_t_raw[idx], self.x_T[idx]


class EvaluationDataset(Dataset):
    """
    Dataset of (start_state, final_state, label) for evaluation.

    Loads pre-computed pairs from test_set.txt in the dataset directory.
    Used only for final evaluation after training, not during training.

    Format of test_set.txt: init_state, final_state, label (one per line)
    Labels: 0=failure, 1=success

    Args:
        data_dir: Path to dataset directory
        system: System instance for manifold operations and encoding
    """

    def __init__(self, data_dir: Path, system: System):
        self.data_dir = Path(data_dir)
        self.system = system

        # Load test set (init_states, final_states, labels)
        self.start_states, self.final_states, self.labels = load_test_set(data_dir)

        # Convert Euler to quaternion if needed (for Quadrotor3D)
        self.start_states = _maybe_convert_euler_to_quaternion(
            self.start_states, system
        )
        self.final_states = _maybe_convert_euler_to_quaternion(
            self.final_states, system
        )

        # Project to manifold
        self.start_states = system.project_state(self.start_states)
        self.final_states = system.project_state(self.final_states)

    def __len__(self) -> int:
        return len(self.start_states)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Get a single evaluation pair with label.

        Returns:
            x_t_enc: Encoded start state (input_dim,)
            x_t_raw: Raw start state (state_dim,)
            x_T: Target final state (state_dim,)
            label: Ground truth label (0=failure, 1=success)
        """
        x_t_raw = self.start_states[idx]
        x_t_enc = self.system.encode_state(x_t_raw)
        x_T = self.final_states[idx]
        label = self.labels[idx]
        return x_t_enc, x_t_raw, x_T, label


def create_dataset_splits(
    data_dir: Path,
    system: System,
    config,
) -> Tuple[TrajectoryEndpointDataset, TrajectoryEndpointDataset]:
    """
    Create train/val dataset splits from configuration.

    Split layout in shuffled_indices.txt:
    [  Train trajectories  ] [...unused...] [  Val  ]
     └─── first N trajs ───┘                └─ end ─┘

    Args:
        data_dir: Path to dataset directory (e.g., quadrotor2D_lqr)
        system: System instance
        config: Dataset configuration

    Returns:
        train_dataset: Training dataset
        val_dataset: Validation dataset
    """
    # Load shuffled indices from train_test_splits directory
    dataset_dir = Path(data_dir) / system.config.dataset_name
    indices = load_shuffled_indices(dataset_dir, config.shuffled_indices_file)

    # Split based on mode
    if config.split_mode == "different_trajectories":
        # First N trajectories for train (from the beginning)
        train_ids = indices[: config.num_train_trajectories]

        # Val trajectories from the end
        # Layout: [train...] [...unused...] [val]
        val_ids = indices[-config.num_val_trajectories:]

    elif config.split_mode == "same_trajectory":
        # Use same trajectories for train/val, but split pairs randomly
        raise NotImplementedError(
            "same_trajectory split mode not yet implemented. "
            "Use different_trajectories for now."
        )
    else:
        raise ValueError(f"Unknown split_mode: {config.split_mode}")

    # Create datasets
    train_dataset = TrajectoryEndpointDataset(
        dataset_dir, system, "train", config, train_ids
    )
    val_dataset = TrajectoryEndpointDataset(
        dataset_dir, system, "val", config, val_ids
    )

    return train_dataset, val_dataset


def create_evaluation_dataset(
    data_dir: Path,
    system: System,
) -> EvaluationDataset:
    """
    Create evaluation dataset from test_set.txt.

    Args:
        data_dir: Path to data directory
        system: System instance

    Returns:
        eval_dataset: Evaluation dataset with (start, final, label) tuples
    """
    dataset_dir = Path(data_dir) / system.config.dataset_name
    return EvaluationDataset(dataset_dir, system)
