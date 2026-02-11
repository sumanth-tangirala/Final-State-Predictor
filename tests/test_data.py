"""Tests for data loading utilities."""

import pytest
import torch
import tempfile
from pathlib import Path
from omegaconf import OmegaConf

from final_state_prediction.data import (
    load_trajectory,
    load_shuffled_indices,
    TrajectoryEndpointDataset,
    create_dataset_splits,
)
from final_state_prediction.systems import PendulumSystem


class TestTrajectoryLoader:
    """Tests for trajectory loading utilities."""

    @pytest.fixture
    def temp_dataset_dir(self):
        """Create temporary dataset directory with test trajectories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            traj_dir = tmpdir / "trajectories"
            traj_dir.mkdir()

            # Create test trajectories
            for i in range(5):
                traj_file = traj_dir / f"sequence_{i}.txt"
                # Create trajectory: 10 timesteps, 2D state (theta, theta_dot)
                data = torch.randn(10, 2)
                with open(traj_file, "w") as f:
                    for row in data:
                        f.write(f"{row[0].item():.6f},{row[1].item():.6f}\n")

            # Create shuffled indices file
            indices_file = tmpdir / "shuffled_indices.txt"
            with open(indices_file, "w") as f:
                for i in [2, 0, 4, 1, 3]:  # Shuffled order
                    f.write(f"{i}\n")

            yield tmpdir

    def test_load_trajectory(self, temp_dataset_dir):
        """Test loading a single trajectory."""
        traj = load_trajectory(temp_dataset_dir, trajectory_id=0)

        assert isinstance(traj, torch.Tensor)
        assert traj.shape == (10, 2)
        assert traj.dtype == torch.float32

    def test_load_trajectory_not_found(self, temp_dataset_dir):
        """Test error handling for missing trajectory."""
        with pytest.raises(FileNotFoundError):
            load_trajectory(temp_dataset_dir, trajectory_id=999)

    def test_load_shuffled_indices(self, temp_dataset_dir):
        """Test loading shuffled indices."""
        indices = load_shuffled_indices(temp_dataset_dir)

        assert isinstance(indices, list)
        assert len(indices) == 5
        assert indices == [2, 0, 4, 1, 3]

    def test_load_shuffled_indices_custom_file(self, temp_dataset_dir):
        """Test loading shuffled indices from custom file."""
        # Create custom indices file
        custom_file = temp_dataset_dir / "custom_indices.txt"
        with open(custom_file, "w") as f:
            for i in [4, 3, 2, 1, 0]:
                f.write(f"{i}\n")

        indices = load_shuffled_indices(temp_dataset_dir, "custom_indices.txt")

        assert indices == [4, 3, 2, 1, 0]

    def test_load_shuffled_indices_not_found(self):
        """Test error handling for missing indices file."""
        # Use a fresh temp directory without any index files
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            with pytest.raises(FileNotFoundError):
                load_shuffled_indices(tmpdir, "missing.txt")


class TestTrajectoryEndpointDataset:
    """Tests for TrajectoryEndpointDataset."""

    @pytest.fixture
    def temp_dataset_dir(self):
        """Create temporary dataset directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            traj_dir = tmpdir / "trajectories"
            traj_dir.mkdir()

            # Create test trajectories
            for i in range(3):
                traj_file = traj_dir / f"sequence_{i}.txt"
                # Create trajectory: 5 timesteps, 2D state
                data = torch.randn(5, 2)
                with open(traj_file, "w") as f:
                    for row in data:
                        f.write(f"{row[0].item():.6f},{row[1].item():.6f}\n")

            yield tmpdir

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
            "name": "pendulum",
            "dataset_name": "test_dataset",
            "state_dim": 2,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0, 0.0]},
            "failure": {"enabled": False},
        })
        return PendulumSystem(config)

    @pytest.fixture
    def dataset_config(self):
        """Create test dataset configuration."""
        return OmegaConf.create({
            "project_to_manifold": True,
            "shuffled_indices_file": "shuffled_indices.txt",
        })

    def test_dataset_initialization(self, temp_dataset_dir, system, dataset_config):
        """Test dataset initialization."""
        dataset = TrajectoryEndpointDataset(
            data_dir=temp_dataset_dir,
            system=system,
            split="train",
            config=dataset_config,
            trajectory_ids=[0, 1],
        )

        # 2 trajectories, each with 5 timesteps → 4 pairs per trajectory
        assert len(dataset) == 2 * 4

    def test_dataset_getitem(self, temp_dataset_dir, system, dataset_config):
        """Test getting items from dataset."""
        dataset = TrajectoryEndpointDataset(
            data_dir=temp_dataset_dir,
            system=system,
            split="train",
            config=dataset_config,
            trajectory_ids=[0],
        )

        x_t_enc, x_t_raw, x_T = dataset[0]

        # Check shapes
        assert x_t_enc.shape == (system.input_dim,)  # Encoded
        assert x_t_raw.shape == (system.state_dim,)  # Raw
        assert x_T.shape == (system.state_dim,)  # Target

    def test_dataset_pairs_structure(self, temp_dataset_dir, system, dataset_config):
        """Test that pairs are created correctly from trajectory."""
        dataset = TrajectoryEndpointDataset(
            data_dir=temp_dataset_dir,
            system=system,
            split="train",
            config=dataset_config,
            trajectory_ids=[0],
        )

        # For a trajectory of length 5, we should have 4 pairs:
        # (x_0, x_4), (x_1, x_4), (x_2, x_4), (x_3, x_4)
        assert len(dataset) == 4

        # All pairs should have the same x_T
        x_T_list = [dataset[i][2] for i in range(len(dataset))]
        for i in range(1, len(x_T_list)):
            assert torch.allclose(x_T_list[0], x_T_list[i])


class TestDatasetSplits:
    """Tests for dataset split creation."""

    @pytest.fixture
    def temp_dataset_with_indices(self):
        """Create temporary dataset with shuffled indices."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)
            dataset_dir = base_dir / "test_dataset"
            dataset_dir.mkdir()

            traj_dir = dataset_dir / "trajectories"
            traj_dir.mkdir()

            # Create 10 trajectories
            for i in range(10):
                traj_file = traj_dir / f"sequence_{i}.txt"
                data = torch.randn(5, 2)
                with open(traj_file, "w") as f:
                    for row in data:
                        f.write(f"{row[0].item():.6f},{row[1].item():.6f}\n")

            # Create shuffled indices
            indices_file = dataset_dir / "shuffled_indices.txt"
            with open(indices_file, "w") as f:
                for i in range(10):
                    f.write(f"{i}\n")

            yield base_dir, dataset_dir

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
            "name": "pendulum",
            "dataset_name": "test_dataset",
            "state_dim": 2,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0, 0.0]},
            "failure": {"enabled": False},
        })
        return PendulumSystem(config)

    def test_different_trajectories_split(self, temp_dataset_with_indices, system):
        """Test split with different trajectories for train/val."""
        base_dir, _ = temp_dataset_with_indices

        config = OmegaConf.create({
            "split_mode": "different_trajectories",
            "num_train_trajectories": 5,
            "num_val_trajectories": 3,
            "shuffled_indices_file": "shuffled_indices.txt",
            "project_to_manifold": True,
        })

        # create_dataset_splits returns only train and val
        # Test set comes from create_evaluation_dataset() separately
        train_ds, val_ds = create_dataset_splits(
            data_dir=base_dir,
            system=system,
            config=config,
        )

        # Check that datasets were created
        assert len(train_ds) > 0
        assert len(val_ds) > 0

        # Train should have 5 trajectories × 4 pairs each
        assert len(train_ds) == 5 * 4

        # Val should have 3 trajectories × 4 pairs each
        assert len(val_ds) == 3 * 4

    def test_same_trajectory_split_not_implemented(self, temp_dataset_with_indices, system):
        """Test that same_trajectory split mode raises NotImplementedError."""
        base_dir, _ = temp_dataset_with_indices

        config = OmegaConf.create({
            "split_mode": "same_trajectory",
            "num_train_trajectories": 5,
            "num_val_trajectories": 3,
            "num_test_trajectories": 2,
            "shuffled_indices_file": "shuffled_indices.txt",
            "project_to_manifold": True,
        })

        with pytest.raises(NotImplementedError):
            create_dataset_splits(
                data_dir=base_dir,
                system=system,
                config=config,
            )


class TestDatasetWithDataLoader:
    """Test dataset integration with PyTorch DataLoader."""

    @pytest.fixture
    def temp_dataset_dir(self):
        """Create temporary dataset."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            traj_dir = tmpdir / "trajectories"
            traj_dir.mkdir()

            for i in range(5):
                traj_file = traj_dir / f"sequence_{i}.txt"
                data = torch.randn(10, 2)
                with open(traj_file, "w") as f:
                    for row in data:
                        f.write(f"{row[0].item():.6f},{row[1].item():.6f}\n")

            yield tmpdir

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
            "name": "pendulum",
            "dataset_name": "test_dataset",
            "state_dim": 2,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0, 0.0]},
            "failure": {"enabled": False},
        })
        return PendulumSystem(config)

    def test_dataloader_batching(self, temp_dataset_dir, system):
        """Test that dataset works with DataLoader."""
        from torch.utils.data import DataLoader

        config = OmegaConf.create({
            "project_to_manifold": True,
            "shuffled_indices_file": "shuffled_indices.txt",
        })

        dataset = TrajectoryEndpointDataset(
            data_dir=temp_dataset_dir,
            system=system,
            split="train",
            config=config,
            trajectory_ids=[0, 1, 2],
        )

        dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

        # Get a batch
        batch = next(iter(dataloader))
        x_t_enc, x_t_raw, x_T = batch

        # Check batch shapes
        assert x_t_enc.shape == (8, system.input_dim)
        assert x_t_raw.shape == (8, system.state_dim)
        assert x_T.shape == (8, system.state_dim)
