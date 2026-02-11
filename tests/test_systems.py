"""Tests for system classes."""

import pytest
import torch
from omegaconf import OmegaConf

from final_state_prediction.systems import (
    PendulumSystem,
    Quadrotor2DSystem,
    Quadrotor3DSystem,
    create_system,
)


class TestPendulumSystem:
    """Tests for PendulumSystem."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return OmegaConf.create({
            "name": "pendulum",
            "state_dim": 2,
            "success": {
                "type": "euclidean_norm",
                "threshold": 0.05,
                "goal_state": [0.0, 0.0],
            },
            "failure": {"enabled": False},
        })

    @pytest.fixture
    def system(self, config):
        """Create PendulumSystem instance."""
        return PendulumSystem(config)

    def test_initialization(self, system):
        """Test system initialization."""
        assert system.state_dim == 2
        assert system.tangent_dim == 2
        assert system.input_dim == 3  # sin, cos, theta_dot

    def test_encode_state(self, system):
        """Test state encoding."""
        # Create test state: [theta=pi/2, theta_dot=1.0]
        x = torch.tensor([[torch.pi / 2, 1.0]])

        x_enc = system.encode_state(x)

        assert x_enc.shape == (1, 3)
        # Check sin(pi/2) ≈ 1, cos(pi/2) ≈ 0
        assert torch.isclose(x_enc[0, 0], torch.tensor(1.0), atol=1e-6)
        assert torch.isclose(x_enc[0, 1], torch.tensor(0.0), atol=1e-6)

    def test_project_state(self, system):
        """Test state projection to manifold."""
        # Angle outside [0, 2pi)
        x = torch.tensor([[3.5 * torch.pi, 0.5]])

        x_proj = system.project_state(x)

        # FlatTorus should wrap angle to [0, 2pi)
        assert x_proj[0, 0] >= 0
        assert x_proj[0, 0] < 2 * torch.pi

    def test_is_success_single(self, system):
        """Test success criterion on single state."""
        # Goal state
        x_success = torch.tensor([0.0, 0.0])
        assert system.is_success(x_success) == True

        # Far from goal
        x_failure = torch.tensor([1.0, 1.0])
        assert system.is_success(x_failure) == False

    def test_is_success_batch(self, system):
        """Test success criterion on batch."""
        x_batch = torch.tensor([
            [0.0, 0.0],  # success
            [1.0, 1.0],  # failure
            [0.01, 0.01],  # success (within threshold)
        ])

        success = system.is_success(x_batch)

        assert success.shape == (3,)
        assert success[0] == True
        assert success[1] == False
        assert success[2] == True

    def test_is_failure(self, system):
        """Test failure criterion (should always be False for Pendulum)."""
        x = torch.tensor([[1.0, 1.0]])
        assert system.is_failure(x) == False

    def test_classify_state_batch(self, system):
        """Test state classification."""
        x_batch = torch.tensor([
            [0.0, 0.0],  # success
            [1.0, 1.0],  # failure
        ])

        labels = system.classify_state(x_batch)

        assert labels.shape == (2,)
        assert labels[0] == 1  # success
        assert labels[1] == 0  # failure

    def test_compute_loss(self, system):
        """Test loss computation."""
        y_pred = torch.tensor([
            [0.1, 0.1],
            [0.2, 0.2],
        ])
        y_true = torch.tensor([
            [0.0, 0.0],
            [0.0, 0.0],
        ])

        loss = system.compute_loss(y_pred, y_true)

        assert isinstance(loss.item(), float)
        assert loss.item() > 0


class TestQuadrotor2DSystem:
    """Tests for Quadrotor2DSystem."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return OmegaConf.create({
            "name": "quadrotor2d",
            "state_dim": 6,
            "success": {
                "type": "euclidean_norm",
                "threshold": 0.05,
                "goal_state": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            },
            "failure": {
                "enabled": True,
                "type": "bounds",
                "bounds": {
                    "x": [-1.0, 1.0],
                    "z": [0.1, 1.5],
                    "theta": None,
                    "x_dot": [-1.0, 1.0],
                    "z_dot": [-1.0, 1.0],
                    "theta_dot": [-8.0, 8.0],
                },
            },
        })

    @pytest.fixture
    def system(self, config):
        """Create Quadrotor2DSystem instance."""
        return Quadrotor2DSystem(config)

    def test_initialization(self, system):
        """Test system initialization."""
        assert system.state_dim == 6
        assert system.tangent_dim == 6
        assert system.input_dim == 7  # 2 pos + 2 (sin/cos) + 3 vel

    def test_encode_state(self, system):
        """Test state encoding."""
        x = torch.tensor([[0.5, 1.0, torch.pi / 2, 0.1, -0.1, 0.5]])

        x_enc = system.encode_state(x)

        assert x_enc.shape == (1, 7)

    def test_is_failure_bounds(self, system):
        """Test failure criterion based on bounds."""
        # Within bounds
        x_valid = torch.tensor([[0.5, 1.0, 0.0, 0.5, 0.5, 1.0]])
        assert system.is_failure(x_valid) == False

        # Outside x bounds
        x_outside_x = torch.tensor([[1.5, 1.0, 0.0, 0.0, 0.0, 0.0]])
        assert system.is_failure(x_outside_x) == True

        # Outside z bounds
        x_outside_z = torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0, 0.0]])
        assert system.is_failure(x_outside_z) == True

    def test_is_invalid(self, system):
        """Test invalid state detection (neither success nor failure)."""
        # State that's not success but within bounds
        x_invalid = torch.tensor([[0.3, 0.7, 0.1, 0.05, 0.05, 0.1]])

        assert system.is_success(x_invalid) == False
        assert system.is_failure(x_invalid) == False
        assert system.is_invalid(x_invalid) == True

    def test_classify_state_trichotomy(self, system):
        """Test trichotomy classification."""
        x_batch = torch.tensor([
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # success
            [1.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # failure (out of bounds)
            [0.3, 0.7, 0.1, 0.05, 0.05, 0.1],  # invalid
        ])

        labels = system.classify_state(x_batch)

        assert labels[0] == 1  # success
        assert labels[1] == 0  # failure
        assert labels[2] == 2  # invalid


class TestQuadrotor3DSystem:
    """Tests for Quadrotor3DSystem with SO3 quaternion representation."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        # Goal state with 13D: pos(3) + quat(4) + vel(3) + ang_vel(3)
        # Identity quaternion [1, 0, 0, 0]
        goal_state = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        return OmegaConf.create({
            "name": "quadrotor3d",
            "state_dim": 13,  # pos(3) + quat(4) + vel(3) + ang_vel(3)
            "dataset_name": "quadrotor3D_lqr",
            "success": {
                "type": "euclidean_norm",
                "threshold": 0.05,
                "goal_state": goal_state,
            },
            "failure": {
                "enabled": True,
                "type": "bounds",
                "bounds": {f"dim{i}": [-2.0, 2.0] for i in range(13)},
            },
        })

    @pytest.fixture
    def system(self, config):
        """Create Quadrotor3DSystem instance."""
        return Quadrotor3DSystem(config)

    def test_initialization(self, system):
        """Test system initialization with SO3 quaternion."""
        assert system.state_dim == 13  # pos(3) + quat(4) + vel(6)
        assert system.tangent_dim == 12  # pos(3) + rot_vec(3) + vel(6)
        assert system.input_dim == 13  # 9 Euclidean + 4 quat (no sin/cos)

    def test_encode_state(self, system):
        """Test state encoding with quaternion orientation."""
        # Create valid quaternion state: pos(3) + quat(4) + vel(6)
        x = torch.zeros(2, 13)
        x[:, :3] = torch.randn(2, 3)  # position
        x[:, 3:7] = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]])  # identity quaternion
        x[:, 7:] = torch.randn(2, 6)  # velocities

        x_enc = system.encode_state(x)

        # SO3 uses pass-through for quaternions, so input_dim = 9 + 4 = 13
        assert x_enc.shape == (2, 13)


class TestSystemFactory:
    """Tests for create_system factory function."""

    def test_create_pendulum(self):
        """Test creating Pendulum system."""
        config = OmegaConf.create({
            "name": "pendulum",
            "state_dim": 2,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0, 0.0]},
            "failure": {"enabled": False},
        })

        system = create_system(config)

        assert isinstance(system, PendulumSystem)

    def test_create_quadrotor2d(self):
        """Test creating Quadrotor2D system."""
        config = OmegaConf.create({
            "name": "quadrotor2d",
            "state_dim": 6,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0] * 6},
            "failure": {"enabled": False},
        })

        system = create_system(config)

        assert isinstance(system, Quadrotor2DSystem)

    def test_create_unknown_system(self):
        """Test error handling for unknown system."""
        config = OmegaConf.create({
            "name": "unknown_system",
            "state_dim": 2,
        })

        with pytest.raises(ValueError, match="Unknown system"):
            create_system(config)
