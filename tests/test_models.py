"""Tests for model classes."""

import pytest
import torch
from omegaconf import OmegaConf

from final_state_prediction.systems import PendulumSystem
from final_state_prediction.models import (
    DirectStatePredictor,
    TangentSpacePredictor,
    create_model,
)
from final_state_prediction.models.mlp import MLP, ResidualBlock


class TestResidualBlock:
    """Tests for ResidualBlock."""

    def test_same_dimensions(self):
        """Test residual block with same input/output dimensions."""
        block = ResidualBlock(in_dim=64, out_dim=64, activation="relu")

        x = torch.randn(32, 64)
        y = block(x)

        assert y.shape == (32, 64)
        # Check that output is not identical to input (transformation applied)
        assert not torch.allclose(x, y)

    def test_different_dimensions(self):
        """Test residual block with different dimensions (requires projection)."""
        block = ResidualBlock(in_dim=32, out_dim=64, activation="relu")

        x = torch.randn(16, 32)
        y = block(x)

        assert y.shape == (16, 64)

    def test_with_batch_norm(self):
        """Test residual block with batch normalization."""
        block = ResidualBlock(in_dim=64, out_dim=64, batch_norm=True)

        x = torch.randn(32, 64)
        y = block(x)

        assert y.shape == (32, 64)

    def test_with_dropout(self):
        """Test residual block with dropout."""
        block = ResidualBlock(in_dim=64, out_dim=64, dropout=0.5)

        x = torch.randn(32, 64)
        y = block(x)

        assert y.shape == (32, 64)


class TestMLP:
    """Tests for MLP."""

    def test_standard_mlp(self):
        """Test standard MLP without residual connections."""
        mlp = MLP(
            input_dim=10,
            output_dim=5,
            hidden_dims=[64, 64],
            activation="relu",
            use_residual=False,
        )

        x = torch.randn(32, 10)
        y = mlp(x)

        assert y.shape == (32, 5)

    def test_residual_mlp(self):
        """Test MLP with residual connections."""
        mlp = MLP(
            input_dim=10,
            output_dim=5,
            hidden_dims=[64, 64, 64],
            activation="relu",
            use_residual=True,
        )

        x = torch.randn(32, 10)
        y = mlp(x)

        assert y.shape == (32, 5)

    def test_with_batch_norm(self):
        """Test MLP with batch normalization."""
        mlp = MLP(
            input_dim=10,
            output_dim=5,
            hidden_dims=[64, 64],
            batch_norm=True,
            use_residual=False,
        )

        x = torch.randn(32, 10)
        y = mlp(x)

        assert y.shape == (32, 5)

    def test_with_dropout(self):
        """Test MLP with dropout."""
        mlp = MLP(
            input_dim=10,
            output_dim=5,
            hidden_dims=[64, 64],
            dropout=0.5,
            use_residual=False,
        )

        x = torch.randn(32, 10)
        y = mlp(x)

        assert y.shape == (32, 5)

    def test_different_activations(self):
        """Test MLP with different activation functions."""
        for activation in ["relu", "tanh", "gelu"]:
            mlp = MLP(
                input_dim=10,
                output_dim=5,
                hidden_dims=[64],
                activation=activation,
                use_residual=False,
            )

            x = torch.randn(32, 10)
            y = mlp(x)

            assert y.shape == (32, 5)


class TestDirectStatePredictor:
    """Tests for DirectStatePredictor."""

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
            "name": "pendulum",
            "state_dim": 2,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0, 0.0]},
            "failure": {"enabled": False},
        })
        return PendulumSystem(config)

    @pytest.fixture
    def model_config(self):
        """Create test model configuration."""
        return OmegaConf.create({
            "type": "DirectStatePredictor",
            "architecture": {
                "hidden_dims": [64, 64],
                "activation": "relu",
                "dropout": 0.0,
                "batch_norm": False,
                "use_residual": False,
            },
        })

    def test_initialization(self, system, model_config):
        """Test model initialization."""
        model = DirectStatePredictor(system, model_config)

        assert model.system == system
        assert hasattr(model, "mlp")

    def test_forward_pass(self, system, model_config):
        """Test forward pass."""
        model = DirectStatePredictor(system, model_config)

        # Create encoded input
        x_t_enc = torch.randn(16, system.input_dim)

        y_pred = model(x_t_enc)

        assert y_pred.shape == (16, system.state_dim)
        # Output should be projected to manifold
        # For pendulum, theta should be in [0, 2*pi)
        assert torch.all(y_pred[:, 0] >= 0)
        assert torch.all(y_pred[:, 0] < 2 * torch.pi)

    def test_predict_mode(self, system, model_config):
        """Test predict method (inference mode)."""
        model = DirectStatePredictor(system, model_config)

        x_t_enc = torch.randn(8, system.input_dim)

        y_pred = model.predict(x_t_enc)

        assert y_pred.shape == (8, system.state_dim)
        # Model should be in eval mode after predict
        assert not model.training

    def test_with_residual(self, system):
        """Test model with residual connections."""
        config = OmegaConf.create({
            "type": "DirectStatePredictor",
            "architecture": {
                "hidden_dims": [64, 64, 64],
                "activation": "relu",
                "use_residual": True,
            },
        })

        model = DirectStatePredictor(system, config)

        x_t_enc = torch.randn(16, system.input_dim)
        y_pred = model(x_t_enc)

        assert y_pred.shape == (16, system.state_dim)


class TestTangentSpacePredictor:
    """Tests for TangentSpacePredictor."""

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
            "name": "pendulum",
            "state_dim": 2,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0, 0.0]},
            "failure": {"enabled": False},
        })
        return PendulumSystem(config)

    @pytest.fixture
    def model_config(self):
        """Create test model configuration."""
        return OmegaConf.create({
            "type": "TangentSpacePredictor",
            "architecture": {
                "hidden_dims": [64, 64],
                "activation": "relu",
                "dropout": 0.0,
                "batch_norm": False,
                "use_residual": False,
            },
        })

    def test_initialization(self, system, model_config):
        """Test model initialization."""
        model = TangentSpacePredictor(system, model_config)

        assert model.system == system
        assert hasattr(model, "mlp")

    def test_forward_pass(self, system, model_config):
        """Test forward pass."""
        model = TangentSpacePredictor(system, model_config)

        # Create inputs
        x_t_enc = torch.randn(16, system.input_dim)
        x_t_raw = torch.randn(16, system.state_dim)
        # Project to manifold first
        x_t_raw = system.project_state(x_t_raw)

        y_pred = model(x_t_enc, x_t_raw)

        assert y_pred.shape == (16, system.state_dim)
        # Output should be on manifold
        # For pendulum, theta should be in [0, 2*pi)
        assert torch.all(y_pred[:, 0] >= 0)
        assert torch.all(y_pred[:, 0] < 2 * torch.pi)

    def test_predict_mode(self, system, model_config):
        """Test predict method."""
        model = TangentSpacePredictor(system, model_config)

        x_t_enc = torch.randn(8, system.input_dim)
        x_t_raw = system.project_state(torch.randn(8, system.state_dim))

        y_pred = model.predict(x_t_enc, x_t_raw)

        assert y_pred.shape == (8, system.state_dim)
        assert not model.training

    def test_with_residual(self, system):
        """Test model with residual connections."""
        config = OmegaConf.create({
            "type": "TangentSpacePredictor",
            "architecture": {
                "hidden_dims": [64, 64, 64],
                "activation": "relu",
                "use_residual": True,
            },
        })

        model = TangentSpacePredictor(system, config)

        x_t_enc = torch.randn(16, system.input_dim)
        x_t_raw = system.project_state(torch.randn(16, system.state_dim))

        y_pred = model(x_t_enc, x_t_raw)

        assert y_pred.shape == (16, system.state_dim)


class TestModelFactory:
    """Tests for create_model factory function."""

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
            "name": "pendulum",
            "state_dim": 2,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0, 0.0]},
            "failure": {"enabled": False},
        })
        return PendulumSystem(config)

    def test_create_direct_state_predictor(self, system):
        """Test creating DirectStatePredictor."""
        config = OmegaConf.create({
            "type": "DirectStatePredictor",
            "architecture": {"hidden_dims": [64], "activation": "relu"},
        })

        model = create_model(config, system)

        assert isinstance(model, DirectStatePredictor)

    def test_create_tangent_space_predictor(self, system):
        """Test creating TangentSpacePredictor."""
        config = OmegaConf.create({
            "type": "TangentSpacePredictor",
            "architecture": {"hidden_dims": [64], "activation": "relu"},
        })

        model = create_model(config, system)

        assert isinstance(model, TangentSpacePredictor)

    def test_create_unknown_model(self, system):
        """Test error handling for unknown model type."""
        config = OmegaConf.create({
            "type": "UnknownModel",
            "architecture": {"hidden_dims": [64], "activation": "relu"},
        })

        with pytest.raises(ValueError, match="Unknown model type"):
            create_model(config, system)


class TestModelGradients:
    """Tests for gradient flow in models."""

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
            "name": "pendulum",
            "state_dim": 2,
            "success": {"type": "euclidean_norm", "threshold": 0.05, "goal_state": [0.0, 0.0]},
            "failure": {"enabled": False},
        })
        return PendulumSystem(config)

    def test_direct_predictor_gradients(self, system):
        """Test gradient flow in DirectStatePredictor."""
        config = OmegaConf.create({
            "type": "DirectStatePredictor",
            "architecture": {"hidden_dims": [64, 64], "activation": "relu", "use_residual": True},
        })

        model = create_model(config, system)

        x_t_enc = torch.randn(16, system.input_dim)
        y_true = torch.zeros(16, system.state_dim)

        y_pred = model(x_t_enc)
        loss = system.compute_loss(y_pred, y_true)

        loss.backward()

        # Check that gradients exist
        for param in model.parameters():
            assert param.grad is not None
            assert not torch.isnan(param.grad).any()

    def test_tangent_predictor_gradients(self, system):
        """Test gradient flow in TangentSpacePredictor."""
        config = OmegaConf.create({
            "type": "TangentSpacePredictor",
            "architecture": {"hidden_dims": [64, 64], "activation": "relu", "use_residual": True},
        })

        model = create_model(config, system)

        x_t_enc = torch.randn(16, system.input_dim)
        x_t_raw = system.project_state(torch.randn(16, system.state_dim))
        y_true = torch.zeros(16, system.state_dim)

        y_pred = model(x_t_enc, x_t_raw)
        loss = system.compute_loss(y_pred, y_true)

        loss.backward()

        # Check that gradients exist
        for param in model.parameters():
            assert param.grad is not None
            assert not torch.isnan(param.grad).any()
