"""Tests for classification module."""

import pytest
import torch
import tempfile
from pathlib import Path
from omegaconf import OmegaConf
import numpy as np

from final_state_prediction.systems import Quadrotor2DSystem
from final_state_prediction.classification import StateClassifier, ROAEvaluator


class TestStateClassifier:
    """Tests for StateClassifier."""

    @pytest.fixture
    def system(self):
        """Create test system with failure criterion."""
        config = OmegaConf.create({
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
        return Quadrotor2DSystem(config)

    @pytest.fixture
    def classifier(self, system):
        """Create classifier."""
        return StateClassifier(system)

    def test_classify_batch(self, classifier):
        """Test batch classification."""
        states = torch.tensor([
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # success
            [1.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # failure (out of bounds)
            [0.3, 0.7, 0.1, 0.05, 0.05, 0.1],  # invalid
        ])

        labels = classifier.classify(states)

        assert labels.shape == (3,)
        assert labels[0] == 1  # success
        assert labels[1] == 0  # failure
        assert labels[2] == 2  # invalid

    def test_classify_binary(self, classifier):
        """Test binary classification."""
        states = torch.tensor([
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # success
            [1.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # failure
            [0.3, 0.7, 0.1, 0.05, 0.05, 0.1],  # invalid (maps to non-success)
        ])

        labels = classifier.classify_binary(states)

        assert labels.shape == (3,)
        assert labels[0] == 1  # success
        assert labels[1] == 0  # non-success
        assert labels[2] == 0  # non-success

    def test_compute_accuracy(self, classifier):
        """Test accuracy computation."""
        states = torch.tensor([
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # success
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # success
            [1.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # failure
            [1.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # failure
        ])

        labels_true = torch.tensor([1, 1, 0, 0])

        accuracy = classifier.compute_accuracy(states, labels_true)

        assert accuracy == 1.0  # All correct

    def test_compute_metrics(self, classifier):
        """Test comprehensive metrics computation."""
        states = torch.tensor([
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # success (TP)
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # success (TP)
            [1.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # failure (TN)
            [0.3, 0.7, 0.1, 0.05, 0.05, 0.1],  # invalid -> non-success (FP if labeled as success)
        ])

        labels_true = torch.tensor([1, 1, 0, 1])  # Last one is mislabeled

        metrics = classifier.compute_metrics(states, labels_true)

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "tp" in metrics
        assert "fp" in metrics
        assert "fn" in metrics
        assert "tn" in metrics

        # TP = 2 (first two), TN = 1 (third), FP = 0, FN = 1 (fourth)
        assert metrics["tp"] == 2
        assert metrics["tn"] == 1
        assert metrics["fp"] == 0
        assert metrics["fn"] == 1


class TestROAEvaluator:
    """Tests for ROAEvaluator."""

    @pytest.fixture
    def temp_roa_file(self):
        """Create temporary ROA labels file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create ROA labels file
            roa_file = tmpdir / "roa_labels.txt"

            # Create test data: 100 states (6D) + labels
            num_samples = 100
            states = np.random.randn(num_samples, 6).astype(np.float32)

            # Set some states to be clearly success (near goal)
            states[:20] = np.random.randn(20, 6) * 0.01  # Near zero
            states[:20, 1] += 1.0  # z = 1.0

            # Set some states to be clearly failure (out of bounds)
            states[20:40, 0] = 2.0  # x out of bounds

            # Create labels: 1 for first 20 (success), 0 for rest
            labels = np.zeros(num_samples)
            labels[:20] = 1

            # Save to file
            data = np.column_stack([states, labels])
            np.savetxt(roa_file, data, delimiter=",", fmt="%.6f")

            yield tmpdir

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
            "name": "quadrotor2d",
            "state_dim": 6,
            "success": {
                "type": "euclidean_norm",
                "threshold": 0.1,  # Relaxed threshold for testing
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
        return Quadrotor2DSystem(config)

    @pytest.fixture
    def classifier(self, system):
        """Create classifier."""
        return StateClassifier(system)

    def test_initialization(self, temp_roa_file, classifier):
        """Test ROAEvaluator initialization."""
        evaluator = ROAEvaluator(temp_roa_file, classifier)

        assert evaluator.states.shape == (100, 6)
        assert evaluator.labels.shape == (100,)
        assert torch.all((evaluator.labels == 0) | (evaluator.labels == 1))

    def test_evaluate(self, temp_roa_file, classifier):
        """Test ROA evaluation."""
        evaluator = ROAEvaluator(temp_roa_file, classifier)

        metrics = evaluator.evaluate(batch_size=50)

        assert "roa_accuracy" in metrics
        assert "roa_precision" in metrics
        assert "roa_recall" in metrics
        assert "roa_f1" in metrics
        assert "roa_tp" in metrics
        assert "roa_fp" in metrics
        assert "roa_fn" in metrics
        assert "roa_tn" in metrics
        assert "roa_total" in metrics

        # Check that total matches
        assert metrics["roa_total"] == 100

        # Check that confusion matrix sums to total
        total_confusion = (
            metrics["roa_tp"]
            + metrics["roa_fp"]
            + metrics["roa_fn"]
            + metrics["roa_tn"]
        )
        assert total_confusion == 100

        # Accuracy should be between 0 and 1
        assert 0 <= metrics["roa_accuracy"] <= 1

    def test_evaluate_predicted_states(self, temp_roa_file, classifier):
        """Test evaluation with predicted states."""
        evaluator = ROAEvaluator(temp_roa_file, classifier)

        # Create predicted states (same as ground truth for perfect accuracy)
        predicted_states = evaluator.states.clone()

        metrics = evaluator.evaluate_predicted_states(predicted_states, batch_size=50)

        assert "roa_accuracy" in metrics
        # Should have high accuracy since predictions = ground truth
        assert metrics["roa_accuracy"] > 0.5

    def test_evaluate_small_batch(self, temp_roa_file, classifier):
        """Test evaluation with small batch size."""
        evaluator = ROAEvaluator(temp_roa_file, classifier)

        metrics = evaluator.evaluate(batch_size=10)

        assert "roa_accuracy" in metrics
        assert metrics["roa_total"] == 100

    def test_roa_file_not_found(self, classifier):
        """Test error handling when ROA file doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            with pytest.raises(FileNotFoundError):
                ROAEvaluator(tmpdir, classifier)


class TestClassifierIntegration:
    """Integration tests for classifier with models."""

    @pytest.fixture
    def system(self):
        """Create test system."""
        config = OmegaConf.create({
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
        return Quadrotor2DSystem(config)

    def test_classify_model_predictions(self, system):
        """Test classifying model predictions."""
        from final_state_prediction.models import DirectStatePredictor

        # Create simple model
        config = OmegaConf.create({
            "type": "DirectStatePredictor",
            "architecture": {"hidden_dims": [32], "activation": "relu"},
        })

        model = DirectStatePredictor(system, config)
        classifier = StateClassifier(system)

        # Generate predictions
        x_t_enc = torch.randn(16, system.input_dim)
        y_pred = model(x_t_enc)

        # Classify predictions
        labels = classifier.classify_binary(y_pred)

        assert labels.shape == (16,)
        assert torch.all((labels == 0) | (labels == 1))

        # Compute metrics (with dummy ground truth)
        labels_true = torch.randint(0, 2, (16,))
        metrics = classifier.compute_metrics(y_pred, labels_true)

        assert "accuracy" in metrics
        assert isinstance(metrics["accuracy"], float)
