"""State classifier for success/failure/invalid classification."""

import torch
from torch import Tensor
from typing import Dict

from final_state_prediction.systems.base import System


class StateClassifier:
    """
    Classifier for state success/failure/invalid trichotomy.

    Uses the system's success/failure criteria to classify predicted states.

    Classification rules:
    - If only success criterion exists: success (1) or failure (0)
    - If both success and failure criteria exist: success (1), failure (0), or invalid (2)

    Invalid states (neither success nor failure) are excluded from classification
    metrics and an invalid rate is reported.
    """

    def __init__(self, system: System):
        """
        Initialize classifier.

        Args:
            system: System instance with classification criteria
        """
        self.system = system
        self.has_failure_criterion = system.config.failure.enabled

    def classify(self, states: Tensor) -> Tensor:
        """
        Classify a batch of states.

        Args:
            states: Batch of states (N, state_dim)

        Returns:
            labels: Class labels (N,)
                    0 = failure
                    1 = success
                    2 = invalid (only if system has failure criterion)
        """
        return self.system.classify_state(states)

    def classify_binary(self, states: Tensor) -> Tensor:
        """
        Binary classification: success vs failure.

        Note: If failure criterion exists, invalid states get label -1.

        Args:
            states: Batch of states (N, state_dim)

        Returns:
            labels: Labels (N,)
                    -1 = invalid (excluded from metrics)
                    0 = failure
                    1 = success
        """
        if not self.has_failure_criterion:
            # No failure criterion: success or failure only
            success = self.system.is_success(states)
            return success.long()
        else:
            # Trichotomy: success, failure, or invalid
            labels = self.classify(states)
            # Convert: 0=failure, 1=success, 2=invalid -> 0=failure, 1=success, -1=invalid
            binary_labels = labels.clone()
            binary_labels[labels == 2] = -1
            return binary_labels

    def compute_metrics(
        self, states: Tensor, labels_true: Tensor
    ) -> Dict[str, float]:
        """
        Compute classification metrics (accuracy, precision, recall, F1).

        Invalid predictions (neither success nor failure) are excluded from
        accuracy/precision/recall calculations. An invalid rate is reported.

        Args:
            states: Predicted states (N, state_dim)
            labels_true: True labels (N,) - 0=failure, 1=success

        Returns:
            metrics: Dictionary of metrics including invalid_rate
        """
        labels_pred = self.classify_binary(states)

        total = len(labels_pred)

        # Identify valid (non-invalid) predictions
        valid_mask = labels_pred != -1
        num_valid = valid_mask.sum().item()
        num_invalid = total - num_valid
        invalid_rate = num_invalid / total if total > 0 else 0.0

        # Filter to valid predictions only for metrics
        labels_pred_valid = labels_pred[valid_mask]
        labels_true_valid = labels_true[valid_mask]

        # True positives, false positives, false negatives, true negatives
        tp = ((labels_pred_valid == 1) & (labels_true_valid == 1)).sum().float()
        fp = ((labels_pred_valid == 1) & (labels_true_valid == 0)).sum().float()
        fn = ((labels_pred_valid == 0) & (labels_true_valid == 1)).sum().float()
        tn = ((labels_pred_valid == 0) & (labels_true_valid == 0)).sum().float()

        # Metrics (computed only on valid predictions)
        valid_total = tp + tn + fp + fn
        accuracy = (tp + tn) / (valid_total + 1e-10)
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)

        return {
            "accuracy": accuracy.item(),
            "precision": precision.item(),
            "recall": recall.item(),
            "f1": f1.item(),
            "tp": int(tp.item()),
            "fp": int(fp.item()),
            "fn": int(fn.item()),
            "tn": int(tn.item()),
            "num_valid": int(num_valid),
            "num_invalid": int(num_invalid),
            "invalid_rate": invalid_rate,
        }
