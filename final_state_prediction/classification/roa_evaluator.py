"""ROA (Region of Attraction) evaluation using roa_labels.txt."""

from pathlib import Path
from typing import Dict, Tuple
import torch
from torch import Tensor
import numpy as np

from final_state_prediction.classification.classifier import StateClassifier


class ROAEvaluator:
    """
    Evaluator for ROA classification using roa_labels.txt ground truth.

    The roa_labels.txt file contains states and their labels:
    - Format: state_values...,label
    - Label: 1 = success, 0 = failure
    """

    def __init__(self, data_dir: Path, classifier: StateClassifier):
        """
        Initialize ROA evaluator.

        Args:
            data_dir: Path to dataset directory containing roa_labels.txt
            classifier: StateClassifier instance
        """
        self.data_dir = Path(data_dir)
        self.classifier = classifier
        self.states, self.labels = self._load_roa_labels()

    def _load_roa_labels(self) -> Tuple[Tensor, Tensor]:
        """
        Load ROA labels from file.

        Returns:
            states: Tensor of states (N, state_dim)
            labels: Tensor of labels (N,) - 0=failure, 1=success
        """
        roa_file = self.data_dir / "roa_labels.txt"

        if not roa_file.exists():
            raise FileNotFoundError(f"ROA labels file not found: {roa_file}")

        # Load data: each line is state values + label
        data = np.loadtxt(roa_file, delimiter=",", dtype=np.float32)

        # Last column is label, rest are state
        states = torch.from_numpy(data[:, :-1])
        labels = torch.from_numpy(data[:, -1]).long()

        return states, labels

    def evaluate(self, batch_size: int = 10000) -> Dict[str, float]:
        """
        Evaluate classifier on ROA labels (classifying the initial states directly).

        Args:
            batch_size: Batch size for processing (for memory efficiency)

        Returns:
            metrics: Dictionary of classification metrics
        """
        all_labels_pred = []

        # Process in batches
        num_batches = (len(self.states) + batch_size - 1) // batch_size

        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(self.states))

            states_batch = self.states[start_idx:end_idx]
            labels_pred = self.classifier.classify_binary(states_batch)

            all_labels_pred.append(labels_pred)

        # Concatenate all predictions
        all_labels_pred = torch.cat(all_labels_pred, dim=0)

        # Compute metrics (handles invalid states)
        metrics = self._compute_metrics(all_labels_pred, self.labels)

        return metrics

    def _compute_metrics(
        self, labels_pred: Tensor, labels_true: Tensor
    ) -> Dict[str, float]:
        """
        Compute classification metrics, excluding invalid predictions.

        Invalid predictions (label=-1) are excluded from accuracy/precision/recall
        calculations. An invalid rate is reported.

        Args:
            labels_pred: Predicted labels (N,) - 0=failure, 1=success, -1=invalid
            labels_true: True labels (N,) - 0=failure, 1=success

        Returns:
            metrics: Dictionary of metrics including invalid_rate
        """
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
            "roa_accuracy": accuracy.item(),
            "roa_precision": precision.item(),
            "roa_recall": recall.item(),
            "roa_f1": f1.item(),
            "roa_tp": int(tp.item()),
            "roa_fp": int(fp.item()),
            "roa_fn": int(fn.item()),
            "roa_tn": int(tn.item()),
            "roa_num_valid": int(num_valid),
            "roa_num_invalid": int(num_invalid),
            "roa_invalid_rate": invalid_rate,
            "roa_total": int(total),
        }

    def evaluate_predicted_states(
        self, predicted_states: Tensor, batch_size: int = 10000
    ) -> Dict[str, float]:
        """
        Evaluate predicted final states against ROA labels.

        This is used when we have model predictions for the ROA label states.
        Invalid predictions (neither success nor failure) are excluded from
        metrics and an invalid rate is reported.

        Args:
            predicted_states: Predicted states (N, state_dim)
            batch_size: Batch size for processing

        Returns:
            metrics: Dictionary of classification metrics including invalid_rate
        """
        assert len(predicted_states) == len(
            self.labels
        ), "Number of predictions must match number of ROA labels"

        all_labels_pred = []

        # Process in batches
        num_batches = (len(predicted_states) + batch_size - 1) // batch_size

        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(predicted_states))

            states_batch = predicted_states[start_idx:end_idx]
            labels_pred = self.classifier.classify_binary(states_batch)

            all_labels_pred.append(labels_pred)

        # Concatenate all predictions
        all_labels_pred = torch.cat(all_labels_pred, dim=0)

        # Compute metrics (handles invalid states)
        metrics = self._compute_metrics(all_labels_pred, self.labels)

        return metrics
