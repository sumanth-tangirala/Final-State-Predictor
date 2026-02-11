"""Evaluation utilities for metrics and logging."""

import torch
from torch import Tensor
from typing import Dict, Optional
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)


def evaluate_regression(
    y_pred: Tensor, y_true: Tensor, system, prefix: str = ""
) -> Dict[str, float]:
    """
    Evaluate regression metrics.

    Args:
        y_pred: Predicted states (N, state_dim)
        y_true: True states (N, state_dim)
        system: System instance for manifold operations
        prefix: Prefix for metric names (e.g., "test_")

    Returns:
        metrics: Dictionary of regression metrics
    """
    # Compute per-component errors
    mse_per_component, mae_per_component = system.compute_per_component_errors(
        y_pred, y_true
    )

    # Overall metrics
    overall_mse = mse_per_component.sum().item()
    overall_mae = mae_per_component.mean().item()
    overall_rmse = torch.sqrt(mse_per_component.sum()).item()

    metrics = {
        f"{prefix}overall_mse": overall_mse,
        f"{prefix}overall_mae": overall_mae,
        f"{prefix}overall_rmse": overall_rmse,
        f"{prefix}mse_per_component": mse_per_component.tolist(),
        f"{prefix}mae_per_component": mae_per_component.tolist(),
    }

    return metrics


def evaluate_classification(
    y_pred: Tensor, labels_true: Tensor, classifier, prefix: str = ""
) -> Dict[str, float]:
    """
    Evaluate classification metrics.

    Args:
        y_pred: Predicted states (N, state_dim)
        labels_true: True labels (N,) - 0=failure, 1=success
        classifier: StateClassifier instance
        prefix: Prefix for metric names (e.g., "roa_")

    Returns:
        metrics: Dictionary of classification metrics
    """
    metrics = classifier.compute_metrics(y_pred, labels_true)

    # Add prefix to all keys
    metrics = {f"{prefix}{k}": v for k, v in metrics.items()}

    return metrics


def log_metrics(metrics: Dict[str, any], step: Optional[int] = None):
    """
    Log metrics to console and/or logger.

    Args:
        metrics: Dictionary of metrics
        step: Optional step/epoch number
    """
    if step is not None:
        logger.info(f"Step {step} metrics:")
    else:
        logger.info("Metrics:")

    for key, value in metrics.items():
        if isinstance(value, (list, tuple)):
            # For per-component metrics
            value_str = "[" + ", ".join(f"{v:.6f}" for v in value) + "]"
            logger.info(f"  {key}: {value_str}")
        elif isinstance(value, float):
            logger.info(f"  {key}: {value:.6f}")
        elif isinstance(value, int):
            logger.info(f"  {key}: {value}")
        else:
            logger.info(f"  {key}: {value}")


def save_metrics(metrics: Dict, output_path: Path, filename: str = "metrics.json"):
    """
    Save metrics to JSON file.

    Args:
        metrics: Dictionary of metrics
        output_path: Directory to save metrics
        filename: Name of JSON file
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / filename

    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Saved metrics to {output_file}")


def aggregate_metrics(
    metrics_list: list[Dict], aggregation: str = "mean"
) -> Dict[str, float]:
    """
    Aggregate metrics across multiple evaluations.

    Args:
        metrics_list: List of metric dictionaries
        aggregation: Aggregation method ("mean", "std", "min", "max")

    Returns:
        aggregated: Dictionary of aggregated metrics
    """
    if not metrics_list:
        return {}

    # Get all keys
    all_keys = set()
    for m in metrics_list:
        all_keys.update(m.keys())

    aggregated = {}

    for key in all_keys:
        # Collect values for this key
        values = [m[key] for m in metrics_list if key in m]

        if not values:
            continue

        # Check if values are lists (per-component metrics)
        if isinstance(values[0], (list, tuple)):
            # Aggregate per component
            values_tensor = torch.tensor(values)

            if aggregation == "mean":
                agg_value = values_tensor.mean(dim=0).tolist()
            elif aggregation == "std":
                agg_value = values_tensor.std(dim=0).tolist()
            elif aggregation == "min":
                agg_value = values_tensor.min(dim=0)[0].tolist()
            elif aggregation == "max":
                agg_value = values_tensor.max(dim=0)[0].tolist()
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")

        elif isinstance(values[0], (int, float)):
            # Aggregate scalars
            values_tensor = torch.tensor(values, dtype=torch.float32)

            if aggregation == "mean":
                agg_value = values_tensor.mean().item()
            elif aggregation == "std":
                agg_value = values_tensor.std().item()
            elif aggregation == "min":
                agg_value = values_tensor.min().item()
            elif aggregation == "max":
                agg_value = values_tensor.max().item()
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")

        else:
            # Can't aggregate non-numeric values
            continue

        aggregated[f"{key}_{aggregation}"] = agg_value

    return aggregated


def compute_error_statistics(
    y_pred: Tensor, y_true: Tensor, system
) -> Dict[str, Tensor]:
    """
    Compute detailed error statistics.

    Args:
        y_pred: Predicted states (N, state_dim)
        y_true: True states (N, state_dim)
        system: System instance

    Returns:
        stats: Dictionary of error statistics
    """
    # Per-sample distances
    dists = system.manifold.dist(y_pred, y_true)  # (N, num_components)

    # Per-sample total error
    total_error = dists.sum(dim=-1)  # (N,)

    # Compute percentiles
    percentiles = [10, 25, 50, 75, 90, 95, 99]
    percentile_values = torch.quantile(
        total_error, torch.tensor(percentiles) / 100.0
    )

    stats = {
        "error_mean": total_error.mean(),
        "error_std": total_error.std(),
        "error_min": total_error.min(),
        "error_max": total_error.max(),
        "error_median": total_error.median(),
    }

    # Add percentiles
    for p, val in zip(percentiles, percentile_values):
        stats[f"error_p{p}"] = val

    return stats


def print_training_summary(
    train_history: list[Dict],
    val_history: list[Dict],
    test_metrics: Optional[Dict] = None,
    roa_metrics: Optional[Dict] = None,
):
    """
    Print a summary of training results.

    Args:
        train_history: List of training metrics per epoch
        val_history: List of validation metrics per epoch
        test_metrics: Optional test metrics (includes both regression and classification)
        roa_metrics: Optional ROA classification metrics (legacy, kept for compatibility)
    """
    logger.info("=" * 80)
    logger.info("TRAINING SUMMARY")
    logger.info("=" * 80)

    # Training
    if train_history:
        final_train = train_history[-1]
        logger.info(f"Final training loss: {final_train['train_loss']:.6f}")

    # Validation
    if val_history:
        final_val = val_history[-1]
        logger.info(f"Final validation loss: {final_val['val_loss']:.6f}")

        best_val = min(val_history, key=lambda x: x["val_loss"])
        logger.info(f"Best validation loss: {best_val['val_loss']:.6f}")

    # Test regression
    if test_metrics:
        logger.info("\nTest Regression Metrics:")
        if 'test_overall_mse' in test_metrics:
            logger.info(f"  MSE: {test_metrics['test_overall_mse']:.6f}")
        if 'test_overall_mae' in test_metrics:
            logger.info(f"  MAE: {test_metrics['test_overall_mae']:.6f}")
        if 'test_overall_rmse' in test_metrics:
            logger.info(f"  RMSE: {test_metrics['test_overall_rmse']:.6f}")

        # Classification metrics (now part of test_metrics from test_set.txt)
        if 'accuracy' in test_metrics:
            logger.info("\nClassification Metrics:")
            logger.info(f"  Accuracy:    {test_metrics['accuracy']:.4f}")
            logger.info(f"  Precision:   {test_metrics['precision']:.4f}")
            logger.info(f"  Recall:      {test_metrics['recall']:.4f}")
            logger.info(f"  Specificity: {test_metrics['specificity']:.4f}")
            logger.info(f"  F1 Score:    {test_metrics['f1']:.4f}")
            if 'confusion_matrix' in test_metrics:
                cm = test_metrics['confusion_matrix']
                logger.info(f"  Confusion: TP={cm['tp']}, TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}")

    # ROA classification (legacy support)
    if roa_metrics:
        logger.info("\nROA Classification Metrics:")
        logger.info(f"  Accuracy:    {roa_metrics.get('roa_accuracy', 'N/A'):.4f}")
        logger.info(f"  Precision:   {roa_metrics.get('roa_precision', 'N/A'):.4f}")
        logger.info(f"  Recall:      {roa_metrics.get('roa_recall', 'N/A'):.4f}")
        if 'roa_specificity' in roa_metrics:
            logger.info(f"  Specificity: {roa_metrics['roa_specificity']:.4f}")
        logger.info(f"  F1:          {roa_metrics.get('roa_f1', 'N/A'):.4f}")
        if 'roa_invalid_rate' in roa_metrics:
            logger.info(f"  Invalid Rate: {roa_metrics['roa_invalid_rate']:.4f}")

    logger.info("=" * 80)
