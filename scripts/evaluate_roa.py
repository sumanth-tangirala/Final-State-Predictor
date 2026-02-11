#!/usr/bin/env python
"""Evaluate trained model on test_set.txt for ROA classification.

This script:
1. Loads a trained model from experiment directory
2. Loads test_set.txt (initial_state, final_state, ground_truth_label)
3. Predicts final states from initial states
4. Classifies predictions as success/failure/separatrix using custom radius
5. Computes classification metrics: accuracy, precision, recall, specificity, F1
6. Reports separatrix % and confusion matrix

Usage:
    python scripts/evaluate_roa.py <exp_dir>
    python scripts/evaluate_roa.py <exp_dir> --radius 0.2

Examples:
    python scripts/evaluate_roa.py /path/to/experiments/pendulum/20240101_120000_direct_epochs1000_bs256
    python scripts/evaluate_roa.py /path/to/experiments/quadrotor2d/latest --radius 0.3
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from final_state_prediction.systems import create_system
from final_state_prediction.models import create_model
from omegaconf import OmegaConf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Default success radii for each system
DEFAULT_RADII = {
    "pendulum_lqr_50k": 0.1,
    "cartpole_pybullet": 0.2,
    "quadrotor2D_rl": 0.3,
    "quadrotor3D_lqr": 0.2,
}

# Map system config names to dataset names
SYSTEM_TO_DATASET = {
    "pendulum_lqr_50k": "pendulum_lqr_50k",
    "cartpole_pybullet": "cartpole_pybullet",
    "quadrotor2D_rl": "quadrotor2D_rl",
    "quadrotor3D_lqr": "quadrotor3D_lqr",
}


def find_checkpoint(exp_dir: Path) -> Path:
    """Find the best checkpoint in experiment directory."""
    checkpoint_dir = exp_dir / "checkpoints"

    # Try best_model.pt first, then final_model.pt
    for name in ["best_model.pt", "final_model.pt"]:
        checkpoint = checkpoint_dir / name
        if checkpoint.exists():
            return checkpoint

    raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")


def detect_system_from_config(exp_dir: Path) -> str:
    """Detect system name from Hydra config in experiment directory."""
    config_path = exp_dir / ".hydra" / "config.yaml"

    if config_path.exists():
        config = OmegaConf.load(config_path)
        # Get dataset_name from system config
        if hasattr(config, 'system') and hasattr(config.system, 'dataset_name'):
            return config.system.dataset_name

    # Fallback: try to detect from directory name
    exp_name = exp_dir.name.lower()
    parent_name = exp_dir.parent.name.lower()

    for system_name in DEFAULT_RADII.keys():
        if system_name.lower().replace("_", "") in parent_name.replace("_", ""):
            return system_name
        if system_name.lower().replace("_", "") in exp_name.replace("_", ""):
            return system_name

    raise ValueError(f"Could not detect system from {exp_dir}. Please specify --system.")


def load_test_set(data_dir: Path, dataset_name: str, state_dim: int) -> tuple:
    """
    Load test_set.txt file.

    Format: initial_state, final_state, ground_truth_label

    Returns:
        init_states: Initial states (N, state_dim)
        final_states: Final states (N, state_dim)
        labels: Ground truth labels (N,)
    """
    dataset_dir = data_dir / dataset_name
    test_file = dataset_dir / "test_set.txt"

    if not test_file.exists():
        raise FileNotFoundError(f"Test set not found: {test_file}")

    logger.info(f"Loading test set from {test_file}")

    data = np.loadtxt(test_file, delimiter=",")

    # For quadrotor3D, data is stored as 12D Euler but we need 13D quaternion
    # The file has: init_euler(12) + final_euler(12) + label(1) = 25 columns
    # OR: init_quat(13) + final_quat(13) + label(1) = 27 columns
    num_cols = data.shape[1]
    data_state_dim = (num_cols - 1) // 2

    # Split into init_state, final_state, label
    init_states = data[:, :data_state_dim]
    final_states = data[:, data_state_dim : 2 * data_state_dim]
    labels = data[:, -1].astype(int)

    logger.info(f"Loaded {len(labels)} test samples (data_state_dim={data_state_dim})")
    logger.info(f"  Success (label=1): {(labels == 1).sum()}")
    logger.info(f"  Failure (label=0): {(labels == 0).sum()}")

    return (
        torch.tensor(init_states, dtype=torch.float32),
        torch.tensor(final_states, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )


def classify_predictions(
    predicted_states: torch.Tensor,
    system,
    success_radius: float,
) -> torch.Tensor:
    """
    Classify predicted states as success (1), failure (0), or separatrix (-1).

    Args:
        predicted_states: Predicted final states (N, state_dim)
        system: System instance
        success_radius: Radius for success criterion

    Returns:
        labels: Classification labels (N,)
            1 = success (within radius of goal)
            0 = failure (out of bounds)
            -1 = separatrix (neither success nor failure)
    """
    N = predicted_states.shape[0]
    labels = torch.full((N,), -1, dtype=torch.long)  # Default to separatrix

    # Get goal state
    goal_state = torch.tensor(
        system.config.success.goal_state,
        device=predicted_states.device,
        dtype=predicted_states.dtype,
    )

    # Check success: euclidean distance from goal < radius
    dist_to_goal = torch.norm(predicted_states - goal_state, dim=-1)
    is_success = dist_to_goal < success_radius

    # Check failure: out of bounds (only if failure criterion enabled)
    if system.config.failure.enabled:
        is_failure = system.is_failure(predicted_states)
    else:
        # If no failure criterion, everything not success is failure
        is_failure = ~is_success

    # Assign labels
    labels[is_success] = 1
    labels[is_failure & ~is_success] = 0  # Failure takes precedence only if not success

    return labels


def compute_classification_metrics(
    pred_labels: torch.Tensor,
    true_labels: torch.Tensor,
) -> dict:
    """
    Compute classification metrics.

    Args:
        pred_labels: Predicted labels (N,) - 0=failure, 1=success, -1=separatrix
        true_labels: Ground truth labels (N,) - 0=failure, 1=success

    Returns:
        metrics: Dictionary of classification metrics
    """
    total = len(pred_labels)

    # Count separatrix points
    separatrix_mask = pred_labels == -1
    num_separatrix = separatrix_mask.sum().item()
    separatrix_pct = 100.0 * num_separatrix / total if total > 0 else 0.0

    # Filter to non-separatrix predictions for classification metrics
    valid_mask = ~separatrix_mask
    num_valid = valid_mask.sum().item()

    pred_valid = pred_labels[valid_mask]
    true_valid = true_labels[valid_mask]

    # Confusion matrix components
    # Positive class = success (1), Negative class = failure (0)
    tp = ((pred_valid == 1) & (true_valid == 1)).sum().float()
    fp = ((pred_valid == 1) & (true_valid == 0)).sum().float()
    fn = ((pred_valid == 0) & (true_valid == 1)).sum().float()
    tn = ((pred_valid == 0) & (true_valid == 0)).sum().float()

    # Metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)  # Sensitivity / TPR
    specificity = tn / (tn + fp + 1e-10)  # TNR
    f1 = 2 * (precision * recall) / (precision + recall + 1e-10)

    # Also compute metrics for separatrix points against ground truth
    sep_true_success = (true_labels[separatrix_mask] == 1).sum().item() if num_separatrix > 0 else 0
    sep_true_failure = (true_labels[separatrix_mask] == 0).sum().item() if num_separatrix > 0 else 0

    return {
        "accuracy": accuracy.item(),
        "precision": precision.item(),
        "recall": recall.item(),
        "specificity": specificity.item(),
        "f1": f1.item(),
        "tp": int(tp.item()),
        "fp": int(fp.item()),
        "fn": int(fn.item()),
        "tn": int(tn.item()),
        "total": total,
        "num_valid": num_valid,
        "num_separatrix": num_separatrix,
        "separatrix_pct": separatrix_pct,
        "separatrix_true_success": sep_true_success,
        "separatrix_true_failure": sep_true_failure,
    }


def print_results(metrics: dict, system_name: str, success_radius: float, exp_dir: Path):
    """Print evaluation results."""
    print("\n" + "=" * 70)
    print(f"ROA CLASSIFICATION RESULTS")
    print(f"System: {system_name}")
    print(f"Experiment: {exp_dir}")
    print(f"Success Radius: {success_radius}")
    print("=" * 70)

    print("\n--- Classification Metrics (excluding separatrix) ---")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  Precision:   {metrics['precision']:.4f}")
    print(f"  Recall:      {metrics['recall']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    print(f"  F1 Score:    {metrics['f1']:.4f}")

    print("\n--- Confusion Matrix ---")
    print(f"                    Predicted")
    print(f"                 Failure  Success")
    print(f"  Actual Failure   {metrics['tn']:6d}   {metrics['fp']:6d}")
    print(f"  Actual Success   {metrics['fn']:6d}   {metrics['tp']:6d}")

    print("\n--- Sample Counts ---")
    print(f"  Total samples:      {metrics['total']}")
    print(f"  Valid (classified): {metrics['num_valid']}")
    print(f"  Separatrix:         {metrics['num_separatrix']} ({metrics['separatrix_pct']:.2f}%)")

    if metrics['num_separatrix'] > 0:
        print(f"\n--- Separatrix Breakdown (ground truth) ---")
        print(f"  Actually Success: {metrics['separatrix_true_success']}")
        print(f"  Actually Failure: {metrics['separatrix_true_failure']}")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate ROA classification on test set")
    parser.add_argument("exp_dir", type=str, help="Path to experiment directory")
    parser.add_argument("--system", type=str, default=None,
                        choices=["pendulum_lqr_50k", "cartpole_pybullet", "quadrotor2D_rl", "quadrotor3D_lqr"],
                        help="System configuration (auto-detected if not specified)")
    parser.add_argument("--radius", type=float, default=None,
                        help="Success radius (default: system-specific)")
    parser.add_argument("--data-dir", type=str,
                        default="/common/users/shared/pracsys/genMoPlan/data_trajectories",
                        help="Data directory")
    parser.add_argument("--batch-size", type=int, default=10000,
                        help="Batch size for inference")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda/cpu)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file (default: exp_dir/roa_metrics.json)")

    args = parser.parse_args()

    # Resolve experiment directory
    exp_dir = Path(args.exp_dir).resolve()
    if not exp_dir.exists():
        logger.error(f"Experiment directory not found: {exp_dir}")
        sys.exit(1)

    # Device
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        device = "cpu"

    # Find checkpoint
    checkpoint_path = find_checkpoint(exp_dir)
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Detect or use specified system
    system_name = args.system if args.system else detect_system_from_config(exp_dir)
    logger.info(f"System: {system_name}")

    # Load system config
    config_path = Path(__file__).parent.parent / "configs" / "system" / f"{system_name}.yaml"
    system_config = OmegaConf.load(config_path)

    # Load model config - try from experiment first, then default
    exp_model_config = exp_dir / ".hydra" / "config.yaml"
    if exp_model_config.exists():
        full_config = OmegaConf.load(exp_model_config)
        model_config = full_config.model
    else:
        model_config_path = Path(__file__).parent.parent / "configs" / "model" / "direct.yaml"
        model_config = OmegaConf.load(model_config_path)

    # Create system and model
    logger.info(f"Creating system: {system_name}")
    system = create_system(system_config)

    logger.info(f"Creating model: {model_config.type}")
    model = create_model(model_config, system)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load test set
    data_dir = Path(args.data_dir)
    init_states, final_states, true_labels = load_test_set(
        data_dir, system_config.dataset_name, system.state_dim
    )

    # Handle Euler to quaternion conversion for Quadrotor3D
    if system_name == "quadrotor3D_lqr" and init_states.shape[-1] == 12:
        from final_state_prediction.systems.quadrotor3d import convert_euler_state_to_quaternion
        init_states = convert_euler_state_to_quaternion(init_states)
        final_states = convert_euler_state_to_quaternion(final_states)
        logger.info("Converted Euler angles to quaternions for Quadrotor3D")

    # Get success radius
    success_radius = args.radius if args.radius is not None else DEFAULT_RADII.get(system_name, 0.1)
    logger.info(f"Using success radius: {success_radius}")

    # Run inference
    logger.info("Running inference...")
    all_predictions = []

    with torch.no_grad():
        for i in tqdm(range(0, len(init_states), args.batch_size), desc="Predicting"):
            batch_init = init_states[i : i + args.batch_size].to(device)

            # Encode input
            batch_encoded = system.encode_state(batch_init)

            # Predict
            batch_pred = model(batch_encoded)
            all_predictions.append(batch_pred.cpu())

    predicted_states = torch.cat(all_predictions, dim=0)

    # Classify predictions
    logger.info("Classifying predictions...")
    pred_labels = classify_predictions(predicted_states, system, success_radius)

    # Compute metrics
    metrics = compute_classification_metrics(pred_labels, true_labels)

    # Print results
    print_results(metrics, system_name, success_radius, exp_dir)

    # Save metrics
    output_path = Path(args.output) if args.output else exp_dir / "roa_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "system": system_name,
        "exp_dir": str(exp_dir),
        "checkpoint": str(checkpoint_path),
        "success_radius": success_radius,
        "metrics": metrics,
    }

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
