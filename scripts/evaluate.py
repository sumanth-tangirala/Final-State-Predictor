#!/usr/bin/env python
"""Evaluate trained model on test_set.txt for both regression and classification.

This script:
1. Loads a trained model from experiment directory
2. Loads test_set.txt (initial_state, final_state, ground_truth_label)
3. Predicts final states from initial states
4. Computes regression metrics (MSE, MAE, RMSE per component)
5. Computes classification metrics (accuracy, precision, recall, specificity, F1)

Usage:
    python scripts/evaluate.py <exp_dir>
    python scripts/evaluate.py <exp_dir> --radius 0.2

Examples:
    python scripts/evaluate.py /path/to/experiments/pendulum/20240101_120000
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


def find_checkpoint(exp_dir: Path) -> Path:
    """Find the best checkpoint in experiment directory."""
    checkpoint_dir = exp_dir / "checkpoints"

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


def load_test_set(data_dir: Path, dataset_name: str) -> tuple:
    """Load test_set.txt file."""
    dataset_dir = data_dir / dataset_name
    test_file = dataset_dir / "test_set.txt"

    if not test_file.exists():
        raise FileNotFoundError(f"Test set not found: {test_file}")

    logger.info(f"Loading test set from {test_file}")
    data = np.loadtxt(test_file, delimiter=",")

    num_cols = data.shape[1]
    data_state_dim = (num_cols - 1) // 2

    init_states = data[:, :data_state_dim]
    final_states = data[:, data_state_dim : 2 * data_state_dim]
    labels = data[:, -1].astype(int)

    logger.info(f"Loaded {len(labels)} test samples (state_dim={data_state_dim})")
    logger.info(f"  Success (label=1): {(labels == 1).sum()}")
    logger.info(f"  Failure (label=0): {(labels == 0).sum()}")

    return (
        torch.tensor(init_states, dtype=torch.float32),
        torch.tensor(final_states, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )


def compute_regression_metrics(predicted: torch.Tensor, target: torch.Tensor, system) -> dict:
    """Compute regression metrics (both unweighted and weighted)."""
    # Per-component errors (unweighted)
    mse_per_comp, mae_per_comp = system.compute_per_component_errors(predicted, target, use_weights=False)

    # Overall unweighted metrics
    overall_mse = mse_per_comp.sum().item()
    overall_mae = mae_per_comp.mean().item()
    overall_rmse = np.sqrt(overall_mse)

    # Per-component errors (weighted)
    mse_per_comp_w, mae_per_comp_w = system.compute_per_component_errors(predicted, target, use_weights=True)
    weighted_mse = mse_per_comp_w.sum().item()
    weighted_mae = mae_per_comp_w.mean().item()
    weighted_rmse = np.sqrt(weighted_mse)

    # Per-component dict
    component_names = system.component_names
    mse_by_comp = {name: mse for name, mse in zip(component_names, mse_per_comp.tolist())}
    mae_by_comp = {name: mae for name, mae in zip(component_names, mae_per_comp.tolist())}

    # Get loss weights
    loss_weights = system.get_loss_weights()

    return {
        "overall_mse": overall_mse,
        "overall_mae": overall_mae,
        "overall_rmse": overall_rmse,
        "weighted_mse": weighted_mse,
        "weighted_mae": weighted_mae,
        "weighted_rmse": weighted_rmse,
        "mse_by_component": mse_by_comp,
        "mae_by_component": mae_by_comp,
        "loss_weights": loss_weights,
    }


def compute_classification_metrics(
    predicted_states: torch.Tensor,
    true_labels: torch.Tensor,
    system,
    success_radius: float,
) -> dict:
    """Compute classification metrics."""
    N = predicted_states.shape[0]

    # Get goal state
    goal_state = torch.tensor(
        system.config.success.goal_state,
        device=predicted_states.device,
        dtype=predicted_states.dtype,
    )

    # Check success: distance from goal < radius
    dist_to_goal = torch.norm(predicted_states - goal_state, dim=-1)
    pred_success = dist_to_goal < success_radius

    # Check failure (out of bounds)
    if system.config.failure.enabled:
        pred_failure = system.is_failure(predicted_states)
    else:
        pred_failure = ~pred_success

    # Classify: 1=success, 0=failure, -1=separatrix
    pred_labels = torch.full((N,), -1, dtype=torch.long)
    pred_labels[pred_success] = 1
    pred_labels[pred_failure & ~pred_success] = 0

    # Count separatrix
    separatrix_mask = pred_labels == -1
    num_separatrix = separatrix_mask.sum().item()
    separatrix_pct = 100.0 * num_separatrix / N

    # Filter to non-separatrix for classification metrics
    valid_mask = ~separatrix_mask
    pred_valid = pred_labels[valid_mask]
    true_valid = true_labels[valid_mask]

    # Confusion matrix (positive=success, negative=failure)
    tp = ((pred_valid == 1) & (true_valid == 1)).sum().float()
    fp = ((pred_valid == 1) & (true_valid == 0)).sum().float()
    fn = ((pred_valid == 0) & (true_valid == 1)).sum().float()
    tn = ((pred_valid == 0) & (true_valid == 0)).sum().float()

    # Metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    specificity = tn / (tn + fp + 1e-10)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-10)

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
        "num_separatrix": num_separatrix,
        "separatrix_pct": separatrix_pct,
        "total": N,
    }


def print_results(reg_metrics: dict, cls_metrics: dict, system_name: str,
                  success_radius: float, exp_dir: Path, component_names: list):
    """Print evaluation results."""
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print(f"System: {system_name}")
    print(f"Experiment: {exp_dir.name}")
    print(f"Success Radius: {success_radius}")
    print("=" * 70)

    print("\n" + "-" * 40)
    print("REGRESSION METRICS (Final State Error)")
    print("-" * 40)
    print("  Unweighted:")
    print(f"    MSE:  {reg_metrics['overall_mse']:.6f}")
    print(f"    MAE:  {reg_metrics['overall_mae']:.6f}")
    print(f"    RMSE: {reg_metrics['overall_rmse']:.6f}")

    print("\n  Weighted (by log(range)):")
    print(f"    MSE:  {reg_metrics['weighted_mse']:.6f}")
    print(f"    MAE:  {reg_metrics['weighted_mae']:.6f}")
    print(f"    RMSE: {reg_metrics['weighted_rmse']:.6f}")

    print("\n  Loss Weights (proportional to log(range)):")
    for name in component_names:
        weight = reg_metrics['loss_weights'][name]
        print(f"    {name}: {weight:.4f}")

    print("\n  Per-Component MAE (unweighted):")
    for name in component_names:
        mae = reg_metrics['mae_by_component'][name]
        print(f"    {name}: {mae:.6f}")

    print("\n" + "-" * 40)
    print("CLASSIFICATION METRICS")
    print("-" * 40)
    print(f"  Accuracy:    {cls_metrics['accuracy']:.4f}")
    print(f"  Precision:   {cls_metrics['precision']:.4f}")
    print(f"  Recall:      {cls_metrics['recall']:.4f}")
    print(f"  Specificity: {cls_metrics['specificity']:.4f}")
    print(f"  F1 Score:    {cls_metrics['f1']:.4f}")

    print("\n  Confusion Matrix:")
    print(f"                    Predicted")
    print(f"                 Failure  Success")
    print(f"  Actual Failure   {cls_metrics['tn']:6d}   {cls_metrics['fp']:6d}")
    print(f"  Actual Success   {cls_metrics['fn']:6d}   {cls_metrics['tp']:6d}")

    print(f"\n  Separatrix: {cls_metrics['num_separatrix']} ({cls_metrics['separatrix_pct']:.2f}%)")
    print(f"  Total samples: {cls_metrics['total']}")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on test set")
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
                        help="Output JSON file (default: exp_dir/eval_metrics.json)")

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

    # Detect system
    system_name = args.system if args.system else detect_system_from_config(exp_dir)
    logger.info(f"System: {system_name}")

    # Load configs
    config_path = Path(__file__).parent.parent / "configs" / "system" / f"{system_name}.yaml"
    system_config = OmegaConf.load(config_path)

    exp_model_config = exp_dir / ".hydra" / "config.yaml"
    if exp_model_config.exists():
        full_config = OmegaConf.load(exp_model_config)
        model_config = full_config.model
    else:
        model_config_path = Path(__file__).parent.parent / "configs" / "model" / "direct.yaml"
        model_config = OmegaConf.load(model_config_path)

    # Create system and model
    system = create_system(system_config)
    model = create_model(model_config, system)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load test set
    data_dir = Path(args.data_dir)
    init_states, final_states, true_labels = load_test_set(data_dir, system_config.dataset_name)

    # Handle Euler to quaternion conversion for Quadrotor3D
    if system_name == "quadrotor3D_lqr" and init_states.shape[-1] == 12:
        from final_state_prediction.systems.quadrotor3d import convert_euler_state_to_quaternion
        init_states = convert_euler_state_to_quaternion(init_states)
        final_states = convert_euler_state_to_quaternion(final_states)
        logger.info("Converted Euler angles to quaternions")

    # Get success radius
    success_radius = args.radius if args.radius is not None else DEFAULT_RADII.get(system_name, 0.1)
    logger.info(f"Using success radius: {success_radius}")

    # Run inference
    logger.info("Running inference...")
    all_predictions = []

    with torch.no_grad():
        for i in tqdm(range(0, len(init_states), args.batch_size), desc="Predicting"):
            batch_init = init_states[i : i + args.batch_size].to(device)
            batch_encoded = system.encode_state(batch_init)
            batch_pred = model(batch_encoded)
            all_predictions.append(batch_pred.cpu())

    predicted_states = torch.cat(all_predictions, dim=0)

    # Compute metrics
    logger.info("Computing metrics...")
    reg_metrics = compute_regression_metrics(predicted_states, final_states, system)
    cls_metrics = compute_classification_metrics(predicted_states, true_labels, system, success_radius)

    # Print results
    print_results(reg_metrics, cls_metrics, system_name, success_radius, exp_dir, system.component_names)

    # Save metrics
    output_path = Path(args.output) if args.output else exp_dir / "eval_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "system": system_name,
        "exp_dir": str(exp_dir),
        "checkpoint": str(checkpoint_path),
        "success_radius": success_radius,
        "regression": reg_metrics,
        "classification": cls_metrics,
    }

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
