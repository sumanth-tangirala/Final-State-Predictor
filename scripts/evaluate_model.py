#!/usr/bin/env python
"""
Standalone evaluation script for trained models.

Loads a trained model checkpoint and evaluates on the test set (final_states.txt).

This script performs:
1. Final State Regression: Measures prediction accuracy on (start, final) pairs
2. ROA Classification: Evaluates against roa_labels.txt ground truth (if available)

The script automatically infers the system and model type from the experiment config.
By default, it updates the test_metrics and roa_metrics in final_metrics.json.

Usage:
    python scripts/evaluate_model.py --exp_dir /path/to/experiment
    python scripts/evaluate_model.py --exp_dir /path/to/experiment --checkpoint best_model
"""

import argparse
import logging
import json
from datetime import datetime
import torch
from pathlib import Path
from tqdm import tqdm

from omegaconf import OmegaConf

from final_state_prediction.systems import create_system
from final_state_prediction.models import create_model, TangentSpacePredictor
from final_state_prediction.data import create_evaluation_dataset
from final_state_prediction.classification import StateClassifier, ROAEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model on test set")
    parser.add_argument("--exp_dir", type=str, required=True,
                       help="Path to the experiment directory")
    parser.add_argument("--checkpoint", type=str, default='best_model',
                       help="Name of the checkpoint (e.g., best_model, epoch_100)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")
    parser.add_argument("--batch-size", type=int, default=200000,
                       help="Batch size for evaluation")
    parser.add_argument("--output", type=str, default=None,
                       help="Path to save evaluation results (JSON)")



    args = parser.parse_args()

    # Load experiment configuration
    exp_dir = Path(args.exp_dir)
    config_path = exp_dir / ".hydra" / "config.yaml"
    
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return
    
    logger.info(f"Loading configuration from: {config_path}")
    exp_config = OmegaConf.load(config_path)
    
    # Extract system and model names from config
    system_name = exp_config.system.name
    model_name = exp_config.model.name

    logger.info(f"Detected system: {system_name}")
    logger.info(f"Detected model: {model_name}")

    # Check device
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        device = "cpu"

    # Create system using experiment config
    logger.info("Creating system...")
    system = create_system(exp_config.system)
    logger.info(f"System: {system}")

    # Create model using experiment config
    logger.info("Creating model...")
    model = create_model(exp_config.model, system)

    # Load checkpoint
    logger.info(f"Loading checkpoint from: {args.checkpoint}")
    checkpoint = torch.load(exp_dir / "checkpoints" / f"{args.checkpoint}.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    epoch = checkpoint.get("epoch", "unknown")
    logger.info(f"Loaded model from epoch {epoch}")

    # Create evaluation dataset from final_states.txt
    logger.info("Loading evaluation dataset (final_states.txt)...")
    data_dir = Path(exp_config.paths.data_dir)

    try:
        eval_dataset = create_evaluation_dataset(data_dir, system)
        logger.info(f"Evaluation dataset: {len(eval_dataset)} pairs")
    except FileNotFoundError as e:
        logger.error(f"Could not load evaluation dataset: {e}")
        logger.error("Make sure final_states.txt exists in train_test_splits/")
        return

    eval_loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    # Run final state regression evaluation
    logger.info("\n" + "="*60)
    logger.info("FINAL STATE REGRESSION EVALUATION")
    logger.info("="*60)

    is_tangent_model = isinstance(model, TangentSpacePredictor)

    all_y_pred = []
    all_y_true = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Evaluating"):
            x_t_enc, x_t_raw, x_T, label = batch
            x_t_enc = x_t_enc.to(device)
            x_t_raw = x_t_raw.to(device)
            x_T = x_T.to(device)

            if is_tangent_model:
                y_pred = model(x_t_enc, x_t_raw)
            else:
                y_pred = model(x_t_enc)

            loss = system.compute_loss(y_pred, x_T)
            total_loss += loss.item()

            all_y_pred.append(y_pred.cpu())
            all_y_true.append(x_T.cpu())
            all_labels.append(label)

    all_y_pred = torch.cat(all_y_pred, dim=0)
    all_y_true = torch.cat(all_y_true, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    avg_loss = total_loss / len(eval_loader)
    mse_per_component, mae_per_component = system.compute_per_component_errors(
        all_y_pred, all_y_true
    )

    # Create per-component metrics with names
    component_names = system.component_names
    mae_by_component = {
        name: mae for name, mae in zip(component_names, mae_per_component.tolist())
    }
    mse_by_component = {
        name: mse for name, mse in zip(component_names, mse_per_component.tolist())
    }

    test_metrics = {
        "test_loss": avg_loss,
        "test_overall_mse": mse_per_component.sum().item(),
        "test_overall_mae": mae_per_component.sum().item(),
        "test_mae_by_component": mae_by_component,
        "test_mse_by_component": mse_by_component,
        "num_samples": len(eval_dataset),
    }

    logger.info(f"Test Loss: {avg_loss:.6f}")
    logger.info(f"Overall MSE: {test_metrics['test_overall_mse']:.6f}")
    logger.info(f"Overall MAE: {test_metrics['test_overall_mae']:.6f}")

    # Log per-component MAE with names
    mae_parts = [f"{name}: {v:.4f}" for name, v in mae_by_component.items()]
    logger.info(f"MAE by component: {' | '.join(mae_parts)}")

    # Test set classification: classify predicted final states vs ground truth labels
    logger.info("\n" + "="*60)
    logger.info("TEST SET CLASSIFICATION")
    logger.info("="*60)

    pred_success = system.is_success(all_y_pred)
    true_success = all_labels == 1

    tp = (pred_success & true_success).sum().item()
    tn = (~pred_success & ~true_success).sum().item()
    fp = (pred_success & ~true_success).sum().item()
    fn = (~pred_success & true_success).sum().item()
    total = len(all_labels)

    cls_accuracy = (tp + tn) / total if total > 0 else 0.0
    cls_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    cls_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    cls_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    cls_f1 = 2 * cls_precision * cls_recall / (cls_precision + cls_recall) if (cls_precision + cls_recall) > 0 else 0.0

    logger.info(f"Accuracy:    {cls_accuracy:.4f}")
    logger.info(f"Precision:   {cls_precision:.4f}")
    logger.info(f"Recall:      {cls_recall:.4f}")
    logger.info(f"Specificity: {cls_specificity:.4f}")
    logger.info(f"F1 Score:    {cls_f1:.4f}")
    logger.info(f"Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    test_metrics["cls_accuracy"] = cls_accuracy
    test_metrics["cls_precision"] = cls_precision
    test_metrics["cls_recall"] = cls_recall
    test_metrics["cls_specificity"] = cls_specificity
    test_metrics["cls_f1"] = cls_f1
    test_metrics["confusion_matrix"] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn}

    # Run ROA classification evaluation
    logger.info("\n" + "="*60)
    logger.info("ROA CLASSIFICATION EVALUATION")
    logger.info("="*60)

    roa_metrics = None
    try:
        dataset_dir = data_dir / system.config.dataset_name
        classifier = StateClassifier(system)
        roa_evaluator = ROAEvaluator(dataset_dir, classifier)

        logger.info(f"ROA labels loaded: {len(roa_evaluator.states)} states")

        roa_metrics = roa_evaluator.evaluate()

        logger.info(f"Accuracy:     {roa_metrics['roa_accuracy']:.4f}")
        logger.info(f"Precision:    {roa_metrics['roa_precision']:.4f}")
        logger.info(f"Recall:       {roa_metrics['roa_recall']:.4f}")
        logger.info(f"F1 Score:     {roa_metrics['roa_f1']:.4f}")
        logger.info(f"Invalid Rate: {roa_metrics['roa_invalid_rate']:.4f} ({roa_metrics['roa_num_invalid']}/{roa_metrics['roa_total']})")
        logger.info(f"Confusion Matrix (valid predictions only):")
        logger.info(f"  TP: {roa_metrics['roa_tp']}, FP: {roa_metrics['roa_fp']}")
        logger.info(f"  FN: {roa_metrics['roa_fn']}, TN: {roa_metrics['roa_tn']}")

    except FileNotFoundError as e:
        logger.warning(f"ROA labels not found: {e}")
        logger.warning("ROA evaluation skipped")

    # Update final_metrics.json in exp_dir
    final_metrics_path = exp_dir / "final_metrics.json"

    if final_metrics_path.exists():
        # Load existing metrics and update
        with open(final_metrics_path, "r") as f:
            final_metrics = json.load(f)
        logger.info(f"Updating existing final_metrics.json")
    else:
        # Create new metrics structure
        final_metrics = {
            "metadata": {
                "system": system_name,
                "model": model_name,
                "component_names": component_names,
            },
            "train_history": [],
            "val_history": [],
        }
        logger.info(f"Creating new final_metrics.json")

    # Update test and ROA metrics
    final_metrics["test_metrics"] = test_metrics
    final_metrics["roa_metrics"] = roa_metrics
    final_metrics["metadata"]["last_evaluation"] = datetime.now().isoformat()
    final_metrics["metadata"]["evaluation_checkpoint"] = args.checkpoint

    # Save updated metrics
    with open(final_metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)
    logger.info(f"Saved metrics to: {final_metrics_path}")

    # Also save to custom output path if specified
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(final_metrics, f, indent=2)
        logger.info(f"Also saved to: {output_path}")

    logger.info("\n" + "="*60)
    logger.info("EVALUATION COMPLETE")
    logger.info("="*60)


if __name__ == "__main__":
    main()
