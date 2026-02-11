#!/usr/bin/env python
"""Main training script with Hydra configuration.

This script handles training, validation, and final evaluation:
1. Trains on train split (from shuffled_indices.txt)
2. Validates on val split (from shuffled_indices.txt)
3. Evaluates on test set (from test_set.txt) after training
   - Regression: compares predicted vs true final states
   - Classification: compares predicted success/failure vs ground truth labels
"""

import logging
from datetime import datetime
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

from final_state_prediction.systems import create_system
from final_state_prediction.models import create_model
from final_state_prediction.data import create_dataset_splits, create_evaluation_dataset
from final_state_prediction.training import Trainer
from final_state_prediction.classification import StateClassifier, ROAEvaluator
from final_state_prediction.utils.evaluation import (
    print_training_summary,
    save_metrics,
)

logger = logging.getLogger(__name__)


def setup_logging(config: DictConfig):  # noqa: ARG001
    """Setup logging configuration."""
    # config parameter kept for potential future use (e.g., configurable log levels)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler("training.log"),
            logging.StreamHandler(),
        ],
    )


@torch.no_grad()
def evaluate_on_test_set(model, system, data_dir, device, batch_size, is_tangent_model):
    """
    Evaluate model on test set (test_set.txt).

    Performs both regression evaluation (comparing predicted vs true final states)
    and classification evaluation (comparing predicted success/failure vs ground truth labels).

    Args:
        model: Trained model
        system: System instance
        data_dir: Path to data directory
        device: Device to use
        batch_size: Batch size for evaluation
        is_tangent_model: Whether model is TangentSpacePredictor

    Returns:
        test_metrics: Dictionary of test metrics (regression + classification)
    """
    logger.info("=" * 60)
    logger.info("FINAL STATE EVALUATION (Test Set)")
    logger.info("=" * 60)

    try:
        eval_dataset = create_evaluation_dataset(data_dir, system)
        logger.info(f"Test dataset: {len(eval_dataset)} pairs from test_set.txt")
    except FileNotFoundError as e:
        logger.warning(f"Could not load test dataset: {e}")
        logger.warning("Test evaluation skipped (test_set.txt not found)")
        return None

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model.eval()
    all_y_pred = []
    all_y_true = []
    all_labels = []
    total_loss = 0.0

    for batch in tqdm(eval_loader, desc="Evaluating on test set"):
        x_t_enc, x_t_raw, x_T, labels = batch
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
        all_labels.append(labels)

    all_y_pred = torch.cat(all_y_pred, dim=0)
    all_y_true = torch.cat(all_y_true, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # Regression metrics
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

    # Classification metrics using system.is_success()
    pred_success = system.is_success(all_y_pred)  # (N,) bool
    true_success = all_labels == 1  # (N,) bool

    # Compute confusion matrix elements
    tp = (pred_success & true_success).sum().item()
    tn = (~pred_success & ~true_success).sum().item()
    fp = (pred_success & ~true_success).sum().item()
    fn = (~pred_success & true_success).sum().item()
    total = len(all_labels)

    # Classification metrics
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    test_metrics = {
        # Regression metrics
        "test_loss": avg_loss,
        "test_overall_mse": mse_per_component.sum().item(),
        "test_overall_mae": mae_per_component.sum().item(),
        "test_mae_by_component": mae_by_component,
        "test_mse_by_component": mse_by_component,
        "num_samples": len(eval_dataset),
        # Classification metrics
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }

    # Log regression metrics
    logger.info("--- Regression Metrics ---")
    logger.info(f"Test Loss: {avg_loss:.6f}")
    logger.info(f"Overall MSE: {test_metrics['test_overall_mse']:.6f}")
    logger.info(f"Overall MAE: {test_metrics['test_overall_mae']:.6f}")

    # Log classification metrics
    logger.info("--- Classification Metrics ---")
    logger.info(f"Accuracy:    {accuracy:.4f}")
    logger.info(f"Precision:   {precision:.4f}")
    logger.info(f"Recall:      {recall:.4f}")
    logger.info(f"Specificity: {specificity:.4f}")
    logger.info(f"F1 Score:    {f1:.4f}")
    logger.info(f"Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    return test_metrics


def evaluate_roa(system, data_dir):
    """
    Evaluate ROA classification.

    Args:
        system: System instance
        data_dir: Path to data directory

    Returns:
        roa_metrics: Dictionary of ROA metrics or None
    """
    logger.info("=" * 60)
    logger.info("ROA CLASSIFICATION EVALUATION")
    logger.info("=" * 60)

    try:
        dataset_dir = data_dir / system.config.dataset_name
        classifier = StateClassifier(system)
        roa_evaluator = ROAEvaluator(dataset_dir, classifier)

        logger.info(f"ROA labels: {len(roa_evaluator.states)} states")
        roa_metrics = roa_evaluator.evaluate()

        logger.info(f"Accuracy:     {roa_metrics['roa_accuracy']:.4f}")
        logger.info(f"Precision:    {roa_metrics['roa_precision']:.4f}")
        logger.info(f"Recall:       {roa_metrics['roa_recall']:.4f}")
        logger.info(f"F1 Score:     {roa_metrics['roa_f1']:.4f}")
        logger.info(f"Invalid Rate: {roa_metrics['roa_invalid_rate']:.4f} ({roa_metrics['roa_num_invalid']}/{roa_metrics['roa_total']})")

        return roa_metrics

    except FileNotFoundError as e:
        logger.warning(f"ROA labels not found: {e}")
        logger.warning("ROA evaluation skipped")
        return None


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig):
    """
    Main training function.

    Trains on train split, validates on val split, and evaluates on test set.

    Args:
        config: Hydra configuration
    """
    # Setup logging
    setup_logging(config)

    logger.info("=" * 80)
    logger.info("CONFIGURATION")
    logger.info("=" * 80)
    logger.info(OmegaConf.to_yaml(config))
    logger.info("=" * 80)

    # Set random seed
    torch.manual_seed(config.experiment.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.experiment.seed)

    # Device
    device = config.experiment.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        device = "cpu"

    logger.info(f"Using device: {device}")

    # Create system
    logger.info(f"Creating system: {config.system.name}")
    system = create_system(config.system)
    logger.info(f"System: {system}")

    # Create datasets (train and val only)
    logger.info("Creating datasets...")
    train_dataset, val_dataset = create_dataset_splits(
        data_dir=Path(config.paths.data_dir),
        system=system,
        config=config.dataset,
    )

    logger.info(f"Train dataset: {len(train_dataset)} pairs")
    logger.info(f"Val dataset: {len(val_dataset)} pairs")

    # Normalization is now handled internally by System class using bounds
    logger.info(f"Using bounds-based normalization (input_dim={system.input_dim})")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Create model
    logger.info(f"Creating model: {config.model.name}")
    model = create_model(config.model, system)
    logger.info(f"Model: {model}")

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {num_params:,}")
    logger.info(f"Trainable parameters: {num_trainable:,}")

    # Check if model uses tangent space
    from final_state_prediction.models import TangentSpacePredictor
    is_tangent_model = isinstance(model, TangentSpacePredictor)

    # Create trainer
    logger.info("Creating trainer...")
    trainer = Trainer(
        model=model,
        system=system,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=None,
        config=config.training,
        device=device,
        checkpoint_dir=Path(config.paths.checkpoint_dir),
    )

    # Train
    logger.info("Starting training...")
    early_stopping = getattr(config.training, 'early_stopping_patience', 0)
    history = trainer.train(
        num_epochs=config.training.num_epochs,
        eval_every=config.training.eval_every,
        save_every=config.training.save_every,
        roa_evaluator=None,
        early_stopping_patience=early_stopping,
    )

    # =========================================================================
    # FINAL EVALUATION (after training)
    # =========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("FINAL EVALUATION")
    logger.info("=" * 80)

    data_dir = Path(config.paths.data_dir)

    # Evaluate on test set (final_states.txt)
    test_metrics = evaluate_on_test_set(
        model=model,
        system=system,
        data_dir=data_dir,
        device=device,
        batch_size=config.training.batch_size,
        is_tangent_model=is_tangent_model,
    )

    # Evaluate ROA classification
    roa_metrics = evaluate_roa(system, data_dir)

    # Print summary
    print_training_summary(
        train_history=history["train_history"],
        val_history=history["val_history"],
        test_metrics=test_metrics,
        roa_metrics=roa_metrics,
    )

    # Save final metrics with metadata
    final_metrics = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "system": config.system.name,
            "model": config.model.name,
            "num_epochs": config.training.num_epochs,
            "batch_size": config.training.batch_size,
            "learning_rate": config.training.learning_rate,
            "num_train_trajectories": config.dataset.num_train_trajectories,
            "num_val_trajectories": config.dataset.num_val_trajectories,
            "component_names": system.component_names,
        },
        "train_history": history["train_history"],
        "val_history": history["val_history"],
        "test_metrics": test_metrics,
        "roa_metrics": roa_metrics,
    }

    save_metrics(final_metrics, Path(config.paths.output_dir), "final_metrics.json")

    logger.info("=" * 80)
    logger.info("TRAINING AND EVALUATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Checkpoints saved to: {config.paths.checkpoint_dir}")
    logger.info(f"Metrics saved to: {config.paths.output_dir}/final_metrics.json")


if __name__ == "__main__":
    main()
