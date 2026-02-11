"""Trainer for endpoint prediction models."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Optional
import logging
from tqdm import tqdm

from final_state_prediction.systems.base import System
from final_state_prediction.models import DirectStatePredictor, TangentSpacePredictor
from final_state_prediction.classification import StateClassifier, ROAEvaluator

logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer for endpoint prediction models.

    Handles:
    - Training loop with gradient clipping
    - Validation evaluation
    - Test evaluation (final state regression)
    - ROA evaluation (classification)
    - Checkpointing and logging
    """

    def __init__(
        self,
        model: nn.Module,
        system: System,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        config = None,
        device: str = "cuda",
        checkpoint_dir: Optional[Path] = None,
    ):
        """
        Initialize trainer.

        Args:
            model: Model to train
            system: System instance for loss computation
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader (for regression evaluation)
            config: Training configuration
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.system = system
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

        # Create checkpoint directory
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Tracking
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.train_history = []
        self.val_history = []
        self.epochs_without_improvement = 0

        # Check if model uses tangent space (needs x_t_raw)
        self.is_tangent_model = isinstance(model, TangentSpacePredictor)

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            metrics: Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch} [Train]")

        for batch in pbar:
            x_t_enc, x_t_raw, x_T = batch
            x_t_enc = x_t_enc.to(self.device)
            x_t_raw = x_t_raw.to(self.device)
            x_T = x_T.to(self.device)

            # Forward pass
            if self.is_tangent_model:
                y_pred = self.model(x_t_enc, x_t_raw)
            else:
                y_pred = self.model(x_t_enc)

            # Compute loss
            loss = self.system.compute_loss(y_pred, x_T)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )

            self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({"loss": loss.item()})

        avg_loss = total_loss / num_batches

        return {"train_loss": avg_loss}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate model.

        Returns:
            metrics: Dictionary of validation metrics including unnormalized MAE as val_loss
        """
        self.model.eval()

        # For per-component errors
        all_y_pred = []
        all_y_true = []

        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch} [Val]")

        for batch in pbar:
            x_t_enc, x_t_raw, x_T = batch
            x_t_enc = x_t_enc.to(self.device)
            x_t_raw = x_t_raw.to(self.device)
            x_T = x_T.to(self.device)

            # Forward pass
            if self.is_tangent_model:
                y_pred = self.model(x_t_enc, x_t_raw)
            else:
                y_pred = self.model(x_t_enc)

            # Store for per-component errors
            all_y_pred.append(y_pred.cpu())
            all_y_true.append(x_T.cpu())

        # Compute per-component errors
        all_y_pred = torch.cat(all_y_pred, dim=0)
        all_y_true = torch.cat(all_y_true, dim=0)

        mse_per_component, mae_per_component = self.system.compute_per_component_errors(
            all_y_pred, all_y_true
        )

        # val_loss is unnormalized MAE (sum of MAE over all components)
        val_loss = mae_per_component.sum().item()

        metrics = {
            "val_loss": val_loss,
            "val_mse_per_component": mse_per_component.tolist(),
            "val_mae_per_component": mae_per_component.tolist(),
        }

        return metrics

    @torch.no_grad()
    def evaluate_test(self) -> Dict[str, float]:
        """
        Evaluate on test set (final state regression).

        Returns:
            metrics: Dictionary of test metrics
        """
        if self.test_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        all_y_pred = []
        all_y_true = []

        pbar = tqdm(self.test_loader, desc="Test Evaluation")

        for batch in pbar:
            x_t_enc, x_t_raw, x_T = batch
            x_t_enc = x_t_enc.to(self.device)
            x_t_raw = x_t_raw.to(self.device)
            x_T = x_T.to(self.device)

            # Forward pass
            if self.is_tangent_model:
                y_pred = self.model(x_t_enc, x_t_raw)
            else:
                y_pred = self.model(x_t_enc)

            # Compute loss
            loss = self.system.compute_loss(y_pred, x_T)

            total_loss += loss.item()
            num_batches += 1

            all_y_pred.append(y_pred.cpu())
            all_y_true.append(x_T.cpu())

        # Compute metrics
        avg_loss = total_loss / num_batches

        all_y_pred = torch.cat(all_y_pred, dim=0)
        all_y_true = torch.cat(all_y_true, dim=0)

        mse_per_component, mae_per_component = self.system.compute_per_component_errors(
            all_y_pred, all_y_true
        )

        metrics = {
            "test_loss": avg_loss,
            "test_mse_per_component": mse_per_component.tolist(),
            "test_mae_per_component": mae_per_component.tolist(),
            "test_overall_mse": mse_per_component.sum().item(),
            "test_overall_mae": mae_per_component.mean().item(),
        }

        return metrics

    @torch.no_grad()
    def evaluate_roa(self, roa_evaluator: ROAEvaluator) -> Dict[str, float]:
        """
        Evaluate on ROA labels (classification).

        Args:
            roa_evaluator: ROAEvaluator instance

        Returns:
            metrics: Dictionary of ROA classification metrics
        """
        metrics = roa_evaluator.evaluate(batch_size=10000)

        return metrics

    def save_checkpoint(self, filename: str = "checkpoint.pt"):
        """Save checkpoint."""
        if self.checkpoint_dir is None:
            return

        checkpoint_path = self.checkpoint_dir / filename

        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "train_history": self.train_history,
            "val_history": self.val_history,
        }

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, filename: str = "checkpoint.pt"):
        """Load checkpoint."""
        if self.checkpoint_dir is None:
            raise ValueError("No checkpoint directory specified")

        checkpoint_path = self.checkpoint_dir / filename

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.train_history = checkpoint["train_history"]
        self.val_history = checkpoint["val_history"]

        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    def train(
        self,
        num_epochs: int,
        eval_every: int = 5,
        save_every: int = 10,
        roa_evaluator: Optional[ROAEvaluator] = None,
        early_stopping_patience: int = 0,
    ) -> Dict[str, list]:
        """
        Full training loop.

        Args:
            num_epochs: Number of epochs to train
            eval_every: Evaluate every N epochs
            save_every: Save checkpoint every N epochs
            roa_evaluator: Optional ROAEvaluator for classification evaluation
            early_stopping_patience: Stop if no improvement for N evaluations (0 = disabled)

        Returns:
            history: Training and validation history
        """
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model: {self.model.__class__.__name__}")
        logger.info(f"Train batches: {len(self.train_loader)}")
        logger.info(f"Val batches: {len(self.val_loader)}")
        if early_stopping_patience > 0:
            logger.info(f"Early stopping patience: {early_stopping_patience} evaluations")

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            self.train_history.append(train_metrics)

            logger.info(
                f"Epoch {epoch}: train_loss={train_metrics['train_loss']:.6f}"
            )

            # Validate
            if (epoch + 1) % eval_every == 0 or epoch == num_epochs - 1:
                val_metrics = self.validate()
                self.val_history.append(val_metrics)

                # Log validation loss
                logger.info(f"Epoch {epoch}: val_loss={val_metrics['val_loss']:.4f}")

                # Log component-wise MAE on separate line
                mae_components = val_metrics['val_mae_per_component']
                component_names = self.system.component_names
                mae_parts = [f"{name}: {v:.4f}" for name, v in zip(component_names, mae_components)]
                logger.info(f"  MAE by component: {' | '.join(mae_parts)}")

                # Test evaluation
                if self.test_loader is not None:
                    test_metrics = self.evaluate_test()
                    logger.info(
                        f"Epoch {epoch}: test_loss={test_metrics['test_loss']:.6f}, "
                        f"test_mse={test_metrics['test_overall_mse']:.6f}"
                    )

                # ROA evaluation
                if roa_evaluator is not None:
                    roa_metrics = self.evaluate_roa(roa_evaluator)
                    logger.info(
                        f"Epoch {epoch}: ROA accuracy={roa_metrics['roa_accuracy']:.4f}, "
                        f"F1={roa_metrics['roa_f1']:.4f}"
                    )

                # Save best model
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    self.epochs_without_improvement = 0
                    self.save_checkpoint("best_model.pt")
                    logger.info(f"New best model saved (val_loss={self.best_val_loss:.6f})")
                else:
                    self.epochs_without_improvement += 1
                    logger.info(f"No improvement for {self.epochs_without_improvement} evaluation(s)")

                # Early stopping check
                if early_stopping_patience > 0 and self.epochs_without_improvement >= early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                    logger.info(f"Best val_loss: {self.best_val_loss:.6f}")
                    break

            # Save checkpoint periodically
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch}.pt")

        # Save final checkpoint
        self.save_checkpoint("final_model.pt")

        logger.info("Training completed")

        return {
            "train_history": self.train_history,
            "val_history": self.val_history,
        }
