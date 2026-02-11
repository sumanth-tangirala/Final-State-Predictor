#!/bin/bash
# Train direct state predictor on Pendulum LQR 50k dataset
# Optimized hyperparameters for 2D state space
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"

python scripts/train.py \
    system=pendulum_lqr_50k \
    model=direct \
    'model.architecture.hidden_dims=[128,128]' \
    training.num_epochs=1000 \
    training.batch_size=256 \
    training.learning_rate=1e-3 \
    training.weight_decay=1e-4 \
    training.early_stopping_patience=50 \
    dataset.num_train_trajectories=1000 \
    dataset.num_val_trajectories=500
