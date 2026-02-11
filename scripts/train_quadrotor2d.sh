#!/bin/bash
# Train direct state predictor on Quadrotor 2D RL dataset
# Optimized hyperparameters for 6D state space
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"

python scripts/train.py \
    system=quadrotor2D_rl \
    model=direct \
    'model.architecture.hidden_dims=[256,256,256]' \
    training.num_epochs=2000 \
    training.batch_size=512 \
    training.learning_rate=1e-3 \
    training.weight_decay=1e-4 \
    training.early_stopping_patience=100 \
    dataset.num_train_trajectories=4400 \
    dataset.num_val_trajectories=1000
