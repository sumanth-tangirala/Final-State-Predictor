#!/bin/bash
# Train direct state predictor on CartPole PyBullet dataset
# Optimized hyperparameters for 4D state space
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"

python scripts/train.py \
    system=cartpole_pybullet \
    model=direct \
    'model.architecture.hidden_dims=[256,256]' \
    training.num_epochs=2000 \
    training.batch_size=256 \
    training.learning_rate=1e-3 \
    training.weight_decay=1e-4 \
    training.early_stopping_patience=100 \
    dataset.num_train_trajectories=1000 \
    dataset.num_val_trajectories=500
