#!/bin/bash
# Train direct state predictor on Quadrotor 3D LQR dataset (quaternion representation)
# Optimized hyperparameters for 13D state space with SO3
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"

python scripts/train.py \
    system=quadrotor3D_lqr \
    model=direct \
    'model.architecture.hidden_dims=[512,512,256]' \
    training.num_epochs=2000 \
    training.batch_size=512 \
    training.learning_rate=5e-4 \
    training.weight_decay=1e-4 \
    training.early_stopping_patience=100 \
    dataset.num_train_trajectories=6000 \
    dataset.num_val_trajectories=1500
