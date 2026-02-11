#!/bin/bash
# Train direct state predictor on all systems with optimized hyperparameters
#
# Usage:
#   ./scripts/train_all_direct.sh              # Run all systems sequentially
#   ./scripts/train_all_direct.sh pendulum     # Run only pendulum
#   ./scripts/train_all_direct.sh quadrotor3d  # Run only quadrotor3d
#
# Systems: pendulum_lqr_50k, cartpole_pybullet, quadrotor2D_rl, quadrotor3D_lqr

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Check if specific system requested
if [ $# -gt 0 ]; then
    REQUESTED=$1
    case $REQUESTED in
        pendulum|pendulum_lqr_50k)
            ./scripts/train_pendulum.sh
            ;;
        cartpole|cartpole_pybullet)
            ./scripts/train_cartpole.sh
            ;;
        quadrotor2d|quadrotor2D_rl|quad2d)
            ./scripts/train_quadrotor2d.sh
            ;;
        quadrotor3d|quadrotor3D_lqr|quad3d)
            ./scripts/train_quadrotor3d.sh
            ;;
        all)
            ./scripts/train_pendulum.sh
            ./scripts/train_cartpole.sh
            ./scripts/train_quadrotor2d.sh
            ./scripts/train_quadrotor3d.sh
            ;;
        *)
            echo "Unknown system: $REQUESTED"
            echo "Available: pendulum, cartpole, quadrotor2d, quadrotor3d, all"
            exit 1
            ;;
    esac
else
    # Train all systems by default
    echo "Training all systems with direct state predictor..."
    echo ""

    ./scripts/train_pendulum.sh
    ./scripts/train_cartpole.sh
    ./scripts/train_quadrotor2d.sh
    ./scripts/train_quadrotor3d.sh

    echo "============================================================"
    echo "All training completed!"
    echo "============================================================"
fi
