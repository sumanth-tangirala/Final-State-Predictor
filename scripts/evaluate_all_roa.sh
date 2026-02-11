#!/bin/bash
# Evaluate ROA classification for all systems
#
# Usage:
#   ./scripts/evaluate_all_roa.sh <experiment_base_dir>
#
# This script finds the latest experiment for each system and evaluates it.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Default experiment base directory
EXPERIMENT_BASE=${1:-"/common/users/shared/pracsys/genMoPlan/nongen_final_state_pred_experiments"}

# System directories
SYSTEMS=("pendulum" "cartpole_pybullet" "quadrotor2d" "quadrotor3d")

echo "ROA Classification Evaluation"
echo "Experiment base: $EXPERIMENT_BASE"
echo ""

for system_dir in "${SYSTEMS[@]}"; do
    exp_path="$EXPERIMENT_BASE/$system_dir"

    if [ ! -d "$exp_path" ]; then
        echo "Skipping $system_dir: directory not found"
        continue
    fi

    # Find latest experiment
    latest_exp=$(ls -td "$exp_path"/*/ 2>/dev/null | head -1)

    if [ -z "$latest_exp" ]; then
        echo "Skipping $system_dir: no experiments found"
        continue
    fi

    echo "Evaluating: $latest_exp"
    python scripts/evaluate_roa.py "$latest_exp"
    echo ""
done

echo "All evaluations completed!"
