#!/usr/bin/env bash
set -euo pipefail
# Run from the project root regardless of the caller's working directory.
cd "$(dirname "$0")/.."
# Optional: CONDA_ACTIVATE=/path/to/anaconda3/bin/activate CONDA_ENV=/path/to/env
if [ -n "${CONDA_ACTIVATE:-}" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_ACTIVATE" "${CONDA_ENV:-}"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR=/tmp/ftpnet-matplotlib
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
run_dir=save_models_qwen3_8_flash
# Refuse to append a fresh training run to an existing experiment.
mkdir "$run_dir"
exec >"$run_dir/console.log" 2>&1
echo "$$" >"$run_dir/runner.pid"
trap 'echo "$?" >"$run_dir/exit.status"' EXIT
cp configs/ftp_net_qwen.yaml "$run_dir/config.yaml"
mkdir "$run_dir/source_snapshot"
cp trainer.py train.py dataset/dataset_frequency_text.py "$run_dir/source_snapshot/"
python -u train.py --config "$run_dir/config.yaml"
