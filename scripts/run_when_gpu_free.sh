#!/usr/bin/env bash
# Wait for an idle GPU, then run ablation steps one after another on it.
#   nohup bash scripts/run_when_gpu_free.sh [--smoke] STEP [STEP ...] > queue.log 2>&1 &
#   (steps: see scripts/run_opt_ablation.sh; SEED=43 changes the seed)
# --smoke runs a 2-epoch test of the first step beforehand and stops if it fails.
# A GPU is idle when it uses < MAX_USED_MB (default 500) in 3 checks, POLL (default 60) s apart.
# GPUS="0 2" limits the search to these GPUs. Stops at the first failing step.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # same numbering as nvidia-smi
poll="${POLL:-60}"
max_used="${MAX_USED_MB:-500}"
smoke=0
if [ "${1:-}" = --smoke ]; then smoke=1; shift; fi
[ $# -gt 0 ] || { sed -n '2,9p' "$0"; exit 2; }

wait_for_gpu() {
    local -A idle=()
    local id used
    while true; do
        while IFS=', ' read -r id used; do
            if [ -n "${GPUS:-}" ] && [[ " $GPUS " != *" $id "* ]]; then continue; fi
            if [ "$used" -lt "$max_used" ]; then idle[$id]=$(( ${idle[$id]:-0} + 1 )); else idle[$id]=0; fi
            if [ "${idle[$id]}" -ge 3 ]; then gpu="$id"; return; fi
        done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
        sleep "$poll"
    done
}

run() {
    echo "[$(date '+%F %T')] waiting for a GPU: $*"
    wait_for_gpu
    echo "[$(date '+%F %T')] GPU $gpu: $*"
    CUDA_VISIBLE_DEVICES="$gpu" bash scripts/run_opt_ablation.sh "$@"
}

if [ "$smoke" = 1 ]; then
    run "$1" seed "9$(date +%m%d%H%M)" max_epochs 2 eval_interval 1
fi
for step in "$@"; do
    run "$step" seed "${SEED:-42}"
done
echo "[$(date '+%F %T')] all steps finished"
