#!/usr/bin/env bash
# Cumulative ablation of configs/ftp_net_opt.yaml. One step per call:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_opt_ablation.sh s1_data [KEY VALUE ...]
# Extra KEY VALUE pairs are passed to --opts, e.g. "seed 43" or "root_path /data/x".
# Steps: s0_baseline s1_data s2_teacher s3_model s4_res320
set -euo pipefail
cd "$(dirname "$0")/.."
step="${1:?usage: run_opt_ablation.sh STEP [KEY VALUE ...]}"
shift

no_data=(label_grid legacy train_aug legacy eval_upsample legacy)
no_teacher=(ssl_strategy legacy grad_clip 0.0)
no_model=(text_fusion legacy freeze_text_eval False hires_head False)
case "$step" in
    s0_baseline) opts=("${no_data[@]}" "${no_teacher[@]}" "${no_model[@]}") ;;
    s1_data)     opts=("${no_teacher[@]}" "${no_model[@]}") ;;
    s2_teacher)  opts=("${no_model[@]}") ;;
    s3_model)    opts=() ;;
    s4_res320)   opts=(image_size 320 amp True) ;;
    *) echo "unknown step: $step" >&2; exit 2 ;;
esac

seed=42
args=("$@")
for ((i = 0; i + 1 < ${#args[@]}; i += 2)); do
    if [ "${args[i]}" = seed ]; then seed="${args[i + 1]}"; fi
done
run_dir="save_models_opt/${step}_seed${seed}"
mkdir -p save_models_opt
mkdir "$run_dir"   # refuse to overwrite an existing experiment
git rev-parse HEAD >"$run_dir/commit.txt" 2>/dev/null || true
export PYTHONUNBUFFERED=1
python train.py --config configs/ftp_net_opt.yaml \
    --opts output_dir "$run_dir" "${opts[@]}" "$@" 2>&1 | tee "$run_dir/console.log"
