#!/usr/bin/env bash
# Cumulative ablation of configs/ftp_net_opt.yaml. One step per call:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_opt_ablation.sh s1_teacher [KEY VALUE ...]
# Extra KEY VALUE pairs are passed to --opts, e.g. "seed 43" or "root_path /data/x".
# Steps: s0_baseline sup_only s1_teacher s2_data s3_model s4_res320
# sup_only is s1 without any unlabeled loss: s1 must beat it to claim a semi-supervised gain.
# The teacher comes first: with the legacy CPS loss the stronger augmentation alone
# made a small stand-in network worse (thin discs never appeared, synthetic data).
# All steps are evaluated with eval_upsample: logits, so that the resampling fix is
# not credited to training. For the original score of s0, run
#   python scripts/compare_inference.py --config <config of s0> --split valid
# Compare steps on best_valid_dice (final_test_metrics.json), never on test, with >= 3 seeds.
# s4 changes resolution and amp together; add "amp True" to s3 to separate them.
set -euo pipefail
cd "$(dirname "$0")/.."
step="${1:?usage: run_opt_ablation.sh STEP [KEY VALUE ...]}"
shift

no_data=(label_grid legacy train_aug legacy)
# The teacher shares the frozen text encoder in eval mode, so freeze_text_eval belongs to this step.
no_teacher=(ssl_strategy legacy grad_clip 0.0 freeze_text_eval False)
no_model=(text_fusion legacy hires_head False)
case "$step" in
    s0_baseline) opts=("${no_data[@]}" "${no_teacher[@]}" "${no_model[@]}") ;;
    sup_only)    opts=("${no_data[@]}" "${no_model[@]}" unsup_weight 0.0) ;;
    s1_teacher)  opts=("${no_data[@]}" "${no_model[@]}") ;;
    s2_data)     opts=("${no_model[@]}") ;;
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
