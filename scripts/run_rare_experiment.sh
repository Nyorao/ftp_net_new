#!/usr/bin/env bash
set -euo pipefail
# Run from the project root regardless of the caller's working directory.
cd "$(dirname "$0")/.."
# Optional: CONDA_ACTIVATE=/path/to/anaconda3/bin/activate CONDA_ENV=/path/to/env
if [ -n "${CONDA_ACTIVATE:-}" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_ACTIVATE" "${CONDA_ENV:-}"
fi
config_path=${1:?Pass a config path}
gpu_index=${2:?Pass a physical GPU index}
export CUDA_VISIBLE_DEVICES="$gpu_index"
export MPLCONFIGDIR=/tmp/ftpnet-matplotlib
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_dir=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["output_dir"])' "$config_path")
mkdir "$run_dir"
exec >"$run_dir/console.log" 2>&1
echo "$$" >"$run_dir/runner.pid"
trap 'echo "$?" >"$run_dir/exit.status"' EXIT
python - "$config_path" "$run_dir" "$gpu_index" <<'PY'
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
config, output, gpu = sys.argv[1:]
query = subprocess.check_output(['nvidia-smi', '-i', gpu,
    '--query-gpu=name,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
name, memory, utilization = [v.strip() for v in query.split(',')]
if 'A4000' not in name or int(memory) > 500 or int(utilization) > 5:
    raise RuntimeError(f'GPU {gpu} is not an idle A4000: {query}')
output = Path(output)
shutil.copyfile(config, output/'config.yaml')
shutil.copyfile('paper_review/rare_augmentation_experiments_20260923/split_manifest.json', output/'split_manifest.json')
source = output/'source_snapshot'
files = [Path(n) for n in ('train.py', 'trainer.py', 'config.py')]
for directory in ('dataset', 'model', 'utils'):
    files.extend(Path(directory).rglob('*.py'))
hashes = {}
for path in files:
    target = source/path
    target.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(path, target)
    hashes[str(path)] = hashlib.sha256(target.read_bytes()).hexdigest()
(output/'run_provenance.json').write_text(json.dumps(dict(gpu=int(gpu), gpu_name=name,
    initialization='normal pretrained encoders; no prior FTP checkpoint', source_sha256=hashes), indent=2))
PY
python -u "$run_dir/source_snapshot/train.py" --config "$run_dir/config.yaml"
python -u "$run_dir/source_snapshot/utils/png2mha_evaluate_order.py" --slice-path "$run_dir/test" --output-path "$run_dir/mha" >"$run_dir/mha_evaluation.log" 2>&1
