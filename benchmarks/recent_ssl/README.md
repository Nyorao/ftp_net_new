# Recent semi-supervised baselines for SPIDER

This directory contains reproducible SPIDER adapters for two recent public-code baselines:

- M3HL, MICCAI 2025
- AdaMix-CT, Medical Image Analysis 2026

The adapters dynamically import the original model definitions from:

- `external_baselines/M3HL/code/networks/unet.py`
- `external_baselines/AdaMix/models/unet.py`

Run the commands from the project root in the Python environment described in the [project README](../../README.md). Replace `/path/to/spider/slice_png_order` with the location of the preprocessed dataset.

Clone the upstream repository for the adapter you want to run into the corresponding directory under `external_baselines/`.

| Baseline | Local directory | Upstream repository |
|---|---|---|
| M3HL | `external_baselines/M3HL` | [PHPJava666/M3HL](https://github.com/PHPJava666/M3HL) |
| AdaMix | `external_baselines/AdaMix` | [Senyh/AdaMix](https://github.com/Senyh/AdaMix) |
| CRKD | `external_baselines/CRKD` | [eeaesa/CRKD](https://github.com/eeaesa/CRKD) |
| FreMIM | `external_baselines/FreMIM` | [Rubics-Xuan/FreMIM](https://github.com/Rubics-Xuan/FreMIM) |
| XNet | `external_baselines/XNet` | [Yanfeng-Zhou/XNet](https://github.com/Yanfeng-Zhou/XNet) |
| beta-FFT | `external_baselines/beta-FFT` | [Xi-Mu-Yu/beta-FFT](https://github.com/Xi-Mu-Yu/beta-FFT) |

## Smoke test

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.recent_ssl.train_m3hl_spider \
  --data-root '/path/to/spider/slice_png_order' \
  --output-dir benchmark_runs/smoke_m3hl_seed42 \
  --epochs 1 --max-steps 2 --max-val-batches 8 \
  --num-workers 2 --device cuda
```

```bash
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.recent_ssl.train_adamix_ct_spider \
  --data-root '/path/to/spider/slice_png_order' \
  --output-dir benchmark_runs/smoke_adamix_ct_seed42 \
  --epochs 1 --max-steps 2 --max-val-batches 8 \
  --num-workers 2 --device cuda
```

## Full training

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.recent_ssl.train_m3hl_spider \
  --data-root '/path/to/spider/slice_png_order' \
  --output-dir benchmark_runs/m3hl_seed42 \
  --epochs 200 --eval-interval 10 --num-workers 2 --device cuda
```

```bash
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.recent_ssl.train_adamix_ct_spider \
  --data-root '/path/to/spider/slice_png_order' \
  --output-dir benchmark_runs/adamix_ct_seed42 \
  --epochs 200 --eval-interval 10 --num-workers 2 --device cuda
```

## Test evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.recent_ssl.evaluate_spider \
  --method m3hl --checkpoint benchmark_runs/m3hl_seed42/best.pth \
  --data-root '/path/to/spider/slice_png_order' \
  --split test --output-dir benchmark_runs/m3hl_seed42/test_eval --device cuda
```

For AdaMix-CT, change `--method` to `adamix-ct` and point `--checkpoint` to its `best.pth`.

The training scripts write JSONL logs and `best.pth`/`last.pth`. The evaluator writes slice metrics, reconstructed case volumes, and a JSON summary of the project-standard 3D metrics.
