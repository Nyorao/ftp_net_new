"""Audit AdaMix-CT validation/test volumes with the same protocol as CRKD.

Original experiment outputs and the completed CRKD audit remain unchanged.
Shared audit primitives perform GT round trips, geometry validation, MedPy
cross-checks, and both legacy and physical-space metric aggregation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from importlib.metadata import version
import importlib.util
import json
import multiprocessing
from pathlib import Path
import platform
from zoneinfo import ZoneInfo

import torch
import SimpleITK as sitk

from benchmarks.recent_ssl import audit_crkd_3d as shared
from benchmarks.recent_ssl.common import slice_dataset_class


class LogitsOnly(torch.nn.Module):
    """Expose AdaMix's segmentation head to the shared inference routine."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images)["out"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    started = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    upstream = shared.ROOT / "external_baselines/AdaMix/models/unet.py"
    spec = importlib.util.spec_from_file_location("adamix_audit_model", upstream)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runs = sorted((shared.ROOT / "external_baselines/AdaMix/outputs").glob("*/run_config.json"))
    if len(runs) != 4:
        raise ValueError(f"Expected four completed AdaMix-CT experiments, found {len(runs)}")
    sources = [
        Path(__file__), Path(shared.__file__), upstream, shared.REFERENCE_SCRIPT,
        shared.ROOT / "benchmarks/recent_ssl/train_adamix_ct_spider.py",
        shared.ROOT / "benchmarks/recent_ssl/common.py",
        shared.ROOT / "benchmarks/recent_ssl/aligned_reconstruction.py",
        shared.ROOT / "benchmarks/recent_ssl/spineseg_evaluation.py",
        shared.ROOT / "evaluation3d/naming.py", shared.ROOT / "evaluation3d/pipeline.py",
    ]
    manifest = {
        "method": "AdaMix-CT", "started_at": started,
        "python": platform.python_version(), "device": "cpu", "workers": args.workers,
        "package_versions": {name: version(name) for name in ("torch", "numpy", "scipy", "MedPy", "SimpleITK", "Pillow")},
        "command": f"LD_LIBRARY_PATH=/home/zhp/.conda/envs/myenv/lib OMP_NUM_THREADS={args.threads} MKL_NUM_THREADS={args.threads} /home/zhp/.conda/envs/myenv/bin/python -m benchmarks.recent_ssl.audit_adamix_3d --output-dir {output_dir} --workers {args.workers} --threads {args.threads}",
        "sources": shared.file_manifest(sources),
        "original_experiment_records": shared.file_manifest([
            path for config_path in runs
            for path in (config_path, config_path.parent / "metrics.jsonl", config_path.parent / "test_eval/report.json")
        ]),
        "checkpoint_selection": "student1 best.pth selected by validation resized class-macro Dice, matching the training and original evaluation entry points",
    }
    shared.write_json(output_dir / "manifest.json", manifest)
    legacy_source = shared.REFERENCE_SCRIPT.read_text()
    report = {"method": "AdaMix-CT", "started_at": started, "split_audits": {}, "results": []}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        for config_path in runs:
            run_dir = config_path.parent
            config = json.loads(config_path.read_text())
            dataset_name = config.get("dataset", "spider")
            root = Path(config["args"]["data_root"])
            if dataset_name not in report["split_audits"]:
                report["split_audits"][dataset_name] = shared.split_audit(root, dataset_name)
            checkpoint_path = run_dir / "best.pth"
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            checkpoint_info = {key: checkpoint[key] for key in ("epoch", "step", "best_dice")}
            checkpoint_info.update({"path": str(checkpoint_path), "sha256": shared.sha256(checkpoint_path)})
            training_rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
            best_row = max((row for row in training_rows if "val_mean_dice" in row), key=lambda row: row["val_mean_dice"])
            if abs(best_row["val_mean_dice"] - checkpoint["best_dice"]) > 1e-12 or best_row["epoch"] != checkpoint["epoch"]:
                raise ValueError(f"Checkpoint/training-log best selection mismatch: {run_dir}")
            base_model = module.UNetorg(in_channels=1, num_classes=20).eval()
            base_model.load_state_dict(checkpoint["model"], strict=True)
            model = LogitsOnly(base_model).eval()
            del checkpoint
            train_count = report["split_audits"][dataset_name]["splits"]["train"]["slice_count"]
            label_count = config["args"]["label_count"]
            label_percent = 20 if label_count / train_count < 0.3 else 40
            for split in ("valid", "test"):
                shared.log(f"START {run_dir.name}/{split}")
                split_dir = output_dir / run_dir.name / split
                split_dir.mkdir(parents=True, exist_ok=False)
                dataset = slice_dataset_class(dataset_name)(root, split, config["args"]["image_size"])
                fresh_dir = split_dir / "fresh_png"
                original_png_dir = run_dir / "test_eval/png" if split == "test" else None
                inference = shared.infer(model, dataset, fresh_dir, original_png_dir)
                png_dir = original_png_dir if split == "test" else fresh_dir
                volumes_dir = split_dir / ("mha" if dataset_name == "spider" else "nii")
                reconstruction = shared.reconstruct_split(png_dir, root, dataset_name, split, volumes_dir)
                shared.log(f"RECONSTRUCTED {run_dir.name}/{split}: {len(reconstruction)} cases; GT round trips exact")
                futures = [executor.submit(shared.case_metrics, (case["case"], case["prediction"], case["reference"], legacy_source)) for case in reconstruction]
                rows, checks = [], []
                for index, future in enumerate(as_completed(futures), 1):
                    case_rows, case_checks = future.result()
                    rows.extend(case_rows)
                    checks.extend(case_checks)
                    shared.log(f"METRICS {run_dir.name}/{split}: {index}/{len(futures)}, {case_rows[0]['case']}")
                rows.sort(key=lambda row: (row["case"], row["class_id"]))
                summary, classes, cases = shared.aggregate(rows)
                result = {
                    "method": "AdaMix-CT", "run": run_dir.name, "dataset": dataset_name,
                    "nominal_label_percent": label_percent, "labeled_slice_count": label_count,
                    "actual_labeled_slice_percent": 100 * label_count / train_count,
                    "split": split, "case_count": len(reconstruction), "slice_count": len(dataset),
                    "checkpoint": checkpoint_info, "training_best_row": best_row,
                    "inference": inference, "metric_input_png_dir": str(png_dir),
                    "summary": summary, "reconstruction": reconstruction, "metric_reference_checks": checks,
                }
                if split == "valid":
                    result["validation_2d_dice_delta"] = inference["resized_class_macro_dice"] - checkpoint_info["best_dice"]
                else:
                    original = json.loads((run_dir / "test_eval/report.json").read_text())
                    old_mean = original["physical_3d"]["mean"]
                    current_mean = summary["current_class_macro_mm"]
                    differences = {name: current_mean[name] - old_mean[name] for name in shared.METRICS}
                    result["original_report_comparison"] = {
                        "old_mean": old_mean, "new_mean": current_mean,
                        "differences": differences, "max_absolute_error": max(abs(value) for value in differences.values()),
                    }
                shared.write_csv(split_dir / "per_case_class.csv", rows)
                shared.write_csv(split_dir / "per_class.csv", classes)
                shared.write_csv(split_dir / "per_case.csv", cases)
                shared.write_json(split_dir / "report.json", result)
                inputs = list(png_dir.glob("*_pred.png")) + list((root / split / "image").glob("*.png")) + list((root / split / "label").glob("*.png")) + shared.reference_paths(root, dataset_name, split)
                shared.write_json(split_dir / "inputs_sha256.json", shared.file_manifest(inputs))
                report["results"].append(result)
                shared.write_json(output_dir / "progress.json", report)
                shared.log(f"DONE {run_dir.name}/{split}: legacy={summary['legacy_case_macro_voxel']}; physical={summary['current_class_macro_mm']}")
    report["finished_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    shared.write_json(output_dir / "report.json", report)
    flat = []
    for result in report["results"]:
        for protocol in ("legacy_case_macro_voxel", "legacy_case_macro_mm", "legacy_class_macro_voxel", "current_class_macro_mm"):
            flat.append({"run": result["run"], "dataset": result["dataset"], "label_percent": result["nominal_label_percent"], "split": result["split"], "case_count": result["case_count"], "slice_count": result["slice_count"], "protocol": protocol, **result["summary"][protocol]})
    shared.write_csv(output_dir / "summary.csv", flat)
    shared.make_markdown(report, output_dir)
    markdown_path = output_dir / "report.md"
    markdown_path.write_text(markdown_path.read_text().replace("CRKD", "AdaMix-CT"), encoding="utf-8")
    shared.log(f"ALL DONE: {markdown_path}")


if __name__ == "__main__":
    main()
