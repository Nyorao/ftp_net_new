#!/usr/bin/env python3
"""Reconstruct SpineSeg PNG predictions as NIfTI and evaluate them in 3-D.

This is the SpineSeg counterpart of ``png2mha_evaluate_order.py``.  SpineSeg
uses ``CaseXXX_ii_nn.png`` image/prediction names, ``mask_casexxx_ii_nn.png``
ground-truth slice names, and ``mask_caseXXX.nii.gz`` volume labels.  The
conversion therefore cannot safely reuse the MHA filename/orientation logic.

The script infers each case's in-plane transform and slice order by requiring
an exact match between the saved ground-truth PNG stack and the original
NIfTI label.  It then applies that transform to predictions and copies the
reference NIfTI spacing, origin, and direction before computing physical-space
Dice, HD95, Jaccard, and ASD.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# The current project environment ships the libstdc++ required by SciPy/MedPy.
# Re-exec once with that library path so IDE/no-argument runs do not need an
# additional shell prefix.
CONDA_LIBRARY_DIR = Path("/home/zhp/.conda/envs/myenv/lib")
library_paths = os.environ.get("LD_LIBRARY_PATH", "").split(":")
if CONDA_LIBRARY_DIR.is_dir() and str(CONDA_LIBRARY_DIR) not in library_paths:
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = ":".join(
        [str(CONDA_LIBRARY_DIR), *[path for path in library_paths if path]]
    )
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)

import numpy as np
import SimpleITK as sitk

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.recent_ssl.spineseg_evaluation import (
    evaluate_spineseg_nifti,
    reconstruct_spineseg_aligned,
)


DEFAULT_DATA_ROOT = Path("/data/zhp/dateset_spine copy/spineseg/slice_png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert ordered SpineSeg prediction PNGs to .nii.gz and evaluate 3-D metrics"
    )
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        required=True,
        help="Folder containing CaseXXX_<slice>_<count>_pred.png files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for reconstructed NIfTI files and metric reports",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--label-dir",
        type=Path,
        help="Original 3-D SpineSeg .nii.gz label directory (normally derived from data-root)",
    )
    parser.add_argument(
        "--label-png-dir",
        type=Path,
        help="Ground-truth PNG slices used only to infer exact orientation/order",
    )
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--num-classes", type=int, default=20)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting reconstructed NIfTI files in output-dir/nii",
    )
    return parser.parse_args()


def audit_spatial_metadata(
    prediction_dir: Path, reference_dir: Path
) -> dict[str, dict[str, object]]:
    """Fail if a reconstructed prediction does not preserve NIfTI geometry."""

    audit: dict[str, dict[str, object]] = {}
    references = sorted(reference_dir.glob("*.nii.gz"))
    for reference_path in references:
        prediction_path = prediction_dir / reference_path.name
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Missing reconstructed prediction: {prediction_path}")
        reference = sitk.ReadImage(str(reference_path))
        prediction = sitk.ReadImage(str(prediction_path))
        checks = {
            "size_equal": prediction.GetSize() == reference.GetSize(),
            "spacing_equal": bool(np.allclose(
                prediction.GetSpacing(), reference.GetSpacing(), rtol=0, atol=1e-6
            )),
            "origin_equal": bool(np.allclose(
                prediction.GetOrigin(), reference.GetOrigin(), rtol=0, atol=1e-6
            )),
            "direction_equal": bool(np.allclose(
                prediction.GetDirection(), reference.GetDirection(), rtol=0, atol=1e-6
            )),
        }
        if not all(checks.values()):
            raise ValueError(
                f"{reference_path.name}: reconstructed NIfTI geometry mismatch: {checks}"
            )
        audit[reference_path.name] = {
            **checks,
            "size": list(reference.GetSize()),
            "spacing_xyz": list(reference.GetSpacing()),
            "origin_xyz": list(reference.GetOrigin()),
            "direction": list(reference.GetDirection()),
        }
    return audit


def format_report(report: dict[str, object]) -> str:
    physical = report["physical_3d"]
    if not isinstance(physical, dict):
        raise TypeError("physical_3d report must be a dictionary")
    classes = physical["classes"]
    mean = physical["mean"]
    if not isinstance(classes, list) or not isinstance(mean, dict):
        raise TypeError("Malformed physical metric report")

    lines: list[str] = []
    for summary in classes:
        if not isinstance(summary, dict):
            continue
        lines.append(
            "Mean class {class_id} mean_dice {dice} mean_hd95 {hd95}  "
            "mean jc {jaccard}  mean ASD {asd}  "
            "missing_prediction_pairs {missing_prediction_pairs}  "
            "both_empty_pairs {both_empty_pairs}".format(**summary)
        )
    lines.append(
        "mean Dice:{dice}  mean HD95:{hd95}  mean jc:{jaccard}  mean ASD:{asd}".format(
            **mean
        )
    )
    return "\n".join(lines) + "\n"


def run_evaluation(
    slice_path: str | Path,
    output_path: str | Path,
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    split: str = "test",
    label_path: str | Path | None = None,
    label_png_path: str | Path | None = None,
    num_classes: int = 20,
    overwrite: bool = False,
) -> dict[str, object]:
    """Run reconstruction and evaluation without requiring command-line arguments."""

    prediction_dir = Path(slice_path)
    output_dir = Path(output_path)
    data_root = Path(data_root)
    if not prediction_dir.is_dir():
        raise FileNotFoundError(f"Prediction PNG directory not found: {prediction_dir}")
    if num_classes < 2:
        raise ValueError("num-classes must include background and at least one foreground class")

    reference_dir = (
        Path(label_path)
        if label_path is not None
        else data_root.parent / "nii" / split / "label"
    )
    label_png_dir = (
        Path(label_png_path)
        if label_png_path is not None
        else data_root / split / "label"
    )
    if not reference_dir.is_dir():
        raise FileNotFoundError(f"SpineSeg NIfTI label directory not found: {reference_dir}")
    if not label_png_dir.is_dir():
        raise FileNotFoundError(f"SpineSeg PNG label directory not found: {label_png_dir}")

    nii_dir = output_dir / "nii"
    output_dir.mkdir(parents=True, exist_ok=True)
    alignments = reconstruct_spineseg_aligned(
        prediction_dir,
        data_root,
        split,
        nii_dir,
        overwrite=overwrite,
        reference_dir=reference_dir,
        label_png_dir=label_png_dir,
    )
    metadata_audit = audit_spatial_metadata(nii_dir, reference_dir)
    physical = evaluate_spineseg_nifti(
        nii_dir, reference_dir, num_classes=num_classes
    )
    report: dict[str, object] = {
        "dataset": "SpineSeg",
        "split": split,
        "prediction_png_dir": str(prediction_dir.resolve()),
        "reference_nifti_dir": str(reference_dir.resolve()),
        "reconstructed_nifti_dir": str(nii_dir.resolve()),
        "prediction_png_count": len(list(prediction_dir.glob("*_pred.png"))),
        "case_count": physical["case_count"],
        "case_alignments": alignments,
        "spatial_metadata_audit": metadata_audit,
        "metric_policy": {
            "classes": f"1..{num_classes - 1}; background excluded",
            "aggregation": "case-pair metrics -> per-class mean -> foreground class macro mean",
            "surface_distance_units": "physical units from NIfTI spacing",
            "both_empty": "excluded for that case/class pair",
            "missing_prediction": "Dice/Jaccard=0; HD95/ASD unavailable and explicitly counted",
        },
        "physical_3d": physical,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    summary = format_report(report)
    summary_path = output_dir / "summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    print(summary, end="")
    print(f"report: {report_path}")
    print(f"reconstructed NIfTI: {nii_dir}")
    return report


def main() -> None:
    args = parse_args()
    run_evaluation(
        args.prediction_dir,
        args.output_dir,
        data_root=args.data_root,
        split=args.split,
        label_path=args.label_dir,
        label_png_path=args.label_png_dir,
        num_classes=args.num_classes,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # 传入参数时仍支持完整命令行模式，例如 --prediction-dir ...。
        main()
    else:
        # ================================================================
        # 无参数直接运行区：通常每次只需要修改 slice_path 和 output_path。
        # ================================================================

        # 1. 原始 3D 标签路径（里面应为 mask_caseXXX.nii.gz）。
        label_path = "/data/zhp/dateset_spine copy/spineseg/nii/test/label"

        # 2. 与原始 NIfTI 对应的真值 PNG；仅用于自动确认方向和切片顺序。
        label_png_path = "/data/zhp/dateset_spine copy/spineseg/slice_png/test/label"

        # 3. 网络输出的 2D 预测 PNG 路径。
        slice_path = (
            "/home/zhp/ftp_net_new/external_baselines/CRKD/outputs/crkd_spineseg_40%_seed42/test_eval/png"
        )

        # 4. 重建 NIfTI、report.json 和 summary.txt 的保存路径。
        output_path = (
            "/home/zhp/ftp_net_new/external_baselines/CRKD/outputs/crkd_spineseg_40%_seed42/test_eval"
        )

        run_evaluation(
            slice_path,
            output_path,
            data_root="/data/zhp/dateset_spine copy/spineseg/slice_png",
            split="test",
            label_path=label_path,
            label_png_path=label_png_path,
            num_classes=20,
            # 与旧脚本相同，直接运行时允许覆盖该输出目录中的重组结果。
            overwrite=True,
        )
