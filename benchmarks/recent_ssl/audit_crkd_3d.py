"""Reconstruct and independently audit all local CRKD validation/test results.

Run from the project root with the myenv interpreter. Original experiment
outputs are read-only. The reference script's case averaging/voxel distances
and the existing reports' class averaging/mm distances are both retained.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import platform
import re
import time
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image
import SimpleITK as sitk
from medpy import metric
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
import torch

from benchmarks.recent_ssl.aligned_reconstruction import infer_case_alignment, TRANSFORMS
from benchmarks.recent_ssl.common import slice_dataset_class
from benchmarks.recent_ssl.spineseg_evaluation import infer_spineseg_alignment
from evaluation3d.naming import collect_prediction_slices
from evaluation3d.pipeline import find_slice_axis


ROOT = Path(__file__).resolve().parents[2]
METRICS = ("dice", "hd95", "jaccard", "asd")
REFERENCE_SCRIPT = Path("/home/zhp/ftp_net/utils/png2mha_evaluate_order.py")


def log(message):
    print(f"[{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')}] {message}", flush=True)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_manifest(paths):
    return [{"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(paths)]


def finite_mean(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return sum(values) / len(values) if values else None


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def case_name(path, dataset):
    return path.stem if dataset == "spider" else "Case" + path.name.lower()[len("mask_case"):-len(".nii.gz")]


def reference_paths(root, dataset, split):
    return sorted((root.parent / ("mha" if dataset == "spider" else "nii") / split / "label").glob("*.mha" if dataset == "spider" else "*.nii.gz"))


def split_audit(root, dataset):
    sets, detail = {}, {}
    pattern = re.compile(r"^(.+)_(\d+)_(\d+)\.png$")
    for split in ("train", "valid", "test"):
        paths = sorted((root / split / "image").glob("*.png"))
        cases = set()
        for path in paths:
            match = pattern.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Unrecognized input slice: {path}")
            cases.add(match[1])
        reference_cases = {case_name(path, dataset) for path in reference_paths(root, dataset, split)}
        if cases != reference_cases:
            raise ValueError(f"Input/reference case mismatch: {dataset}/{split}")
        sets[split] = cases
        detail[split] = {"case_count": len(cases), "slice_count": len(paths), "cases": sorted(cases)}
    overlaps = {f"{a}/{b}": sorted(sets[a] & sets[b]) for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))}
    if any(overlaps.values()):
        raise ValueError(f"Overlapping case IDs in {dataset}: {overlaps}")
    return {"splits": detail, "case_id_overlaps": overlaps}


def geometry_equal(a, b):
    return a.GetSize() == b.GetSize() and all(np.allclose(getattr(a, field)(), getattr(b, field)(), rtol=0, atol=1e-6) for field in ("GetSpacing", "GetOrigin", "GetDirection"))


def reconstruct_split(prediction_dir, root, dataset, split, output_dir):
    grouped = collect_prediction_slices(prediction_dir)
    references = reference_paths(root, dataset, split)
    if set(grouped) != {case_name(path, dataset) for path in references}:
        raise ValueError("Prediction/reference case sets differ")
    output_dir.mkdir(parents=True, exist_ok=False)
    audits = []
    old_volume_dir = prediction_dir.parent / ("mha" if dataset == "spider" else "nii") if prediction_dir.parent != output_dir.parent else None
    for path in references:
        case = case_name(path, dataset)
        reference_image = sitk.ReadImage(str(path))
        reference = sitk.GetArrayFromImage(reference_image)
        if not np.isin(reference, np.arange(20)).all():
            raise ValueError(f"Invalid reference labels: {path}")
        axis = find_slice_axis(reference.shape)
        count = reference.shape[axis]
        items = grouped[case]
        if len(items) != count:
            raise ValueError(f"Wrong slice count: {case}")
        label_dir = root / split / "label"
        alignment_function = infer_case_alignment if dataset == "spider" else infer_spineseg_alignment
        transform_name, reverse = alignment_function(case, count, label_dir, reference, axis)
        transform = TRANSFORMS[transform_name]
        prediction = np.zeros(reference.shape, dtype=np.uint8)
        gt_roundtrip = np.zeros_like(reference)
        for output_index in range(count):
            source_index = count - 1 - output_index if reverse else output_index
            item = items[source_index]
            plane = np.asarray(Image.open(item.path))
            if plane.ndim != 2 or not np.isin(plane, np.arange(20)).all():
                raise ValueError(f"Invalid prediction labels: {item.path}")
            selector = [slice(None)] * 3
            selector[axis] = output_index
            selector = tuple(selector)
            if transform(plane).shape != reference[selector].shape:
                raise ValueError(f"Prediction plane shape mismatch: {item.path}")
            prediction[selector] = transform(plane)
            # Read the PNG GT again and explicitly materialize its round trip.
            label_name = item.path.name.replace("_pred.png", ".png")
            if dataset == "spineseg":
                label_name = "mask_" + label_name.lower()
            label_path = label_dir / label_name
            gt_roundtrip[selector] = transform(np.asarray(Image.open(label_path)))
        mismatches = int(np.count_nonzero(gt_roundtrip != reference))
        if mismatches:
            raise ValueError(f"GT round-trip mismatch: {case}: {mismatches}")
        output_path = output_dir / path.name
        image = sitk.GetImageFromArray(prediction)
        image.CopyInformation(reference_image)
        sitk.WriteImage(image, str(output_path), True)
        saved = sitk.ReadImage(str(output_path))
        if not geometry_equal(saved, reference_image) or not np.array_equal(sitk.GetArrayFromImage(saved), prediction):
            raise ValueError(f"Reconstructed image read-back mismatch: {case}")
        original_path = old_volume_dir / path.name if old_volume_dir is not None else None
        old_comparison = None
        if original_path is not None and original_path.is_file():
            original = sitk.ReadImage(str(original_path))
            original_array = sitk.GetArrayFromImage(original)
            old_comparison = {
                "geometry_equal": geometry_equal(original, reference_image),
                "differing_voxels": int(np.count_nonzero(original_array != prediction)) if original_array.shape == prediction.shape else None,
            }
        one, three = np.where(reference == 1)[0], np.where(reference == 3)[0]
        old_flip = bool(one.mean() > three.mean()) if one.size and three.size else None
        audits.append({
            "case": case, "reference": str(path), "prediction": str(output_path),
            "slice_count": count, "shape_zyx": list(reference.shape), "spacing_xyz": list(reference_image.GetSpacing()),
            "transform": transform_name, "reverse_slice_order": reverse, "axis": axis,
            "gt_roundtrip_differing_voxels": mismatches, "geometry_readback_passed": True,
            "original_reconstructed_volume": old_comparison,
            "lexicographic_order_matches_numeric": [item.path.name for item in items] == sorted(item.path.name for item in items),
            "old_script_direct_png_transform_matches": old_flip is not None and transform_name == ("flip_ud" if old_flip else "identity") and not reverse,
        })
    return audits


def surface_metrics(prediction, reference, spacing):
    # Same surface definition, directed ASD, and bidirectional HD95 as MedPy.
    footprint = generate_binary_structure(3, 1)
    prediction_surface = prediction ^ binary_erosion(prediction, structure=footprint, iterations=1)
    reference_surface = reference ^ binary_erosion(reference, structure=footprint, iterations=1)
    forward = distance_transform_edt(~reference_surface, sampling=spacing)[prediction_surface]
    backward = distance_transform_edt(~prediction_surface, sampling=spacing)[reference_surface]
    return float(np.percentile(np.concatenate((forward, backward)), 95)), float(forward.mean())


def case_metrics(task):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    case, prediction_path, reference_path, legacy_source = task
    prediction = sitk.GetArrayFromImage(sitk.ReadImage(prediction_path))
    reference_image = sitk.ReadImage(reference_path)
    reference = sitk.GetArrayFromImage(reference_image)
    spacing = tuple(reversed(reference_image.GetSpacing()))
    rows, checks = [], []
    legacy_function = None
    for class_id in range(1, 20):
        pred, gt = prediction == class_id, reference == class_id
        pn, gn = int(pred.sum()), int(gt.sum())
        row = {"case": case, "class_id": class_id, "gt_voxels": gn, "pred_voxels": pn,
               "status": "ok" if pn and gn else "false_positive" if pn else "missing_prediction" if gn else "both_empty"}
        intersection = int(np.count_nonzero(pred & gt))
        row.update({"dice": 2 * intersection / (pn + gn) if pn + gn else None,
                    "jaccard": intersection / (pn + gn - intersection) if pn + gn else None,
                    "hd95_voxel": None, "asd_voxel": None, "hd95_mm": None, "asd_mm": None})
        if pn and gn:
            coords = np.nonzero(pred | gt)
            crop = tuple(slice(max(0, int(c.min()) - 1), min(n, int(c.max()) + 2)) for c, n in zip(coords, pred.shape))
            cp, cg = pred[crop], gt[crop]
            row["hd95_voxel"], row["asd_voxel"] = surface_metrics(cp, cg, None)
            row["hd95_mm"], row["asd_mm"] = surface_metrics(cp, cg, spacing)
            # A real class/case per volume is independently checked against
            # both the supplied reference function and public MedPy routines.
            if not checks:
                if legacy_function is None:
                    tree = ast.parse(legacy_source)
                    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "calculate_metric_percase")
                    namespace = {"np": np, "metric": metric}
                    exec(compile(ast.Module(body=[function], type_ignores=[]), str(REFERENCE_SCRIPT), "exec"), namespace)
                    legacy_function = namespace["calculate_metric_percase"]
                expected = legacy_function(cp.copy(), cg.copy())
                actual = tuple(row[key] for key in ("dice", "hd95_voxel", "jaccard", "asd_voxel"))
                mm = (metric.binary.hd95(cp, cg, voxelspacing=spacing), metric.binary.asd(cp, cg, voxelspacing=spacing))
                difference = max(abs(a - b) for a, b in zip(actual + (row["hd95_mm"], row["asd_mm"]), expected + mm))
                if difference > 1e-10:
                    raise ValueError(f"Metric implementation mismatch: {case}/{class_id}: {difference}")
                # Also check the shared bounding-box acceleration against the
                # full 3D masks, including anisotropic physical spacing.
                full_voxel = (metric.binary.hd95(pred, gt), metric.binary.asd(pred, gt))
                full_mm = (metric.binary.hd95(pred, gt, voxelspacing=spacing), metric.binary.asd(pred, gt, voxelspacing=spacing))
                crop_difference = max(abs(a - b) for a, b in zip((row["hd95_voxel"], row["asd_voxel"], row["hd95_mm"], row["asd_mm"]), full_voxel + full_mm))
                if crop_difference > 1e-10:
                    raise ValueError(f"Distance crop mismatch: {case}: {crop_difference}")
                checks.append({"case": case, "class_id": class_id, "reference_function_max_error": difference, "full_volume_vs_crop_max_error": crop_difference})
        rows.append(row)
    return rows, checks


def summarize(rows, unit, legacy):
    selected = [row for row in rows if row["gt_voxels"] > 0] if legacy else rows
    return {name: finite_mean(row[name if name in ("dice", "jaccard") else f"{name}_{unit}"] for row in selected) for name in METRICS}


def aggregate(rows):
    classes, cases = [], []
    for key, values, target in (("class_id", range(1, 20), classes), ("case", sorted({row["case"] for row in rows}), cases)):
        for value in values:
            subset = [row for row in rows if row[key] == value]
            result = {key: value}
            for label, unit, legacy in (("legacy_voxel", "voxel", True), ("legacy_mm", "mm", True), ("current_mm", "mm", False)):
                result.update({f"{label}_{metric_name}": score for metric_name, score in summarize(subset, unit, legacy).items()})
            result.update({f"{status}_pairs": sum(row["status"] == status for row in subset) for status in ("ok", "both_empty", "false_positive", "missing_prediction")})
            target.append(result)
    mean = lambda group, prefix: {name: finite_mean(row[f"{prefix}_{name}"] for row in group) for name in METRICS}
    return {
        "legacy_case_macro_voxel": mean(cases, "legacy_voxel"),
        "legacy_case_macro_mm": mean(cases, "legacy_mm"),
        "legacy_class_macro_voxel": mean(classes, "legacy_voxel"),
        "current_class_macro_mm": mean(classes, "current_mm"),
        "pair_counts": {status: sum(row["status"] == status for row in rows) for status in ("ok", "both_empty", "false_positive", "missing_prediction")},
    }, classes, cases


@torch.inference_mode()
def infer(model, dataset, output_dir, existing_png_dir=None):
    output_dir.mkdir(parents=True, exist_ok=False)
    confusion = np.zeros((20, 20), dtype=np.int64)
    comparisons = []
    start = time.monotonic()
    for index, sample in enumerate(dataset):
        output = model(sample["image"].unsqueeze(0))
        if isinstance(output, tuple):
            output = output[0]
        prediction = output.argmax(dim=1).squeeze(0).numpy().astype(np.uint8)
        target = sample["label"].numpy().astype(np.int64)
        confusion += np.bincount((target * 20 + prediction).reshape(-1), minlength=400).reshape(20, 20)
        name = Path(str(sample["name"])).stem + "_pred.png"
        with Image.open(dataset.label_path(str(sample["name"]))) as label:
            image = Image.fromarray(prediction).resize(label.size, Image.Resampling.NEAREST)
        image.save(output_dir / name)
        if existing_png_dir is not None:
            old_path = existing_png_dir / name
            if not old_path.is_file():
                raise FileNotFoundError(old_path)
            original = np.asarray(Image.open(old_path))
            fresh = np.asarray(image)
            if original.shape != fresh.shape:
                raise ValueError(f"Original/fresh PNG dimensions differ: {name}")
            different = int(np.count_nonzero(original != fresh))
            if different:
                comparisons.append({"name": name, "differing_pixels": different, "pixels": int(fresh.size)})
        if (index + 1) % 100 == 0 or index + 1 == len(dataset):
            log(f"inference {output_dir.parent.name}/{dataset.split}: {index + 1}/{len(dataset)}, elapsed={time.monotonic() - start:.1f}s")
    scores = []
    for class_id in range(1, 20):
        denominator = int(confusion[class_id].sum() + confusion[:, class_id].sum())
        scores.append(float(2 * confusion[class_id, class_id] / denominator) if denominator else None)
    return {"resized_class_macro_dice": finite_mean(scores), "resized_per_class_dice": scores,
            "existing_png_comparison": {"checked_slices": len(dataset), "different_slices": len(comparisons), "differing_pixels": sum(row["differing_pixels"] for row in comparisons), "details": comparisons} if existing_png_dir is not None else None}


def make_markdown(report, output_dir):
    lines = ["# CRKD 三维实验核查", "", f"完成时间：{report['finished_at']}。四组实验均使用原实验的 best.pth；验证集与测试集使用相同模型。", "",
             "## 参考脚本口径", "", "Dice / Jaccard 显示为百分数；HD95 / ASD 单位为体素。对每例的前景类别 1–19 求 nanmean，再对病例求 nanmean，与所给旧脚本的指标及聚合方式相同。GT 缺失类别被排除，完全漏检的 Dice/Jaccard 为 0，空掩膜距离未定义。", "",
             "| 数据集 | 标注比例 | 划分 | 病例 / 切片 | Dice (%) ↑ | HD95 (voxel) ↓ | Jaccard (%) ↑ | ASD (voxel) ↓ |", "|---|---:|---|---:|---:|---:|---:|---:|"]
    for result in report["results"]:
        scores = result["summary"]["legacy_case_macro_voxel"]
        lines.append(f"| {result['dataset']} | {result['nominal_label_percent']}% | {result['split']} | {result['case_count']} / {result['slice_count']} | {100 * scores['dice']:.4f} | {scores['hd95']:.6f} | {100 * scores['jaccard']:.4f} | {scores['asd']:.6f} |")
    lines += ["", "## 现有报告口径", "", "先对各类别跨病例求平均，再对类别求宏平均；HD95 / ASD 使用原三维图像 spacing，单位 mm。GT 缺失但预测非空的类别按假阳性计 Dice/Jaccard=0。ASD 是预测表面到 GT 表面的单向平均距离，与旧脚本 MedPy asd 一致。", "",
              "| 数据集 | 标注比例 | 划分 | Dice (%) ↑ | HD95 (mm) ↓ | Jaccard (%) ↑ | ASD (mm) ↓ |", "|---|---:|---|---:|---:|---:|---:|"]
    for result in report["results"]:
        scores = result["summary"]["current_class_macro_mm"]
        lines.append(f"| {result['dataset']} | {result['nominal_label_percent']}% | {result['split']} | {100 * scores['dice']:.4f} | {scores['hd95']:.6f} | {100 * scores['jaccard']:.4f} | {scores['asd']:.6f} |")
    lines += ["", "## 核查证据", "", "- 切片按完整病例名分组、数字序号排序；病例集合、切片数、索引连续性、尺寸和标签范围均已检查。", "- 使用 GT PNG 重组后与原始三维 GT 逐体素比较，全部零差异；复制并读回检查 size / spacing / origin / direction。方向变换仅用于还原原始几何。", "- 原实验文件均未覆盖；测试指标以原保存预测 PNG 重新重组计算，另用同一 best.pth 在 CPU 上重新推理，记录与原预测的逐像素差异。验证指标来自本次重新推理。", "- 每个三维病例选取一个非空类别，对照所给脚本 calculate_metric_percase 和 MedPy，并检查裁剪前后距离完全一致（误差阈值 1e-10）。", "- 各输出子目录含重组体数据、逐病例逐类别四指标、逐病例汇总、逐类别汇总、预测与输入文件 SHA256，以及详细 report.json。", "",
              "| 数据集 / 比例 | best epoch | 训练日志最佳二维 Dice | 本次验证二维 Dice | 差值 |", "|---|---:|---:|---:|---:|"]
    for result in report["results"]:
        if result["split"] == "valid":
            ck = result["checkpoint"]
            lines.append(f"| {result['dataset']} / {result['nominal_label_percent']}% | {ck['epoch']} | {ck['best_dice']:.10f} | {result['inference']['resized_class_macro_dice']:.10f} | {result['validation_2d_dice_delta']:.10g} |")
    lines += ["", "| 数据集 / 比例 | 原测试报告四指标最大绝对差 | 原三维预测不同体素数 | CPU 重推不同切片 / 像素 |", "|---|---:|---:|---:|"]
    for result in report["results"]:
        if result["split"] == "test":
            comparison = result["inference"]["existing_png_comparison"]
            lines.append(f"| {result['dataset']} / {result['nominal_label_percent']}% | {result['original_report_comparison']['max_absolute_error']:.12g} | {sum(case['original_reconstructed_volume']['differing_voxels'] for case in result['reconstruction'])} | {comparison['different_slices']} / {comparison['differing_pixels']} |")
    lines += ["", "## 空类别与几何差异", "", "| 数据集 / 比例 / 划分 | 双空类别对 | 假阳性类别对 | 完全漏检类别对 | 旧脚本直接重组方向不符的病例 | 字符串排序与数字排序不符的病例 |", "|---|---:|---:|---:|---:|---:|"]
    for result in report["results"]:
        counts = result["summary"]["pair_counts"]
        lines.append(f"| {result['dataset']} / {result['nominal_label_percent']}% / {result['split']} | {counts['both_empty']} | {counts['false_positive']} | {counts['missing_prediction']} | {sum(not case['old_script_direct_png_transform_matches'] for case in result['reconstruction'])} | {sum(not case['lexicographic_order_matches_numeric'] for case in result['reconstruction'])} |")
    lines += ["", "旧脚本直接读取 CRKD 切片时，必须按本次 GT 回环验证的方向与数字切片序号还原；其指标函数可以直接对照。训练日志中的二维 Dice 与重组三维病例平均 Dice 的定义不同。漏检及假阳性类别对没有可定义的表面距离，因此距离均值只含两侧均非空的类别对。", "",
              "重跑命令记录在 manifest.json；完整汇总为 summary.csv，机器可读结果为 report.json。", ""]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    started = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    upstream = ROOT / "external_baselines/CRKD/networks/unet.py"
    spec = importlib.util.spec_from_file_location("crkd_audit_model", upstream)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runs = sorted((ROOT / "external_baselines/CRKD/outputs").glob("*/run_config.json"))
    manifest = {
        "started_at": started, "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "sitk": sitk.Version_VersionString(), "device": "cpu", "workers": args.workers,
        "command": f"LD_LIBRARY_PATH=/home/zhp/.conda/envs/myenv/lib OMP_NUM_THREADS={args.threads} MKL_NUM_THREADS={args.threads} /home/zhp/.conda/envs/myenv/bin/python -m benchmarks.recent_ssl.audit_crkd_3d --output-dir {args.output_dir} --workers {args.workers} --threads {args.threads}",
        "sources": file_manifest([Path(__file__), upstream, REFERENCE_SCRIPT, ROOT / "benchmarks/recent_ssl/common.py", ROOT / "benchmarks/recent_ssl/aligned_reconstruction.py", ROOT / "benchmarks/recent_ssl/spineseg_evaluation.py"]),
        "original_experiment_records": file_manifest([path for config_path in runs for path in (config_path, config_path.parent / "metrics.jsonl", config_path.parent / "test_eval/report.json")]),
    }
    write_json(args.output_dir / "manifest.json", manifest)
    legacy_source = REFERENCE_SCRIPT.read_text()
    report = {"started_at": started, "split_audits": {}, "results": []}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        for config_path in runs:
            run_dir = config_path.parent
            config = json.loads(config_path.read_text())
            dataset_name = config.get("dataset", "spider")
            root = Path(config["args"]["data_root"])
            if dataset_name not in report["split_audits"]:
                report["split_audits"][dataset_name] = split_audit(root, dataset_name)
            checkpoint_path = run_dir / "best.pth"
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            checkpoint_info = {key: checkpoint[key] for key in ("epoch", "step", "best_dice")}
            checkpoint_info.update({"path": str(checkpoint_path), "sha256": sha256(checkpoint_path)})
            training_rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
            best_row = max((row for row in training_rows if "val_mean_dice" in row), key=lambda row: row["val_mean_dice"])
            if abs(best_row["val_mean_dice"] - checkpoint["best_dice"]) > 1e-12 or best_row["epoch"] != checkpoint["epoch"]:
                raise ValueError(f"Checkpoint/training-log best selection mismatch: {run_dir}")
            model = module.UNet_KD(in_chns=1, class_num=20).eval()
            model.load_state_dict(checkpoint["model"], strict=True)
            del checkpoint
            train_count = report["split_audits"][dataset_name]["splits"]["train"]["slice_count"]
            label_count = config["args"]["label_count"]
            label_percent = 20 if label_count / train_count < 0.3 else 40
            for split in ("valid", "test"):
                log(f"START {run_dir.name}/{split}")
                split_dir = args.output_dir / run_dir.name / split
                split_dir.mkdir(parents=True, exist_ok=False)
                dataset = slice_dataset_class(dataset_name)(root, split, config["args"]["image_size"])
                fresh_dir = split_dir / "fresh_png"
                original_png_dir = run_dir / "test_eval/png" if split == "test" else None
                inference = infer(model, dataset, fresh_dir, original_png_dir)
                png_dir = original_png_dir if split == "test" else fresh_dir
                volumes_dir = split_dir / ("mha" if dataset_name == "spider" else "nii")
                reconstruction = reconstruct_split(png_dir, root, dataset_name, split, volumes_dir)
                log(f"RECONSTRUCTED {run_dir.name}/{split}: {len(reconstruction)} cases; GT round trips exact")
                futures = [executor.submit(case_metrics, (case["case"], case["prediction"], case["reference"], legacy_source)) for case in reconstruction]
                rows, checks = [], []
                for index, future in enumerate(as_completed(futures), 1):
                    case_rows, case_checks = future.result()
                    rows.extend(case_rows)
                    checks.extend(case_checks)
                    log(f"METRICS {run_dir.name}/{split}: {index}/{len(futures)}, {case_rows[0]['case']}")
                rows.sort(key=lambda row: (row["case"], row["class_id"]))
                summary, classes, cases = aggregate(rows)
                result = {
                    "run": run_dir.name, "dataset": dataset_name, "nominal_label_percent": label_percent,
                    "labeled_slice_count": label_count, "actual_labeled_slice_percent": 100 * label_count / train_count,
                    "split": split, "case_count": len(reconstruction), "slice_count": len(dataset),
                    "checkpoint": checkpoint_info, "training_best_row": best_row, "inference": inference,
                    "metric_input_png_dir": str(png_dir), "summary": summary, "reconstruction": reconstruction,
                    "metric_reference_checks": checks,
                }
                if split == "valid":
                    result["validation_2d_dice_delta"] = inference["resized_class_macro_dice"] - checkpoint_info["best_dice"]
                else:
                    original = json.loads((run_dir / "test_eval/report.json").read_text())
                    old_mean = original["physical_3d"]["mean"]
                    current_mean = summary["current_class_macro_mm"]
                    differences = {name: current_mean[name] - old_mean[name] for name in METRICS}
                    result["original_report_comparison"] = {"old_mean": old_mean, "new_mean": current_mean, "differences": differences, "max_absolute_error": max(abs(value) for value in differences.values())}
                write_csv(split_dir / "per_case_class.csv", rows)
                write_csv(split_dir / "per_class.csv", classes)
                write_csv(split_dir / "per_case.csv", cases)
                write_json(split_dir / "report.json", result)
                inputs = list(png_dir.glob("*_pred.png")) + list((root / split / "image").glob("*.png")) + list((root / split / "label").glob("*.png")) + reference_paths(root, dataset_name, split)
                write_json(split_dir / "inputs_sha256.json", file_manifest(inputs))
                report["results"].append(result)
                write_json(args.output_dir / "progress.json", report)
                log(f"DONE {run_dir.name}/{split}: legacy={summary['legacy_case_macro_voxel']}; physical={summary['current_class_macro_mm']}")
    report["finished_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    write_json(args.output_dir / "report.json", report)
    flat = []
    for result in report["results"]:
        for protocol in ("legacy_case_macro_voxel", "legacy_case_macro_mm", "legacy_class_macro_voxel", "current_class_macro_mm"):
            flat.append({"run": result["run"], "dataset": result["dataset"], "label_percent": result["nominal_label_percent"], "split": result["split"], "case_count": result["case_count"], "slice_count": result["slice_count"], "protocol": protocol, **result["summary"][protocol]})
    write_csv(args.output_dir / "summary.csv", flat)
    make_markdown(report, args.output_dir)
    log(f"ALL DONE: {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
