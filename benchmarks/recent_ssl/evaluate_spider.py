"""Evaluate a recent-method checkpoint with the shared 2D and 3D protocol."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from benchmarks.recent_ssl.common import (
    DEFAULT_ROOT,
    DEFAULT_SPINESEG_ROOT,
    NUM_CLASSES,
    SpiderSliceDataset,
    evaluate_dice,
    slice_dataset_class,
)
from benchmarks.recent_ssl.aligned_reconstruction import reconstruct_all_aligned
from benchmarks.recent_ssl.spineseg_evaluation import (
    evaluate_spineseg_nifti,
    reconstruct_spineseg_aligned,
)
from evaluation3d.pipeline import evaluate_all
from benchmarks.recent_ssl.beta_fft_spider import create_model as create_beta_fft_model
from benchmarks.recent_ssl.fremim_spider import create_fremim_segmentation_model


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_class(path: Path, module_name: str, class_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def load_model(method: str, device: torch.device, image_size: int = 224) -> tuple[torch.nn.Module, str | None]:
    if method == "m3hl":
        model_class = _load_class(
            REPO_ROOT / "external_baselines/M3HL/code/networks/unet.py",
            "m3hl_eval_unet",
            "UNet_HL",
        )
        return model_class(in_chns=1, class_num=NUM_CLASSES).to(device), None
    if method == "adamix-ct":
        model_class = _load_class(
            REPO_ROOT / "external_baselines/AdaMix/models/unet.py",
            "adamix_eval_unet",
            "UNetorg",
        )
        return model_class(in_channels=1, num_classes=NUM_CLASSES).to(device), "out"
    if method == "crkd":
        model_class = _load_class(
            REPO_ROOT / "external_baselines/CRKD/networks/unet.py",
            "crkd_eval_unet",
            "UNet_KD",
        )
        return model_class(in_chns=1, class_num=NUM_CLASSES).to(device), None
    if method == "beta-fft":
        return create_beta_fft_model(device, NUM_CLASSES), None
    if method == "fremim":
        return create_fremim_segmentation_model(
            device, image_size=image_size, num_classes=NUM_CLASSES, use_checkpoint=False
        ), None
    raise ValueError(f"Unsupported method: {method}")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Spider/SpineSeg SSL baseline")
    parser.add_argument(
        "--method", choices=["m3hl", "adamix-ct", "crkd", "beta-fft", "fremim"], required=True
    )
    parser.add_argument("--dataset", choices=["spider", "spineseg"], default="spider")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def save_prediction_slices(
    model: torch.nn.Module,
    output_key: str | None,
    dataset: SpiderSliceDataset,
    device: torch.device,
    output_dir: Path,
) -> list[int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    histogram = np.zeros(NUM_CLASSES, dtype=np.int64)
    model.eval()
    for sample in dataset:
        image = sample["image"].unsqueeze(0).to(device)
        output = model(image)
        if isinstance(output, tuple):
            output = output[0]
        if output_key is not None:
            output = output[output_key]
        prediction = output.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        histogram += np.bincount(prediction.reshape(-1), minlength=NUM_CLASSES)
        name = str(sample["name"])
        original_label = Image.open(dataset.label_path(name))
        prediction_image = Image.fromarray(prediction, mode="L").resize(
            original_label.size, Image.Resampling.NEAREST
        )
        prediction_image.save(output_dir / f"{Path(name).stem}_pred.png")
    return histogram.tolist()


def main() -> None:
    args = get_args()
    if args.dataset == "spineseg" and args.data_root == DEFAULT_ROOT:
        args.data_root = DEFAULT_SPINESEG_ROOT
    device = torch.device(args.device)
    dataset_class = slice_dataset_class(args.dataset)
    dataset = dataset_class(args.data_root, args.split, args.image_size)
    loader = DataLoader(dataset, batch_size=1, num_workers=args.num_workers, pin_memory=True)
    model, output_key = load_model(args.method, device, args.image_size)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    slice_summary = evaluate_dice(model, loader, device, output_key=output_key)

    prediction_dir = args.output_dir / "png"
    volume_dir = args.output_dir / ("mha" if args.dataset == "spider" else "nii")
    prediction_histogram = save_prediction_slices(
        model, output_key, dataset, device, prediction_dir
    )
    if args.dataset == "spider":
        reference_dir = args.data_root.parent / "mha" / args.split / "label"
        alignments = reconstruct_all_aligned(
            prediction_dir, args.data_root, args.split, volume_dir, overwrite=args.overwrite
        )
        volume_summary = evaluate_all(volume_dir, reference_dir, num_classes=NUM_CLASSES)
    else:
        reference_dir = args.data_root.parent / "nii" / args.split / "label"
        alignments = reconstruct_spineseg_aligned(
            prediction_dir, args.data_root, args.split, volume_dir, overwrite=args.overwrite
        )
        volume_summary = evaluate_spineseg_nifti(
            volume_dir, reference_dir, num_classes=NUM_CLASSES
        )
    report = {
        "method": args.method,
        "dataset": args.dataset,
        "checkpoint": str(args.checkpoint.resolve()),
        "split": args.split,
        "resized_class_macro_dice": slice_summary.mean_dice,
        "resized_per_class_dice": slice_summary.per_class,
        "prediction_png_count": len(list(prediction_dir.glob("*_pred.png"))),
        "prediction_class_histogram": prediction_histogram,
        "case_alignments": alignments,
        "physical_3d": volume_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.output_dir / "prediction_class_histogram.json").write_text(
        json.dumps(
            {str(class_id): count for class_id, count in enumerate(prediction_histogram)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    mean = volume_summary["mean"]
    summary_lines = [
        f"method: {args.method}",
        f"checkpoint: {args.checkpoint.resolve()}",
        f"split: {args.split}",
        f"prediction_png_count: {report['prediction_png_count']}",
        f"case_count: {volume_summary['case_count']}",
        f"resized_class_macro_dice: {slice_summary.mean_dice}",
        f"mean_dice: {mean['dice']}",
        f"mean_hd95: {mean['hd95']}",
        f"mean_jaccard: {mean['jaccard']}",
        f"mean_asd: {mean['asd']}",
    ]
    (args.output_dir / "summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )
    print(json.dumps({"resized_class_macro_dice": slice_summary.mean_dice, "physical_3d_mean": volume_summary["mean"]}, indent=2))


if __name__ == "__main__":
    main()
