"""Evaluate an XNet-SPIDER checkpoint and save aligned 2D/3D predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from benchmarks.recent_ssl.aligned_reconstruction import reconstruct_all_aligned
from benchmarks.recent_ssl.common import DEFAULT_ROOT, NUM_CLASSES
from benchmarks.recent_ssl.xnet_spider import (
    XNetSpiderDataset,
    confusion_summary,
    load_xnet_class,
)
from evaluation3d.pipeline import evaluate_all


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate XNet on SPIDER")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--wavelet", default="db2")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def predict_and_save(
    model: torch.nn.Module,
    branch: int,
    loader: DataLoader,
    dataset: XNetSpiderDataset,
    device: torch.device,
    prediction_dir: Path,
) -> tuple[float, list[float | None]]:
    prediction_dir.mkdir(parents=True, exist_ok=True)
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.float64)
    model.eval()
    for batch in loader:
        low = batch["low"].to(device, non_blocking=True)
        high = batch["high"].to(device, non_blocking=True)
        target = batch["label"].long()
        output1, output2 = model(low, high)
        output = output1 if branch == 1 else output2
        prediction = output.argmax(dim=1).cpu()
        flat = target.reshape(-1) * NUM_CLASSES + prediction.reshape(-1)
        confusion += torch.bincount(flat, minlength=NUM_CLASSES**2).reshape(
            NUM_CLASSES, NUM_CLASSES
        )
        for index, name in enumerate(batch["name"]):
            array = prediction[index].numpy().astype(np.uint8)
            original_size = Image.open(dataset.label_dir / name).size
            result = Image.fromarray(array, mode="L").resize(
                original_size, Image.Resampling.NEAREST
            )
            result.save(prediction_dir / f"{Path(name).stem}_pred.png")
    return confusion_summary(confusion)


def main() -> None:
    args = get_args()
    device = torch.device(args.device)
    dataset = XNetSpiderDataset(
        args.data_root, args.split, args.image_size, wavelet=args.wavelet
    )
    loader = DataLoader(
        dataset, batch_size=1, num_workers=args.num_workers, pin_memory=True
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
    branch = int(metadata.get("selected_branch", 1))
    if branch not in (1, 2):
        raise ValueError(f"Invalid selected branch in checkpoint: {branch}")
    model = load_xnet_class()(in_channels=1, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(state, strict=True)

    prediction_dir = args.output_dir / "png"
    volume_dir = args.output_dir / "mha"
    slice_dice, per_class = predict_and_save(
        model, branch, loader, dataset, device, prediction_dir
    )
    alignments = reconstruct_all_aligned(
        prediction_dir, args.data_root, args.split, volume_dir, overwrite=args.overwrite
    )
    reference_dir = args.data_root.parent / "mha" / args.split / "label"
    volume_summary = evaluate_all(volume_dir, reference_dir, num_classes=NUM_CLASSES)
    report = {
        "method": "XNet-ICCV2023-SPIDER-adapter",
        "checkpoint": str(args.checkpoint.resolve()),
        "split": args.split,
        "selected_branch": branch,
        "resized_class_macro_dice": slice_dice,
        "resized_per_class_dice": per_class,
        "case_alignments": alignments,
        "physical_3d": volume_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({
        "selected_branch": branch,
        "resized_class_macro_dice": slice_dice,
        "physical_3d_mean": volume_summary["mean"],
    }, indent=2))


if __name__ == "__main__":
    main()
