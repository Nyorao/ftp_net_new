"""Dataset, FFT, and small-overfit gates before a full beta-FFT run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from benchmarks.recent_ssl.beta_fft_spider import beta_fft_interpolate, create_model, dice_ce_loss
from benchmarks.recent_ssl.common import DEFAULT_ROOT, NUM_CLASSES, SpiderSliceDataset, seed_everything


EXPECTED_COUNTS = {"train": 3732, "valid": 418, "test": 481}


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preflight beta-FFT on SPIDER")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--label-count", type=int, default=1492)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--overfit-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def audit_dataset(root: Path, label_count: int) -> tuple[dict[str, object], list[int]]:
    report: dict[str, object] = {}
    selected_indices: list[int] = []
    uncovered = set(range(1, NUM_CLASSES))
    for split, expected_count in EXPECTED_COUNTS.items():
        image_paths = sorted((root / split / "image").glob("*.png"))
        label_paths = sorted((root / split / "label").glob("*.png"))
        if len(image_paths) != expected_count or len(label_paths) != expected_count:
            raise ValueError(
                f"{split}: expected {expected_count} image/label pairs, "
                f"found {len(image_paths)}/{len(label_paths)}"
            )
        if [path.name for path in image_paths] != [path.name for path in label_paths]:
            raise ValueError(f"{split}: image and label filenames are not identical")
        split_classes: set[int] = set()
        for index, (image_path, label_path) in enumerate(zip(image_paths, label_paths)):
            with Image.open(image_path) as image, Image.open(label_path) as label_image:
                if image.size != label_image.size:
                    raise ValueError(f"shape mismatch: {image_path} and {label_path}")
                label = np.asarray(label_image, dtype=np.int64)
            classes = {int(value) for value in np.unique(label)}
            invalid = sorted(value for value in classes if not 0 <= value < NUM_CLASSES)
            if invalid:
                raise ValueError(f"{label_path} contains invalid labels {invalid}")
            split_classes.update(classes)
            if split == "train" and index < label_count and uncovered.intersection(classes):
                selected_indices.append(index)
                uncovered.difference_update(classes)
        report[split] = {
            "count": len(image_paths),
            "classes": sorted(split_classes),
        }
    labeled_names = sorted((root / "train/image").glob("*.png"))[:label_count]
    labeled_classes: set[int] = set()
    for image_path in labeled_names:
        label = np.asarray(Image.open(root / "train/label" / image_path.name), dtype=np.int64)
        labeled_classes.update(int(value) for value in np.unique(label))
    if labeled_classes != set(range(NUM_CLASSES)):
        raise ValueError(f"first {label_count} labeled slices cover {sorted(labeled_classes)}")
    if uncovered:
        raise ValueError(f"could not build an overfit subset covering classes {sorted(uncovered)}")
    report["labeled_partition"] = {
        "count": label_count,
        "classes": sorted(labeled_classes),
        "overfit_indices": selected_indices,
    }
    return report, selected_indices


@torch.no_grad()
def measure(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, list[int]]:
    model.eval()
    losses: list[float] = []
    predicted: set[int] = set()
    for batch in loader:
        image = batch["image"].to(device)
        label = batch["label"].to(device)
        logits = model(image)
        loss, _, _ = dice_ce_loss(logits, label)
        losses.append(float(loss))
        predicted.update(int(value) for value in torch.unique(logits.argmax(dim=1)).cpu())
    return float(np.mean(losses)), sorted(predicted - {0})


def run_fft_gate(device: torch.device) -> dict[str, object]:
    first = torch.rand(2, 1, 224, 224, device=device, requires_grad=True)
    second = torch.rand(2, 1, 224, 224, device=device, requires_grad=True)
    output = beta_fft_interpolate(first, second, radius=26)
    loss = output.square().mean()
    loss.backward()
    if not torch.isfinite(output).all() or first.grad is None or second.grad is None:
        raise RuntimeError("FFT interpolation finiteness/gradient gate failed")
    return {
        "input_shape": list(first.shape),
        "output_shape": list(output.shape),
        "finite": True,
        "gradient_finite": bool(torch.isfinite(first.grad).all() and torch.isfinite(second.grad).all()),
    }


def main() -> None:
    args = get_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    audit, selected_indices = audit_dataset(args.data_root, args.label_count)
    fft = run_fft_gate(device)

    dataset = SpiderSliceDataset(
        args.data_root,
        "train",
        image_size=args.image_size,
        indices=selected_indices,
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=min(4, len(dataset)), shuffle=True, num_workers=0)
    model = create_model(device, NUM_CLASSES)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    initial_loss, initial_classes = measure(model, loader, device)
    iterator = iter(loader)
    for _ in range(args.overfit_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        model.train()
        image = batch["image"].to(device)
        label = batch["label"].to(device)
        loss, _, _ = dice_ce_loss(model(image), label)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    final_loss, final_classes = measure(model, loader, device)
    overfit = {
        "samples": len(dataset),
        "steps": args.overfit_steps,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_ratio": final_loss / initial_loss,
        "initial_predicted_foreground_classes": initial_classes,
        "final_predicted_foreground_classes": final_classes,
    }
    report = {"dataset_audit": audit, "fft_gate": fft, "overfit_gate": overfit}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    if final_loss >= initial_loss * 0.95 or not final_classes:
        raise RuntimeError(f"small-overfit gate failed: {overfit}")
    print(json.dumps(overfit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
