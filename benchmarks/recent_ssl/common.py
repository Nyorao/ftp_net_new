"""Shared Spider data and evaluation utilities for recent SSL baselines.

The benchmark adapters intentionally live outside the downloaded upstream
repositories.  This keeps the official source trees unchanged and makes every
dataset/protocol change made for Spider explicit in one place.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import Dataset, Sampler


NUM_CLASSES = 20
DEFAULT_ROOT = Path("/data/zhp/dateset_spine copy/spider/slice_png_order")
DEFAULT_SPINESEG_ROOT = Path("/data/zhp/dateset_spine copy/spineseg/slice_png")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _load_pair(image_path: Path, label_path: Path) -> tuple[Image.Image, Image.Image]:
    image = Image.open(image_path).convert("L")
    # Do not convert labels to L: Spider labels are 16-bit PNGs and class IDs
    # must remain the integer values 0..19.
    label_array = np.asarray(Image.open(label_path), dtype=np.int64)
    unknown = np.unique(label_array[(label_array < 0) | (label_array >= NUM_CLASSES)])
    if unknown.size:
        raise ValueError(f"{label_path} has labels outside [0, {NUM_CLASSES}): {unknown.tolist()}")
    label = Image.fromarray(label_array.astype(np.int32), mode="I")
    return image, label


def _joint_spatial_augment(image: Image.Image, label: Image.Image) -> tuple[Image.Image, Image.Image]:
    # This follows the discrete rotation/flip family used by the public ACDC
    # implementations while preserving exact categorical labels.
    k = random.randrange(4)
    if k:
        angle = 90 * k
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
        label = label.rotate(angle, resample=Image.Resampling.NEAREST)
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return image, label


def _strong_intensity_augment(image: Image.Image) -> Image.Image:
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))
    if random.random() < 0.35:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 1.5)))
    array = np.asarray(image, dtype=np.float32)
    if random.random() < 0.35:
        array += np.random.normal(0.0, random.uniform(2.0, 8.0), size=array.shape)
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L")


def _image_tensor(image: Image.Image, image_size: int) -> Tensor:
    image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).unsqueeze(0)


def _label_tensor(label: Image.Image, image_size: int) -> Tensor:
    label = label.resize((image_size, image_size), Image.Resampling.NEAREST)
    array = np.asarray(label, dtype=np.int64)
    return torch.from_numpy(array.copy())


class SpiderSliceDataset(Dataset):
    """2D Spider PNG dataset with an explicit labeled/unlabeled index view."""

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        split: str = "train",
        image_size: int = 224,
        indices: Sequence[int] | None = None,
        augment: bool = False,
        return_strong: bool = False,
        label_name_transform=None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.return_strong = return_strong
        image_dir = self.root / split / "image"
        label_dir = self.root / split / "label"
        names = sorted(path.name for path in image_dir.glob("*.png"))
        if not names:
            raise FileNotFoundError(f"No PNG images found in {image_dir}")
        self._label_name_transform = label_name_transform or (lambda name: name)
        missing = [
            self._label_name_transform(name)
            for name in names
            if not (label_dir / self._label_name_transform(name)).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing labels in {label_dir}: {missing[:5]}")
        if indices is not None:
            names = [names[index] for index in indices]
        self.names = names
        self.image_dir = image_dir
        self.label_dir = label_dir

    def label_path(self, image_name: str) -> Path:
        return self.label_dir / self._label_name_transform(image_name)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        name = self.names[index]
        image, label = _load_pair(self.image_dir / name, self.label_path(name))
        if self.augment:
            image, label = _joint_spatial_augment(image, label)
        strong = _strong_intensity_augment(image.copy()) if self.return_strong else image.copy()
        return {
            "image": _image_tensor(image, self.image_size),
            "strong": _image_tensor(strong, self.image_size),
            "label": _label_tensor(label, self.image_size),
            "name": name,
        }


class SpineSegSliceDataset(SpiderSliceDataset):
    """SpineSeg PNG slices whose labels use ``mask_<lowercase image name>``."""

    def __init__(
        self,
        root: str | Path = DEFAULT_SPINESEG_ROOT,
        split: str = "train",
        image_size: int = 224,
        indices: Sequence[int] | None = None,
        augment: bool = False,
        return_strong: bool = False,
    ) -> None:
        super().__init__(
            root=root,
            split=split,
            image_size=image_size,
            indices=indices,
            augment=augment,
            return_strong=return_strong,
            label_name_transform=lambda name: f"mask_{name.lower()}",
        )


def slice_dataset_class(dataset: str):
    if dataset == "spider":
        return SpiderSliceDataset
    if dataset == "spineseg":
        return SpineSegSliceDataset
    raise ValueError(f"Unsupported dataset: {dataset}")


class TwoStreamBatchSampler(Sampler[list[int]]):
    """Yield labeled indices first and cycle randomly through unlabeled indices."""

    def __init__(
        self,
        labeled_indices: Sequence[int],
        unlabeled_indices: Sequence[int],
        batch_size: int,
        unlabeled_batch_size: int,
    ) -> None:
        self.labeled_indices = list(labeled_indices)
        self.unlabeled_indices = list(unlabeled_indices)
        self.unlabeled_batch_size = unlabeled_batch_size
        self.labeled_batch_size = batch_size - unlabeled_batch_size
        if not 0 < self.labeled_batch_size <= len(self.labeled_indices):
            raise ValueError("Invalid labeled batch size")
        if not 0 < self.unlabeled_batch_size <= len(self.unlabeled_indices):
            raise ValueError("Invalid unlabeled batch size")

    def __iter__(self) -> Iterator[list[int]]:
        labeled = np.random.permutation(self.labeled_indices)
        unlabeled = _iterate_eternally(self.unlabeled_indices)
        for labeled_batch in _grouper(labeled, self.labeled_batch_size):
            unlabeled_batch = tuple(next(unlabeled) for _ in range(self.unlabeled_batch_size))
            yield list(labeled_batch + unlabeled_batch)

    def __len__(self) -> int:
        return len(self.labeled_indices) // self.labeled_batch_size


def _iterate_eternally(indices: Sequence[int]) -> Iterator[int]:
    while True:
        yield from np.random.permutation(indices).tolist()


def _grouper(values: Iterable[int], n: int) -> Iterator[tuple[int, ...]]:
    iterator = iter(values)
    while True:
        group = tuple(next(iterator, None) for _ in range(n))
        if any(value is None for value in group):
            return
        yield group  # type: ignore[misc]


class DiceCELoss(nn.Module):
    """Equal CE/Dice loss used by the public recent-method implementations."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits: Tensor, target: Tensor, pixel_mask: Tensor | None = None) -> Tensor:
        if pixel_mask is None:
            pixel_mask = torch.ones_like(target, dtype=logits.dtype)
        else:
            pixel_mask = pixel_mask.to(dtype=logits.dtype)
        ce = F.cross_entropy(logits, target.long(), reduction="none")
        ce = (ce * pixel_mask).sum() / pixel_mask.sum().clamp_min(1.0)
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        mask = pixel_mask.unsqueeze(1)
        dims = (0, 2, 3)
        intersection = (probs * one_hot * mask).sum(dims)
        denominator = ((probs + one_hot) * mask).sum(dims)
        dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
        return 0.5 * (ce + (1.0 - dice.mean()))


def masked_mix_loss(
    logits: Tensor,
    primary_label: Tensor,
    patch_label: Tensor,
    primary_mask: Tensor,
    criterion: DiceCELoss,
    primary_weight: float,
    patch_weight: float,
) -> Tensor:
    patch_mask = 1.0 - primary_mask
    primary = criterion(logits, primary_label, primary_mask) * primary_weight
    patch = criterion(logits, patch_label, patch_mask) * patch_weight
    return primary + patch


@dataclass
class DiceSummary:
    mean_dice: float
    per_class: list[float | None]
    support_pixels: list[int]


@torch.no_grad()
def evaluate_dice(
    model: nn.Module,
    loader: Iterable[dict[str, Tensor | str]],
    device: torch.device,
    output_key: str | None = None,
) -> DiceSummary:
    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.float64)
    for batch in loader:
        image = batch["image"].to(device)  # type: ignore[union-attr]
        target = batch["label"].long()  # type: ignore[union-attr]
        output = model(image)
        if isinstance(output, tuple):
            output = output[0]
        if output_key is not None:
            output = output[output_key]
        prediction = output.argmax(dim=1).cpu()
        flat = target.reshape(-1) * NUM_CLASSES + prediction.reshape(-1)
        confusion += torch.bincount(flat, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    per_class: list[float | None] = []
    support: list[int] = []
    for class_id in range(1, NUM_CLASSES):
        tp = confusion[class_id, class_id].item()
        gt = confusion[class_id, :].sum().item()
        pred = confusion[:, class_id].sum().item()
        support.append(int(gt))
        per_class.append(None if gt + pred == 0 else 2.0 * tp / (gt + pred))
    finite = [value for value in per_class if value is not None and math.isfinite(value)]
    return DiceSummary(float(np.mean(finite)) if finite else float("nan"), per_class, support)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    best_dice: float,
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "best_dice": best_dice,
            "metadata": metadata,
        },
        path,
    )


def append_jsonl(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def class_frequency(root: str | Path, split: str = "train") -> dict[str, list[int]]:
    root = Path(root)
    pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    slice_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for path in sorted((root / split / "label").glob("*.png")):
        label = np.asarray(Image.open(path), dtype=np.int64)
        classes, counts = np.unique(label, return_counts=True)
        pixel_counts[classes] += counts
        slice_counts[classes] += 1
    return {"pixel_counts": pixel_counts.tolist(), "slice_counts": slice_counts.tolist()}
