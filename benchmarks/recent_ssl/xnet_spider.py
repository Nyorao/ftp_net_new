"""Shared SPIDER adapter utilities for the official ICCV 2023 XNet."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import random
from typing import Sequence

import numpy as np
from PIL import Image
import pywt
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import Dataset

from benchmarks.recent_ssl.common import NUM_CLASSES


REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_FILE = REPO_ROOT / "external_baselines/XNet/models/networks_2d/xnet.py"
UPSTREAM_COMMIT = "58181894053fc9d0768b022fc2b75c213fbaab5e"


def load_xnet_class() -> type[nn.Module]:
    spec = importlib.util.spec_from_file_location("xnet_official_2d", UPSTREAM_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {UPSTREAM_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.XNet


def _normalize_uint8(array: np.ndarray) -> Image.Image:
    array = np.asarray(array, dtype=np.float32)
    minimum = float(array.min())
    maximum = float(array.max())
    if maximum <= minimum:
        normalized = np.zeros_like(array, dtype=np.uint8)
    else:
        normalized = np.rint((array - minimum) * (255.0 / (maximum - minimum))).astype(np.uint8)
    return Image.fromarray(normalized, mode="L")


def wavelet_views(image: Image.Image, wavelet: str = "db2") -> tuple[Image.Image, Image.Image]:
    """Match the upstream offline L/H generation without materializing a copy."""

    array = np.asarray(image.convert("L"), dtype=np.float32)
    low, (horizontal, vertical, diagonal) = pywt.dwt2(array, wavelet)
    high = horizontal + vertical + diagonal
    return _normalize_uint8(low), _normalize_uint8(high)


def _joint_augment(
    low: Image.Image, high: Image.Image, label: Image.Image
) -> tuple[Image.Image, Image.Image, Image.Image]:
    k = random.randrange(4)
    if k:
        angle = 90 * k
        low = low.rotate(angle, resample=Image.Resampling.BILINEAR)
        high = high.rotate(angle, resample=Image.Resampling.BILINEAR)
        label = label.rotate(angle, resample=Image.Resampling.NEAREST)
    if random.random() < 0.5:
        low = low.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        high = high.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return low, high, label


def _image_tensor(image: Image.Image, size: int) -> Tensor:
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).unsqueeze(0)


class XNetSpiderDataset(Dataset):
    """Generate the upstream DB2 low/high-frequency pair from each SPIDER slice."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        image_size: int = 128,
        indices: Sequence[int] | None = None,
        augment: bool = False,
        wavelet: str = "db2",
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.wavelet = wavelet
        self.image_dir = self.root / split / "image"
        self.label_dir = self.root / split / "label"
        names = sorted(path.name for path in self.image_dir.glob("*.png"))
        if not names:
            raise FileNotFoundError(f"No PNG images found in {self.image_dir}")
        if indices is not None:
            names = [names[index] for index in indices]
        self.names = names

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        name = self.names[index]
        image = Image.open(self.image_dir / name).convert("L")
        label_array = np.asarray(Image.open(self.label_dir / name), dtype=np.int64)
        invalid = np.unique(label_array[(label_array < 0) | (label_array >= NUM_CLASSES)])
        if invalid.size:
            raise ValueError(f"{name} has labels outside [0, {NUM_CLASSES}): {invalid.tolist()}")
        label = Image.fromarray(label_array.astype(np.int32), mode="I")
        low, high = wavelet_views(image, self.wavelet)
        if self.augment:
            low, high, label = _joint_augment(low, high, label)
        label = label.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        return {
            "low": _image_tensor(low, self.image_size),
            "high": _image_tensor(high, self.image_size),
            "label": torch.from_numpy(np.asarray(label, dtype=np.int64).copy()),
            "name": name,
        }


class FixedClassDiceLoss(nn.Module):
    """Upstream XNet Dice objective with a fixed 20-class one-hot width."""

    def __init__(self, num_classes: int = NUM_CLASSES, smooth: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        probability = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        dims = (2, 3)
        numerator = 2.0 * (probability * one_hot).sum(dims) + self.smooth
        denominator = (probability.square() + one_hot.square()).sum(dims) + self.smooth
        return (1.0 - numerator / denominator).mean()


def _update_confusion(confusion: Tensor, prediction: Tensor, target: Tensor) -> None:
    flat = target.reshape(-1).cpu() * NUM_CLASSES + prediction.reshape(-1).cpu()
    confusion += torch.bincount(flat, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def confusion_summary(confusion: Tensor) -> tuple[float, list[float | None]]:
    per_class: list[float | None] = []
    for class_id in range(1, NUM_CLASSES):
        tp = confusion[class_id, class_id].item()
        gt = confusion[class_id, :].sum().item()
        pred = confusion[:, class_id].sum().item()
        per_class.append(None if gt + pred == 0 else 2.0 * tp / (gt + pred))
    finite = [value for value in per_class if value is not None and math.isfinite(value)]
    return (float(np.mean(finite)) if finite else float("nan")), per_class


@torch.no_grad()
def evaluate_xnet_branches(model: nn.Module, loader, device: torch.device):
    model.eval()
    confusion1 = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.float64)
    confusion2 = torch.zeros_like(confusion1)
    for batch in loader:
        low = batch["low"].to(device, non_blocking=True)
        high = batch["high"].to(device, non_blocking=True)
        target = batch["label"].long()
        output1, output2 = model(low, high)
        _update_confusion(confusion1, output1.argmax(dim=1), target)
        _update_confusion(confusion2, output2.argmax(dim=1), target)
    return confusion_summary(confusion1), confusion_summary(confusion2)
