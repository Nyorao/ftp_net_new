"""Core beta-FFT components used by the SPIDER adapter.

The upstream checkout is deliberately left untouched.  This module imports
the released BCP U-Net and reimplements only dataset-dependent operations
that are hard-coded for 4-class, 256x256 ACDC data in the public script.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = REPO_ROOT / "external_baselines/beta-FFT"
UPSTREAM_MODEL_FILE = UPSTREAM_ROOT / "train_ACDC/networks/unet.py"
UPSTREAM_COMMIT = "a84bd729403dc9125e94adebbef0e5e6b2af35b2"


def load_upstream_unet_class() -> type[nn.Module]:
    """Load the released ``UNet_2d`` class without changing sys.path."""

    spec = importlib.util.spec_from_file_location("beta_fft_official_unet", UPSTREAM_MODEL_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import beta-FFT model from {UPSTREAM_MODEL_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNet_2d


def create_model(device: torch.device, num_classes: int = 20, ema: bool = False) -> nn.Module:
    model = load_upstream_unet_class()(in_chns=1, class_num=num_classes).to(device)
    if ema:
        model.requires_grad_(False)
    return model


def soft_dice_loss(
    probabilities: Tensor,
    target: Tensor,
    pixel_mask: Tensor | None = None,
) -> Tensor:
    """Squared-denominator multiclass Dice used by the released beta-FFT code."""

    classes = probabilities.shape[1]
    one_hot = F.one_hot(target.long(), num_classes=classes).permute(0, 3, 1, 2).float()
    if pixel_mask is None:
        mask = torch.ones_like(one_hot)
    else:
        mask = pixel_mask.to(probabilities.dtype).unsqueeze(1).expand_as(one_hot)
    dims = (0, 2, 3)
    intersection = (probabilities * one_hot * mask).sum(dims)
    denominator = ((probabilities.square() + one_hot.square()) * mask).sum(dims)
    dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
    return 1.0 - dice.mean()


def dice_ce_loss(logits: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    probabilities = torch.softmax(logits, dim=1)
    dice = soft_dice_loss(probabilities, target)
    ce = F.cross_entropy(logits, target.long())
    return 0.5 * (dice + ce), dice, ce


def mixed_dice_ce_loss(
    logits: Tensor,
    primary_target: Tensor,
    patch_target: Tensor,
    primary_mask: Tensor,
    primary_weight: float,
    patch_weight: float,
) -> tuple[Tensor, Tensor]:
    """Return the separately weighted Dice and CE terms from official ``mix_loss``."""

    patch_mask = 1.0 - primary_mask
    probabilities = torch.softmax(logits, dim=1)
    dice = primary_weight * soft_dice_loss(probabilities, primary_target, primary_mask)
    dice = dice + patch_weight * soft_dice_loss(probabilities, patch_target, patch_mask)
    ce_map_primary = F.cross_entropy(logits, primary_target.long(), reduction="none")
    ce_map_patch = F.cross_entropy(logits, patch_target.long(), reduction="none")
    ce = primary_weight * (ce_map_primary * primary_mask).sum() / primary_mask.sum().clamp_min(1.0)
    ce = ce + patch_weight * (ce_map_patch * patch_mask).sum() / patch_mask.sum().clamp_min(1.0)
    return dice, ce


def rectangular_cutmix_mask(batch: int, height: int, width: int, device: torch.device) -> Tensor:
    """Generate the shared 2/3 rectangular mask used by beta-FFT/BCP."""

    patch_h, patch_w = int(height * 2 / 3), int(width * 2 / 3)
    top = int(np.random.randint(0, height - patch_h + 1))
    left = int(np.random.randint(0, width - patch_w + 1))
    mask = torch.ones((batch, height, width), dtype=torch.float32, device=device)
    mask[:, top : top + patch_h, left : left + patch_w] = 0.0
    return mask


def beta_fft_interpolate(first: Tensor, second: Tensor, radius: int) -> Tensor:
    """Swap square low-frequency components and return both nonlinear views.

    This preserves the released method's ``abs(ifft2(low_spectrum))``
    construction but removes its hard-coded 256x256 reshape and redundant
    singleton dimension.  The operation remains differentiable.
    """

    if first.shape != second.shape or first.ndim != 4:
        raise ValueError(f"Expected equal BCHW tensors, got {first.shape} and {second.shape}")
    height, width = first.shape[-2:]
    if not 0 < radius <= min(height, width) // 2:
        raise ValueError(f"Invalid FFT radius {radius} for {height}x{width}")
    mask = torch.zeros((1, 1, height, width), dtype=first.dtype, device=first.device)
    center_h, center_w = height // 2, width // 2
    mask[..., center_h - radius : center_h + radius, center_w - radius : center_w + radius] = 1.0

    def low_frequency(image: Tensor) -> Tensor:
        spectrum = torch.fft.fftshift(torch.fft.fft2(image, dim=(-2, -1)), dim=(-2, -1))
        low_spectrum = spectrum * mask
        low_spectrum = torch.fft.ifftshift(low_spectrum, dim=(-2, -1))
        return torch.abs(torch.fft.ifft2(low_spectrum, dim=(-2, -1)))

    first_low = low_frequency(first)
    second_low = low_frequency(second)
    return torch.cat(
        [first - first_low + second_low, second - second_low + first_low], dim=0
    )


@torch.no_grad()
def update_ema(student: nn.Module, teacher: nn.Module, alpha: float = 0.99) -> None:
    for teacher_parameter, student_parameter in zip(teacher.parameters(), student.parameters()):
        teacher_parameter.mul_(alpha).add_(student_parameter, alpha=1.0 - alpha)
    for teacher_buffer, student_buffer in zip(teacher.buffers(), student.buffers()):
        if teacher_buffer.is_floating_point():
            teacher_buffer.mul_(alpha).add_(student_buffer, alpha=1.0 - alpha)
        else:
            teacher_buffer.copy_(student_buffer)


def polynomial_learning_rate(base_lr: float, step: int, total_steps: int) -> float:
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return base_lr * (1.0 - progress) ** 0.9

