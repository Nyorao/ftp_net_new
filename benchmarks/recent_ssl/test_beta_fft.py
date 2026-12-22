from pathlib import Path

import pytest
import torch

from benchmarks.recent_ssl.beta_fft_spider import (
    UPSTREAM_MODEL_FILE,
    beta_fft_interpolate,
    create_model,
    dice_ce_loss,
    mixed_dice_ce_loss,
    rectangular_cutmix_mask,
)

requires_upstream = pytest.mark.skipif(
    not Path(UPSTREAM_MODEL_FILE).is_file(),
    reason="external_baselines/beta-FFT is not cloned",
)


@requires_upstream
def test_upstream_model_is_present() -> None:
    assert Path(UPSTREAM_MODEL_FILE).is_file()


def test_fft_interpolation_preserves_shape_is_finite_and_has_gradients() -> None:
    first = torch.rand(2, 1, 64, 64, requires_grad=True)
    second = torch.rand(2, 1, 64, 64, requires_grad=True)
    output = beta_fft_interpolate(first, second, radius=8)
    assert output.shape == (4, 1, 64, 64)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert first.grad is not None and torch.isfinite(first.grad).all()
    assert second.grad is not None and torch.isfinite(second.grad).all()


def test_twenty_class_losses_are_finite() -> None:
    logits = torch.randn(2, 20, 32, 32, requires_grad=True)
    target = torch.randint(0, 20, (2, 32, 32))
    total, dice, ce = dice_ce_loss(logits, target)
    mask = rectangular_cutmix_mask(2, 32, 32, logits.device)
    mixed_dice, mixed_ce = mixed_dice_ce_loss(logits, target, target.flip(0), mask, 1.0, 0.5)
    loss = total + dice + ce + mixed_dice + mixed_ce
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


@requires_upstream
def test_official_unet_accepts_twenty_classes() -> None:
    model = create_model(torch.device("cpu"), num_classes=20)
    model.eval()
    with torch.no_grad():
        output = model(torch.rand(1, 1, 64, 64))
    assert output.shape == (1, 20, 64, 64)
