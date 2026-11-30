import numpy as np
from PIL import Image
import torch

from benchmarks.recent_ssl.xnet_spider import FixedClassDiceLoss, wavelet_views


def test_wavelet_views_are_valid() -> None:
    image = Image.fromarray(np.arange(64 * 64, dtype=np.uint8).reshape(64, 64))
    low, high = wavelet_views(image, "db2")
    assert low.size == high.size
    assert np.asarray(low).dtype == np.uint8
    assert np.asarray(high).dtype == np.uint8


def test_fixed_class_dice_handles_background_only_batch() -> None:
    logits = torch.randn(2, 20, 16, 16, requires_grad=True)
    target = torch.zeros(2, 16, 16, dtype=torch.long)
    loss = FixedClassDiceLoss(20)(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
