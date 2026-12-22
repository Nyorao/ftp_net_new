import os
from pathlib import Path

import pytest
import torch

from benchmarks.recent_ssl.common import DiceCELoss, SpiderSliceDataset
from benchmarks.recent_ssl.train_adamix_ct_spider import AdaMix2D
from benchmarks.recent_ssl.train_m3hl_spider import random_block_mask


DATA_ROOT = Path(os.environ.get("FTPNET_SPIDER_ROOT", "/data/zhp/dateset_spine copy/spider/slice_png_order"))


@pytest.mark.skipif(not (DATA_ROOT / "train" / "image").is_dir(),
                    reason="SPIDER slice dataset not found; set FTPNET_SPIDER_ROOT")
def test_spider_label_ids_are_not_scaled() -> None:
    dataset = SpiderSliceDataset(DATA_ROOT, "train", image_size=224, indices=[0, 1491, 1492])
    labels = torch.stack([dataset[index]["label"] for index in range(len(dataset))])
    assert labels.dtype == torch.int64
    assert int(labels.min()) >= 0
    assert int(labels.max()) < 20


def test_m3hl_mask_has_half_coverage() -> None:
    mask = random_block_mask(3, 224, 56, torch.device("cpu"))
    assert mask.shape == (3, 224, 224)
    assert torch.isclose((mask == 0).float().mean(), torch.tensor(0.5))


def test_adamix_fold_unfold_preserves_shapes_and_labels() -> None:
    batch = 2
    image = torch.rand(batch, 1, 224, 224)
    auxiliary = torch.rand_like(image)
    label = torch.randint(0, 20, (batch, 224, 224))
    auxiliary_label = torch.randint(0, 20, label.shape)
    confidence = torch.rand(batch, 224, 224)
    logits = torch.rand(batch, 20, 224, 224)
    mixer = AdaMix2D(10, 224, 8, 16, probability=1.0)
    mixed_image, mixed_label, mixed_confidence = mixer(
        image, auxiliary, label, auxiliary_label, confidence,
        confidence, logits, 0,
    )
    assert mixed_image.shape == image.shape
    assert mixed_label.shape == label.shape
    assert mixed_confidence.shape == confidence.shape
    assert 0 <= int(mixed_label.min()) <= int(mixed_label.max()) < 20


def test_masked_dice_ce_is_finite_with_empty_confidence_mask() -> None:
    logits = torch.randn(2, 20, 32, 32, requires_grad=True)
    target = torch.randint(0, 20, (2, 32, 32))
    loss = DiceCELoss(20)(logits, target, torch.zeros_like(target).float())
    assert torch.isfinite(loss)
    assert float(loss) == 0.0

