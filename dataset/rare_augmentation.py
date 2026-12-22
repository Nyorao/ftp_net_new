"""Label-preserving augmentation for the existing labeled training subset only."""
import math
import numpy as np
import torch
from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, Resized,
                              NormalizeIntensityd, RandAffined, RandGaussianNoised)

KEYS = ("image", "lf", "hf", "label")
NEUTRAL_TEXT = "An MR image of a spine. Detailed anatomical description is unavailable."
CROP_TEXT = "A partial MR view of a spine. Detailed anatomical description is unavailable."


def counts(label):
    return torch.stack([(label == c).sum() for c in (9, 19)])


def retained(reference, candidate, fraction=0.7):
    before, after = counts(reference), counts(candidate)
    return bool(torch.all((before == 0) | (after >= torch.ceil(before * fraction))))


def context_crop(data, rng):
    """Keep all rare targets plus available T10/T11 neighbors and a wide margin."""
    label = data["label"][0]
    context = torch.zeros_like(label, dtype=torch.bool)
    for c in (7, 8, 9, 17, 18, 19):
        context |= label == c
    coords = torch.nonzero(context)
    if not len(coords):
        return data, False
    slices = []
    for axis, size in enumerate(label.shape):
        low, high = int(coords[:, axis].min()), int(coords[:, axis].max()) + 1
        width = high - low
        margin = int(math.ceil(width * rng.uniform(0.15, 0.3)))
        desired = min(size, max(high - low + 2 * margin, int(math.ceil(size * 0.6))))
        start = max(0, min(size - desired, (low + high - desired) // 2))
        # This interval contains the whole context bbox, not an isolated target.
        slices.append(slice(start, start + desired))
    cropped = {k: data[k][(slice(None), *slices)].clone() for k in KEYS}
    assert torch.equal(counts(data["label"]), counts(cropped["label"]))
    changed = any(s.start != 0 or s.stop != n for s, n in zip(slices, label.shape))
    return cropped, changed


class RarePreservingAugment:
    def __init__(self, image_size, crop_probability=0.0, min_retention=0.7, retries=3,
                 label_mode="nearest"):
        self.crop_probability = float(crop_probability)
        self.min_retention = float(min_retention)
        self.retries = int(retries)
        if not 0 <= self.crop_probability <= 1 or not 0 < self.min_retention <= 1 or self.retries < 1:
            raise ValueError("Invalid rare augmentation settings")
        self.load = Compose([LoadImaged(KEYS, reader="PILReader"), EnsureChannelFirstd(KEYS)])
        self.resize = Compose([Resized(KEYS, spatial_size=image_size,
                                      mode=("bicubic", "bicubic", "bicubic", label_mode))])
        self.normalize = NormalizeIntensityd(KEYS[:3], channel_wise=True)

    def __call__(self, paths, seed):
        rng = np.random.RandomState(seed)
        source = self.load(paths)
        cropped = False
        if rng.uniform() < self.crop_probability:
            source, cropped = context_crop(source, rng)
        baseline = self.resize({k: v.clone() for k, v in source.items()})
        shape = source["label"].shape[1:]
        spatial = RandAffined(KEYS, prob=0.3, rotate_range=0.05,
                              translate_range=tuple(0.015 * n for n in shape),
                              scale_range=(0.05, 0.05),
                              mode=("bilinear", "bilinear", "bilinear", "nearest"),
                              padding_mode="zeros")
        chosen, fallback, attempts = baseline, True, 0
        for attempts in range(1, self.retries + 1):
            spatial.set_random_state(seed=int(rng.randint(2**31)))
            candidate = self.resize(spatial({k: v.clone() for k, v in source.items()}))
            if retained(baseline["label"], candidate["label"], self.min_retention):
                chosen, fallback = candidate, False
                break
        # Keep the existing rare-view noise policy; no smoothing/grid/shear.
        noise = RandGaussianNoised(["image"], prob=0.3)
        noise.set_random_state(seed=int(rng.randint(2**31)))
        chosen = self.normalize(noise(chosen))
        before, after = counts(baseline["label"]), counts(chosen["label"])
        positive = before > 0
        ratio = float((after[positive] / before[positive]).min()) if positive.any() else 1.0
        return chosen, dict(aug_crop=cropped, rare_aug_fallback=fallback,
                            rare_retention_ratio=ratio, rare_aug_attempts=attempts)


def choose_text2(original, training, cropped, drop_probability, rng):
    if not training:
        return original, False
    if cropped:
        return CROP_TEXT, False
    if drop_probability > 0 and rng.uniform() < drop_probability:
        return NEUTRAL_TEXT, True
    return original, False
