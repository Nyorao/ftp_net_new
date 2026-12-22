"""``train_aug: v2``: one augmentation pipeline for all training slices.

Order: intensity (native 8-bit slice) -> Haar low/high-frequency views recomputed
from the augmented slice -> one resampling of image/lf/hf/label onto the network
grid -> per-channel z-score. With the identity transform the result equals the
validation preprocessing (bicubic, half-pixel centres, no anti-aliasing).
There are no flips: levels are identified by their order along the spine.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from preprocess.gen_frequency import extract_frequency_logic

SPATIAL_PROB = 0.8
ROTATE_DEGREES = 10.0
SCALE = 0.15
TRANSLATE = 0.05  # fraction of each image side
MIN_VISIBLE = 0.7  # labeled slices: every present class keeps this share in view
RETRIES = 10


def read_slice(path):
    """[x, y] array, the axis order of MONAI's PILReader."""
    return np.array(Image.open(path)).T


def random_intensity(image, rng):
    """uint8 [x, y] -> uint8. Global linear brightness/contrast is left out on
    purpose: the per-image z-score would undo it."""
    x = torch.from_numpy(image.astype(np.float32) / 255)[None, None]
    size = x.shape[2:]
    if rng.uniform() < 0.3:  # coil bias field: smooth multiplicative, about +-10-30 %
        field = torch.from_numpy(rng.normal(0, rng.uniform(0.1, 0.3), (1, 1, 4, 4)).astype(np.float32))
        x = x * F.interpolate(field, size=size, mode="bicubic", align_corners=True).exp()
        x = x / max(float(x.max()), 1.0)
    if rng.uniform() < 0.5:  # tissue contrast: gamma on the image or on its inverse
        gamma = float(np.exp(rng.uniform(np.log(0.7), np.log(1.5))))
        x = x.clamp(0, 1)
        x = 1 - (1 - x) ** gamma if rng.uniform() < 0.5 else x ** gamma
    if rng.uniform() < 0.25:  # lower acquisition resolution, independent per axis
        low = [max(1, int(round(n * rng.uniform(0.5, 1)))) for n in size]
        x = F.interpolate(F.interpolate(x, size=low, mode="area"), size=size, mode="bicubic")
    x = x[0, 0].numpy()
    if rng.uniform() < 0.3:
        x = x + rng.normal(0, rng.uniform(0.01, 0.03), x.shape)
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


def random_affine(shape, rng):
    """Output -> input map in native pixels about the centre: (2x2 matrix, shift)."""
    angle = np.deg2rad(rng.uniform(-ROTATE_DEGREES, ROTATE_DEGREES))
    zoom = rng.uniform(1 - SCALE, 1 + SCALE)
    c, s = np.cos(angle), np.sin(angle)
    shift = rng.uniform(-TRANSLATE, TRANSLATE, 2) * shape
    return np.array([[c, -s], [s, c]]) / zoom, shift


def output_grid(size, offset=0.5):
    """Output pixel positions in [-1, 1]; offset 0.5 = pixel centres."""
    axes = [2 * (np.arange(n) + offset) / n - 1 for n in size]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1)


def warp_label(label, matrix, shift, size, label_grid):
    # Continuous coordinates where pixel i covers [i, i + 1): floor() is then
    # "nearest-exact" for pixel centres and legacy "nearest" for pixel corners.
    half = np.array(label.shape) / 2
    grid = output_grid(size, 0.5 if label_grid == "exact" else 0.0)
    index = np.floor((grid * half) @ matrix.T + shift + half + 1e-6).astype(np.int64)
    inside = ((index >= 0) & (index < label.shape)).all(-1)
    index = np.where(inside[..., None], index, 0)
    return np.where(inside, label[index[..., 0], index[..., 1]], 0)


def warp_images(images, matrix, shift, size, fills):
    """Bicubic; positions outside the slice get the per-channel fill value."""
    half = np.array(images[0].shape) / 2
    grid = ((output_grid(size) * half) @ matrix.T + shift) / half
    inside = torch.from_numpy((np.abs(grid) <= 1).all(-1))
    stack = torch.from_numpy(np.stack(images).astype(np.float32))[None]
    grid = torch.from_numpy(grid[None, ..., ::-1].astype(np.float32).copy())  # (last, first) axis order
    out = F.grid_sample(stack, grid, mode="bicubic", padding_mode="border", align_corners=False)[0]
    return torch.where(inside, out, torch.tensor(fills, dtype=torch.float32)[:, None, None])


def visible_fraction(label, matrix, shift, size):
    """Smallest in-view share over the foreground classes present in ``label``."""
    half = np.array(label.shape) / 2
    reference = warp_label(label, np.eye(2), np.zeros(2), size, "exact")
    foreground = reference > 0
    if not foreground.any():
        return 1.0
    points = output_grid(size)[foreground] * half
    inside = (np.abs((points - shift) @ np.linalg.inv(matrix).T) < half).all(-1)
    classes = reference[foreground].astype(np.int64)
    total = np.bincount(classes)
    return float((np.bincount(classes, inside)[total > 0] / total[total > 0]).min())


class TrainAugV2:
    def __init__(self, image_size, label_grid):
        self.size = tuple(image_size)
        self.label_grid = label_grid

    def sample_affine(self, label, labeled, rng):
        identity = np.eye(2), np.zeros(2)
        if rng.uniform() >= SPATIAL_PROB:
            return identity
        for _ in range(RETRIES):
            matrix, shift = random_affine(label.shape, rng)
            # Only labeled slices may be checked: hidden GT must not steer training.
            if not labeled or visible_fraction(label, matrix, shift, self.size) >= MIN_VISIBLE:
                return matrix, shift
        return identity

    def __call__(self, paths, labeled, rng):
        image = random_intensity(read_slice(paths["image"]), rng)
        label = read_slice(paths["label"])
        # Same code and [y, x] orientation as the preprocessing script.
        lf, hf = (np.asarray(view).T for view in extract_frequency_logic(image.T, "haar"))
        matrix, shift = self.sample_affine(label, labeled, rng)
        # Outside the field of view: air (0) and its flat high-frequency response.
        out = warp_images([image, lf, hf], matrix, shift, self.size, [0.0, 0.0, float(np.median(hf))])
        std = out.std(dim=(1, 2), keepdim=True, unbiased=False)
        out = (out - out.mean(dim=(1, 2), keepdim=True)) / torch.where(std > 0, std, 1.0)
        label = warp_label(label, matrix, shift, self.size, self.label_grid)
        return dict(image=out[:1].clone(), lf=out[1:2].clone(), hf=out[2:].clone(),
                    label=torch.from_numpy(label[None].astype(np.float32)))


def check_frequency_files(paths):
    """v2 recomputes lf/hf while validation reads them from disk: both must match."""
    views = extract_frequency_logic(np.array(Image.open(paths["image"]).convert("L")), "haar")
    for key, view in zip(("lf", "hf"), views):
        stored, expected = (np.asarray(v.resize((224, 224), Image.BICUBIC), np.float64).ravel()
                            for v in (Image.open(paths[key]).convert("L"), view))
        if expected.std() > 0 and not np.corrcoef(stored, expected)[0, 1] > 0.9:
            raise ValueError(f"train_aug v2 needs Haar views as made by preprocess/gen_frequency.py; "
                             f"{paths[key]} differs")
