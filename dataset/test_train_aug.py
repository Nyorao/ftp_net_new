from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

import dataset.train_aug as train_aug
from dataset.dataset_frequency_text import MultiEpochsDataLoader, Spider_dataset
from dataset.strong_aug import strong_intensity
from preprocess.gen_frequency import extract_frequency_logic

SHAPE = (150, 100)  # rows, columns
LABELED = 4


class FakeTokenizer:
    def __call__(self, text, max_length, **kwargs):
        ids = torch.full((1, max_length), len(text))
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("spine")
    rng = np.random.RandomState(0)
    label = np.zeros(SHAPE, np.uint8)
    for k in range(9):  # L5 at the bottom, T9 at the top
        bottom = 138 - 14 * k
        label[bottom - 9:bottom, 30:60] = k + 1
        label[bottom:bottom + 3, 30:60] = 11 + k
    label[:, 65:72] = 10
    for split in ("train", "valid"):
        for name in ("image", "label", "low_frequency", "high_frequency", "text"):
            (root / split / name).mkdir(parents=True)
        for i in range(8):
            image = np.clip(60 + 6 * label + rng.normal(0, 8, SHAPE), 0, 255).astype(np.uint8)
            lf, hf = extract_frequency_logic(image, "haar")
            views = dict(image=image, label=label, low_frequency=lf, high_frequency=hf)
            for name, view in views.items():
                Image.fromarray(np.asarray(view)).save(root / split / name / f"{i}.png")
            (root / split / "text" / f"{i}.txt").write_text("An MR image of a spine.")
    return root


def build(root, mode="train", **kwargs):
    with patch("dataset.dataset_frequency_text.AutoTokenizer",
               SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer())):
        return Spider_dataset(str(root), mode, 64, tokenizer="", text_length=8,
                              labeled_count=LABELED, **kwargs)


@pytest.mark.parametrize("label_grid, mode", [("legacy", "nearest"), ("exact", "nearest-exact")])
def test_label_grid_reaches_every_training_resize(root, label_grid, mode):
    ds = build(root, label_grid=label_grid, augmentation={"rare_preserve": True})
    modes = [t.mode[0] for rare in (False, True) for t in ds.image_transform([64, 64], rare).transforms
             if type(t).__name__ == "Resized" and "label" in t.keys]
    assert modes == [mode, mode]
    assert ds.rare_preserver.resize.transforms[0].mode[-1] == mode


def test_validation_labels_stay_native(root):
    sample = build(root, "valid", label_grid="exact", train_aug="v2")[0]
    assert sample["label"].shape == (1, SHAPE[1], SHAPE[0])
    assert sample["image"].shape == (1, 64, 64)


def test_identity_equals_validation_preprocessing(root):
    ds = build(root, train_aug="v2", label_grid="exact")
    with patch.object(train_aug, "SPATIAL_PROB", 0), \
            patch.object(train_aug, "random_intensity", lambda image, rng: image):
        train = ds[0]
    paths = {k: str(root / "train" / d / "0.png") for k, d in
             dict(image="image", lf="low_frequency", hf="high_frequency", label="label").items()}
    valid = build(root, "valid").image_transform([64, 64])(paths)
    for key in ("image", "lf", "hf"):
        assert torch.allclose(train[key], valid[key].as_tensor(), atol=1e-3)
    exact = F.interpolate(valid["label"].as_tensor()[None], size=(64, 64), mode="nearest-exact")[0]
    assert torch.equal(train["label"], exact.int())


def test_legacy_label_grid_under_v2():
    label = np.random.RandomState(0).randint(0, 20, (640, 333)).astype(np.uint8)
    for grid, mode in (("legacy", "nearest"), ("exact", "nearest-exact")):
        mine = train_aug.warp_label(label, np.eye(2), np.zeros(2), (224, 224), grid)
        ref = F.interpolate(torch.from_numpy(label)[None, None].float(), size=(224, 224), mode=mode)[0, 0]
        assert (mine == ref.numpy()).mean() > 0.99  # float rounding at exact pixel borders only


def test_image_and_label_move_together():
    rng = np.random.RandomState(3)
    yy, xx = np.mgrid[:300, :200]
    label = (((yy - 140) / 60) ** 2 + ((xx - 90) / 40) ** 2 < 1).astype(np.uint8)
    for _ in range(5):
        matrix, shift = train_aug.random_affine(label.shape, rng)
        image = train_aug.warp_images([label * 100], matrix, shift, (128, 128), [0.0])[0].numpy()
        warped = train_aug.warp_label(label, matrix, shift, (128, 128), "exact")
        assert ((image > 50) != warped).sum() <= 0.01 * warped.sum()


def test_visible_fraction_and_guard():
    label = np.zeros((100, 200), np.uint8)
    label[40:60, :10] = 1
    label[40:60, 100:120] = 2
    shifted = np.eye(2), np.array([0.0, 5.0])  # the view starts 5 px later: half of class 1 is gone
    assert train_aug.visible_fraction(label, *shifted, (100, 200)) == pytest.approx(0.5)
    aug = train_aug.TrainAugV2((100, 200), "exact")
    with patch.object(train_aug, "random_affine", lambda shape, rng: shifted), \
            patch.object(train_aug, "SPATIAL_PROB", 1):
        assert np.array_equal(aug.sample_affine(label, True, np.random)[1], np.zeros(2))
        assert np.array_equal(aug.sample_affine(label, False, np.random)[1], shifted[1])


def test_v2_uses_no_hidden_labels(root):
    assert build(root).rare_flags.all()  # legacy scans everything
    ds = build(root, train_aug="v2")
    assert ds.rare_indices == list(range(LABELED))
    with patch.object(train_aug, "visible_fraction", side_effect=AssertionError("hidden GT used")):
        for i in range(LABELED, 8):
            ds[i]


def epochs(root, seed, workers, augmentation=None):
    ds = build(root, train_aug="v2", label_grid="exact", augmentation=augmentation)
    torch.manual_seed(seed)
    loader = MultiEpochsDataLoader(ds, batch_sampler=torch.utils.data.BatchSampler(range(8), 2, False),
                                   num_workers=workers)
    return [[batch for batch in loader] for _ in range(2)]


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("augmentation", [None, {"rare_preserve": True, "text2_dropout": 0.5}])
def test_v2_is_reproducible(root, workers, augmentation):
    first, again, other = (epochs(root, seed, workers, augmentation) for seed in (1, 1, 2))
    for e in range(2):
        for a, b in zip(first[e], again[e]):
            assert all(torch.equal(a[k], b[k]) for k in ("image", "lf", "hf", "label"))
            assert torch.equal(a["text"]["input_ids2"], b["text"]["input_ids2"])
    images = [torch.cat([b["image"] for b in run]) for run in (first[0], first[1], other[0])]
    # The rare-preserving path leaves about half of its samples unaugmented.
    fresh = range(LABELED if augmentation else 0, 8)
    assert not any(torch.equal(images[0][i], images[j][i]) for j in (1, 2) for i in fresh)


def test_mismatched_frequency_files_are_rejected(root, tmp_path):
    paths = dict(image=root / "train/image/0.png", lf=root / "train/low_frequency/0.png",
                 hf=root / "train/low_frequency/0.png")
    with pytest.raises(ValueError, match="gen_frequency"):
        train_aug.check_frequency_files(paths)


def test_strong_intensity():
    views = [torch.randn(16, 1, 48, 48) for _ in range(3)]
    copies = [v.clone() for v in views]
    a = strong_intensity(*views, generator=torch.Generator().manual_seed(0))
    b = strong_intensity(*views, generator=torch.Generator().manual_seed(0))
    for view, copy, x, y in zip(views, copies, a, b):
        assert torch.equal(view, copy) and torch.equal(x, y)
        assert x.shape == view.shape and x.isfinite().all()
    gain = (a[0] - views[0]).abs().mean((1, 2, 3))
    assert gain.unique().numel() > 8  # per-sample parameters
    flat = strong_intensity(*[torch.zeros(4, 1, 16, 16)] * 3)
    assert all(v.isfinite().all() for v in flat)


def test_strong_intensity_keeps_geometry():
    step = torch.zeros(32, 1, 64, 64)
    step[..., 32:] = 1
    image, _, _ = strong_intensity(step, step, step, torch.Generator().manual_seed(0))
    profile = image.mean((1, 2))  # noise averages out over rows
    assert ((profile[:, 1:] - profile[:, :-1]).argmax(1) == 31).all()
