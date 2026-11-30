import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
import SimpleITK as sitk

from benchmarks.recent_ssl.common import SpineSegSliceDataset
from benchmarks.recent_ssl.spineseg_evaluation import infer_spineseg_alignment
from evaluation3d.pipeline import find_slice_axis


ROOT = Path(os.environ.get("FTPNET_SPINESEG_ROOT", "/data/zhp/dateset_spine copy/spineseg"))
pytestmark = pytest.mark.skipif(not ROOT.is_dir(),
                                reason="SpineSeg dataset not found; set FTPNET_SPINESEG_ROOT")


def test_spineseg_name_mapping_and_labels() -> None:
    dataset = SpineSegSliceDataset(ROOT / "slice_png", "train", 224)
    assert len(dataset) == 1740
    assert dataset.label_path("Case001_00_15.png").name == "mask_case001_00_15.png"
    sample = dataset[0]
    assert sample["image"].shape == (1, 224, 224)
    assert sample["label"].shape == (224, 224)
    assert 0 <= int(sample["label"].min()) <= int(sample["label"].max()) < 20


def test_spineseg_case_boundary_split_covers_all_classes() -> None:
    dataset = SpineSegSliceDataset(ROOT / "slice_png", "train", 224)
    assert dataset.names[692].startswith("Case055_")
    assert dataset.names[693].startswith("Case056_")
    values: set[int] = set()
    for name in dataset.names[:693]:
        values.update(np.unique(np.asarray(Image.open(dataset.label_path(name)))).tolist())
    assert values == set(range(20))


def test_spineseg_png_nifti_alignment_is_exact() -> None:
    reference_path = ROOT / "nii/test/label/mask_case144.nii.gz"
    reference = sitk.GetArrayFromImage(sitk.ReadImage(str(reference_path)))
    axis = find_slice_axis(reference.shape)
    transform, reverse = infer_spineseg_alignment(
        "Case144", reference.shape[axis], ROOT / "slice_png/test/label", reference, axis
    )
    assert transform == "flip_ud"
    assert reverse is False
