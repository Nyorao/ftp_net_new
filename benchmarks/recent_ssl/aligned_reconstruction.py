"""Deterministic Spider PNG-to-MHA reconstruction for evaluation only.

The slice PNG exporter did not persist its orientation transform.  We recover
that transform by aligning the saved ground-truth PNG stack to the original
ground-truth MHA.  This is strictly an evaluation operation: prediction and
checkpoint selection do not consume test labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import SimpleITK as sitk

from evaluation3d.naming import collect_prediction_slices
from evaluation3d.pipeline import ReconstructionError, find_slice_axis


Transform = Callable[[np.ndarray], np.ndarray]


TRANSFORMS: dict[str, Transform] = {
    "identity": lambda array: array,
    "flip_ud": np.flipud,
    "flip_lr": np.fliplr,
    "flip_both": lambda array: np.flipud(np.fliplr(array)),
}


def infer_case_alignment(
    case: str,
    count: int,
    label_png_dir: Path,
    reference: np.ndarray,
    axis: int,
) -> tuple[str, bool]:
    """Return (in-plane transform, reverse slice order) with exact GT match."""

    label_slices = []
    for index in range(count):
        path = label_png_dir / f"{case}_{index:02d}_{count}.png"
        if not path.is_file():
            # Some datasets do not zero-pad the slice index.
            path = label_png_dir / f"{case}_{index}_{count}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing ground-truth slice for alignment: {path}")
        label_slices.append(np.asarray(Image.open(path), dtype=np.uint8))

    exact: list[tuple[str, bool]] = []
    scores: list[tuple[int, str, bool]] = []
    for name, transform in TRANSFORMS.items():
        for reverse in (False, True):
            mismatch = 0
            for output_index in range(count):
                source_index = count - 1 - output_index if reverse else output_index
                plane = transform(label_slices[source_index])
                target = np.take(reference, output_index, axis=axis)
                if plane.shape != target.shape:
                    mismatch += int(target.size + plane.size)
                else:
                    mismatch += int(np.count_nonzero(plane != target))
            scores.append((mismatch, name, reverse))
            if mismatch == 0:
                exact.append((name, reverse))

    if not exact:
        best = sorted(scores)[:3]
        raise ReconstructionError(f"{case}: no exact PNG/MHA alignment; best candidates={best}")
    # Symmetric/background-only planes can make multiple candidates exact.
    # If the full stack remains tied, prefer the least invasive transform.
    preference = {
        ("identity", False): 0,
        ("flip_ud", False): 1,
        ("flip_lr", False): 2,
        ("flip_both", False): 3,
        ("identity", True): 4,
        ("flip_ud", True): 5,
        ("flip_lr", True): 6,
        ("flip_both", True): 7,
    }
    return min(exact, key=preference.__getitem__)


def reconstruct_all_aligned(
    prediction_dir: str | Path,
    data_root: str | Path,
    split: str,
    output_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, dict[str, object]]:
    prediction_dir = Path(prediction_dir)
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    grouped = collect_prediction_slices(prediction_dir)
    reference_dir = data_root.parent / "mha" / split / "label"
    label_png_dir = data_root / split / "label"
    references = sorted(reference_dir.glob("*.mha"))
    if {path.stem for path in references} != set(grouped):
        raise ReconstructionError("Prediction and reference case sets do not match")

    alignments: dict[str, dict[str, object]] = {}
    for reference_path in references:
        case = reference_path.stem
        items = grouped[case]
        reference_image = sitk.ReadImage(str(reference_path))
        reference = sitk.GetArrayFromImage(reference_image)
        axis = find_slice_axis(reference.shape)
        count = reference.shape[axis]
        if len(items) != count:
            raise ReconstructionError(f"{case}: expected {count} slices, got {len(items)}")
        transform_name, reverse = infer_case_alignment(case, count, label_png_dir, reference, axis)
        transform = TRANSFORMS[transform_name]
        prediction = np.zeros(reference.shape, dtype=np.uint8)
        for output_index in range(count):
            source_index = count - 1 - output_index if reverse else output_index
            plane = np.asarray(Image.open(items[source_index].path).convert("L"), dtype=np.uint8)
            plane = transform(plane)
            selector = [slice(None)] * 3
            selector[axis] = output_index
            prediction[tuple(selector)] = plane
        output_path = output_dir / reference_path.name
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite {output_path}")
        output_dir.mkdir(parents=True, exist_ok=True)
        prediction_image = sitk.GetImageFromArray(prediction)
        prediction_image.CopyInformation(reference_image)
        sitk.WriteImage(prediction_image, str(output_path))
        alignments[case] = {"transform": transform_name, "reverse_slice_order": reverse, "axis": axis}
    return alignments

