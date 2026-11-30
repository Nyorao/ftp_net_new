"""Exact PNG-to-NIfTI reconstruction and physical evaluation for SpineSeg."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
import SimpleITK as sitk

from evaluation3d.naming import collect_prediction_slices
from evaluation3d.pipeline import (
    ClassMetrics,
    ReconstructionError,
    calculate_class_metrics,
    find_slice_axis,
)


TRANSFORMS = {
    "identity": lambda array: array,
    "flip_ud": np.flipud,
    "flip_lr": np.fliplr,
    "flip_both": lambda array: np.flipud(np.fliplr(array)),
}


def _case_from_reference(path: Path) -> str:
    name = path.name.lower()
    if not name.startswith("mask_case") or not name.endswith(".nii.gz"):
        raise ReconstructionError(f"Unsupported SpineSeg label name: {path.name}")
    number = name[len("mask_case") : -len(".nii.gz")]
    if not number.isdigit():
        raise ReconstructionError(f"Cannot parse SpineSeg case number: {path.name}")
    return f"Case{number}"


def _label_png_path(label_dir: Path, case: str, index: int, count: int) -> Path:
    base = f"mask_{case.lower()}"
    padded = label_dir / f"{base}_{index:02d}_{count}.png"
    if padded.is_file():
        return padded
    plain = label_dir / f"{base}_{index}_{count}.png"
    if plain.is_file():
        return plain
    raise FileNotFoundError(f"Missing SpineSeg label slice: {padded}")


def infer_spineseg_alignment(
    case: str, count: int, label_dir: Path, reference: np.ndarray, axis: int
) -> tuple[str, bool]:
    labels = [
        np.asarray(Image.open(_label_png_path(label_dir, case, index, count)), dtype=np.uint8)
        for index in range(count)
    ]
    exact: list[tuple[str, bool]] = []
    scored: list[tuple[int, str, bool]] = []
    for transform_name, transform in TRANSFORMS.items():
        for reverse in (False, True):
            mismatch = 0
            for output_index in range(count):
                source_index = count - 1 - output_index if reverse else output_index
                plane = transform(labels[source_index])
                target = np.take(reference, output_index, axis=axis)
                if plane.shape != target.shape:
                    mismatch += int(plane.size + target.size)
                else:
                    mismatch += int(np.count_nonzero(plane != target))
            scored.append((mismatch, transform_name, reverse))
            if mismatch == 0:
                exact.append((transform_name, reverse))
    if not exact:
        raise ReconstructionError(
            f"{case}: no exact SpineSeg PNG/NIfTI alignment; best={sorted(scored)[:3]}"
        )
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


def reconstruct_spineseg_aligned(
    prediction_dir: str | Path,
    data_root: str | Path,
    split: str,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    reference_dir: str | Path | None = None,
    label_png_dir: str | Path | None = None,
) -> dict[str, dict[str, object]]:
    prediction_dir = Path(prediction_dir)
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    grouped = collect_prediction_slices(prediction_dir)
    reference_dir = (
        Path(reference_dir)
        if reference_dir is not None
        else data_root.parent / "nii" / split / "label"
    )
    references = sorted(reference_dir.glob("*.nii.gz"))
    reference_by_case = {_case_from_reference(path): path for path in references}
    if set(reference_by_case) != set(grouped):
        raise ReconstructionError(
            "SpineSeg prediction/reference case mismatch: "
            f"missing={sorted(set(reference_by_case) - set(grouped))}, "
            f"unexpected={sorted(set(grouped) - set(reference_by_case))}"
        )

    alignments: dict[str, dict[str, object]] = {}
    label_dir = Path(label_png_dir) if label_png_dir is not None else data_root / split / "label"
    output_dir.mkdir(parents=True, exist_ok=True)
    for case, reference_path in sorted(reference_by_case.items()):
        reference_image = sitk.ReadImage(str(reference_path))
        reference = sitk.GetArrayFromImage(reference_image)
        axis = find_slice_axis(reference.shape)
        count = reference.shape[axis]
        items = grouped[case]
        if len(items) != count:
            raise ReconstructionError(f"{case}: expected {count} slices, got {len(items)}")
        transform_name, reverse = infer_spineseg_alignment(
            case, count, label_dir, reference, axis
        )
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
        output_image = sitk.GetImageFromArray(prediction)
        output_image.CopyInformation(reference_image)
        sitk.WriteImage(output_image, str(output_path))
        alignments[case] = {
            "reference": reference_path.name,
            "transform": transform_name,
            "reverse_slice_order": reverse,
            "axis": axis,
        }
    return alignments


def _finite_mean(values: Iterable[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(value)]
    return sum(finite) / len(finite) if finite else None


def _summarize(rows: list[ClassMetrics]) -> dict[str, int | float | None]:
    return {
        "evaluated_pairs": sum(row.status != "both_empty" for row in rows),
        "both_empty_pairs": sum(row.status == "both_empty" for row in rows),
        "false_positive_pairs": sum(row.status == "false_positive" for row in rows),
        "missing_prediction_pairs": sum(row.status == "missing_prediction" for row in rows),
        "dice": _finite_mean(row.dice for row in rows),
        "hd95": _finite_mean(row.hd95 for row in rows),
        "jaccard": _finite_mean(row.jaccard for row in rows),
        "asd": _finite_mean(row.asd for row in rows),
    }


def evaluate_spineseg_nifti(
    prediction_dir: str | Path, reference_dir: str | Path, *, num_classes: int = 20
) -> dict[str, object]:
    prediction_dir = Path(prediction_dir)
    reference_dir = Path(reference_dir)
    references = sorted(reference_dir.glob("*.nii.gz"))
    if not references:
        raise FileNotFoundError(f"No SpineSeg NIfTI references found in {reference_dir}")
    rows: list[ClassMetrics] = []
    for reference_path in references:
        prediction_path = prediction_dir / reference_path.name
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Missing reconstructed prediction: {prediction_path}")
        reference_image = sitk.ReadImage(str(reference_path))
        prediction_image = sitk.ReadImage(str(prediction_path))
        reference = sitk.GetArrayFromImage(reference_image)
        prediction = sitk.GetArrayFromImage(prediction_image)
        if reference.shape != prediction.shape:
            raise ValueError(f"{reference_path.name}: shape mismatch {reference.shape}/{prediction.shape}")
        invalid_reference = np.unique(reference[(reference < 0) | (reference >= num_classes)])
        invalid_prediction = np.unique(prediction[(prediction < 0) | (prediction >= num_classes)])
        if invalid_reference.size or invalid_prediction.size:
            raise ValueError(
                f"{reference_path.name}: labels outside [0,{num_classes}): "
                f"reference={invalid_reference.tolist()} prediction={invalid_prediction.tolist()}"
            )
        spacing_zyx = tuple(reversed(reference_image.GetSpacing()))
        case = _case_from_reference(reference_path)
        rows.extend(
            calculate_class_metrics(
                case, class_id, prediction, reference, spacing_zyx
            )
            for class_id in range(1, num_classes)
        )
    classes = [
        {"class_id": class_id, **_summarize([row for row in rows if row.class_id == class_id])}
        for class_id in range(1, num_classes)
    ]
    mean = {
        metric: _finite_mean(summary[metric] for summary in classes)  # type: ignore[arg-type]
        for metric in ("dice", "hd95", "jaccard", "asd")
    }
    return {"classes": classes, "mean": mean, "case_count": len(references)}
