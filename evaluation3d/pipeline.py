"""Validated PNG-to-MHA reconstruction and physical-space evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import math

import numpy as np
from PIL import Image
import SimpleITK as sitk
from medpy import metric

from .naming import SliceName, SliceNameError, collect_prediction_slices


class ReconstructionError(RuntimeError):
    """Raised when 2D predictions cannot form an unambiguous 3D volume."""


@dataclass(frozen=True)
class ClassMetrics:
    case: str
    class_id: int
    status: str
    gt_voxels: int
    pred_voxels: int
    dice: float | None
    hd95: float | None
    jaccard: float | None
    asd: float | None


def _finite_mean(values: Iterable[float | None]) -> float | None:
    usable = [float(value) for value in values if value is not None and math.isfinite(value)]
    return sum(usable) / len(usable) if usable else None


def find_slice_axis(array_shape: tuple[int, ...]) -> int:
    """Return the unique shortest array axis used by the legacy preprocessing."""

    if len(array_shape) != 3:
        raise ReconstructionError(f"Expected a 3D reference, got shape {array_shape}")
    shortest = min(array_shape)
    axes = [axis for axis, size in enumerate(array_shape) if size == shortest]
    if len(axes) != 1:
        raise ReconstructionError(
            f"Cannot infer slice axis from shape {array_shape}: shortest axis is not unique"
        )
    return axes[0]


def legacy_requires_vertical_flip(reference: np.ndarray) -> bool:
    """Match the orientation rule in ``utils/png2mha_evaluate_order.py``.

    Prediction PNGs have already passed through ``utils.test_slice``. The
    legacy reconstruction flips them only when the mean array-axis-0 position
    of class 1 is below that of class 3.
    """

    class_one = np.argwhere(reference == 1)
    class_three = np.argwhere(reference == 3)
    if not class_one.size or not class_three.size:
        raise ReconstructionError(
            "Legacy orientation requires both class 1 and class 3 in the reference"
        )
    return bool(class_one[:, 0].mean() > class_three[:, 0].mean())


def _target_plane_shape(volume_shape: tuple[int, int, int], axis: int) -> tuple[int, int]:
    return tuple(size for current_axis, size in enumerate(volume_shape) if current_axis != axis)  # type: ignore[return-value]


def reconstruct_case(
    slices: list[SliceName],
    reference_path: str | Path,
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> None:
    """Reconstruct one prediction volume and copy reference spatial metadata."""

    reference_path = Path(reference_path)
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing volume: {output_path}")

    reference_image = sitk.ReadImage(str(reference_path))
    reference = sitk.GetArrayFromImage(reference_image)
    axis = find_slice_axis(reference.shape)
    expected_count = reference.shape[axis]
    if len(slices) != expected_count:
        raise ReconstructionError(
            f"{reference_path.stem!r}: reference expects {expected_count} slices on "
            f"axis {axis}, but predictions contain {len(slices)}"
        )

    if any(item.case != reference_path.stem for item in slices):
        cases = sorted({item.case for item in slices})
        raise ReconstructionError(
            f"Reference {reference_path.stem!r} received slices for cases {cases}"
        )

    flip_vertical = legacy_requires_vertical_flip(reference)
    plane_shape = _target_plane_shape(reference.shape, axis)
    prediction = np.zeros(reference.shape, dtype=np.uint8)

    for item in slices:
        plane = np.asarray(Image.open(item.path).convert("L"), dtype=np.uint8)
        if plane.shape != plane_shape:
            raise ReconstructionError(
                f"{item.path.name}: shape {plane.shape} does not match reference "
                f"plane shape {plane_shape} on axis {axis}"
            )
        if flip_vertical:
            plane = np.flipud(plane)

        selector = [slice(None)] * 3
        selector[axis] = item.index
        prediction[tuple(selector)] = plane

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_image = sitk.GetImageFromArray(prediction)
    output_image.CopyInformation(reference_image)
    sitk.WriteImage(output_image, str(output_path))

def reconstruct_all(
    prediction_dir: str | Path,
    reference_dir: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> int:
    """Validate all cases before reconstructing any output volumes."""

    grouped = collect_prediction_slices(prediction_dir)
    reference_dir = Path(reference_dir)
    output_dir = Path(output_dir)
    references = sorted(reference_dir.glob("*.mha"))
    if not references:
        raise FileNotFoundError(f"No .mha references found in {reference_dir}")

    reference_cases = {path.stem for path in references}
    prediction_cases = set(grouped)
    if reference_cases != prediction_cases:
        raise SliceNameError(
            "Prediction/reference case mismatch: "
            f"missing_predictions={sorted(reference_cases - prediction_cases)}, "
            f"unexpected_predictions={sorted(prediction_cases - reference_cases)}"
        )

    for reference_path in references:
        reconstruct_case(
            grouped[reference_path.stem],
            reference_path,
            output_dir / reference_path.name,
            overwrite=overwrite,
        )
    return len(references)


def calculate_class_metrics(
    case: str,
    class_id: int,
    prediction: np.ndarray,
    reference: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> ClassMetrics:
    pred_mask = prediction == class_id
    gt_mask = reference == class_id
    pred_voxels = int(pred_mask.sum())
    gt_voxels = int(gt_mask.sum())

    if not gt_voxels and not pred_voxels:
        return ClassMetrics(
            case, class_id, "both_empty", 0, 0, None, None, None, None
        )
    if not gt_voxels:
        return ClassMetrics(
            case, class_id, "false_positive", 0, pred_voxels, 0.0, None, 0.0, None
        )
    if not pred_voxels:
        return ClassMetrics(
            case, class_id, "missing_prediction", gt_voxels, 0, 0.0, None, 0.0, None
        )

    intersection = int(np.logical_and(pred_mask, gt_mask).sum())
    union = pred_voxels + gt_voxels - intersection

    # Surface distances are unchanged when both masks are cropped to their
    # joint bounding box with a one-voxel zero-valued margin. This avoids a
    # full-volume distance transform for every class in large anisotropic MHA
    # files (some current cases contain more than 14 million voxels).
    distance_pred, distance_gt = _crop_to_joint_foreground(pred_mask, gt_mask)

    return ClassMetrics(
        case=case,
        class_id=class_id,
        status="ok",
        gt_voxels=gt_voxels,
        pred_voxels=pred_voxels,
        dice=float(2 * intersection / (pred_voxels + gt_voxels)),
        hd95=float(
            metric.binary.hd95(
                distance_pred,
                distance_gt,
                voxelspacing=spacing_zyx,
                connectivity=1,
            )
        ),
        jaccard=float(intersection / union),
        asd=float(
            metric.binary.asd(
                distance_pred,
                distance_gt,
                voxelspacing=spacing_zyx,
                connectivity=1,
            )
        ),
    )


def _crop_to_joint_foreground(
    prediction: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    foreground = np.logical_or(prediction, reference)
    coordinates = np.nonzero(foreground)
    if not coordinates[0].size:
        raise ValueError("Cannot crop two empty masks")

    crop = tuple(
        slice(
            max(0, int(axis_coordinates.min()) - 1),
            min(size, int(axis_coordinates.max()) + 2),
        )
        for axis_coordinates, size in zip(coordinates, foreground.shape)
    )
    return prediction[crop], reference[crop]


def evaluate_all(
    prediction_dir: str | Path,
    reference_dir: str | Path,
    *,
    num_classes: int = 20,
) -> dict[str, object]:
    """Return per-class metrics and their class-macro mean."""

    prediction_dir = Path(prediction_dir)
    reference_dir = Path(reference_dir)
    references = sorted(reference_dir.glob("*.mha"))
    if not references:
        raise FileNotFoundError(f"No .mha references found in {reference_dir}")

    rows: list[ClassMetrics] = []
    for reference_path in references:
        prediction_path = prediction_dir / reference_path.name
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Missing reconstructed prediction: {prediction_path}")

        reference_image = sitk.ReadImage(str(reference_path))
        prediction_image = sitk.ReadImage(str(prediction_path))
        reference = sitk.GetArrayFromImage(reference_image)
        prediction = sitk.GetArrayFromImage(prediction_image)
        if prediction.shape != reference.shape:
            raise ValueError(
                f"{reference_path.name}: prediction shape {prediction.shape} != "
                f"reference shape {reference.shape}"
            )

        unknown_reference = sorted(
            int(value) for value in np.unique(reference) if not 0 <= int(value) < num_classes
        )
        unknown_prediction = sorted(
            int(value) for value in np.unique(prediction) if not 0 <= int(value) < num_classes
        )
        if unknown_reference or unknown_prediction:
            raise ValueError(
                f"{reference_path.name}: labels outside [0, {num_classes}): "
                f"reference={unknown_reference}, prediction={unknown_prediction}"
            )

        # SimpleITK spacing is (x, y, z); NumPy arrays are indexed (z, y, x).
        spacing_zyx = tuple(reversed(reference_image.GetSpacing()))
        case_rows = [
            calculate_class_metrics(
                reference_path.stem,
                class_id,
                prediction,
                reference,
                spacing_zyx,
            )
            for class_id in range(1, num_classes)
        ]
        rows.extend(case_rows)

    class_summaries = [
        {
            "class_id": class_id,
            **_summarize_rows(
                [row for row in rows if row.class_id == class_id]
            ),
        }
        for class_id in range(1, num_classes)
    ]

    mean = {
        metric_name: _finite_mean(
            summary[metric_name]  # type: ignore[arg-type]
            for summary in class_summaries
        )
        for metric_name in ("dice", "hd95", "jaccard", "asd")
    }

    return {
        "classes": class_summaries,
        "mean": mean,
        "case_count": len(references),
    }


def _summarize_rows(rows: list[ClassMetrics]) -> dict[str, int | float | None]:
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
