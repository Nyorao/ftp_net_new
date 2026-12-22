"""Rebuild 2D prediction slices into 3D volumes and evaluate them.

Works for both reference formats used by this project:

* SPIDER: ``<case>.mha`` (also ``.mhd`` / ``.nrrd``)
* MRSpineSeg: ``mask_caseXXX.nii.gz`` (also ``.nii``)

Pipeline
--------
1. Prediction PNGs named ``<case>_<slice index>_<slice count>_pred.png`` (as
   written by ``utils.utils.test_slice``) are grouped per case and checked for
   completeness.
2. For every case the in-plane transform and slice order that map the
   *ground-truth PNG slices* (``DATA_ROOT/<split>/label``) onto the reference
   volume are found by exact voxel-wise matching. The same transform is then
   applied to the predictions, so no dataset-specific orientation rule is
   needed. (``orientation="legacy"`` keeps the old SPIDER class-1/class-3 rule
   for MHA files.)
3. Optional (``postprocess``): small disconnected components of each predicted
   class are removed in 3D (``remove_small_components``; never looks at the GT).
4. Predictions are written with the reference geometry (``CopyInformation``)
   in the reference's own format, and Dice / HD95 / Jaccard / ASD are computed
   per case and class.

Metric conventions are those of the original evaluator, so numbers stay
comparable with earlier runs:

* background (class 0) is excluded;
* GT empty for a class in a case -> that pair is skipped (NaN);
* prediction empty but GT present -> Dice = Jaccard = 0, HD95/ASD = NaN;
* per-class value = mean over cases; ``mean Dice`` = mean over cases of the
  per-case class mean (``class_macro`` reports the mean over classes instead);
* ``spacing="voxel"`` (default) reports HD95/ASD in voxels as the original
  evaluator did; ``spacing="physical"`` uses the reference's spacing (mm).

Usage::

    python -m utils.png2mha_evaluate_order \
        --slice-path OUTPUT_DIR/predictions \
        --label-path /path/to/mha/test/label \
        --label-png-path DATA_ROOT/test/label \
        --output-path OUTPUT_DIR/predictions/volumes
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import SimpleITK as sitk
from medpy import metric
from PIL import Image
from scipy import ndimage

VOLUME_SUFFIXES = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd")
SPACING_MODES = ("physical", "voxel")
ORIENTATIONS = ("auto", "legacy")
PNG_LAYOUTS = ("prediction", "dataset")
# Conservative on purpose: posterior elements of a vertebra are often disconnected
# from its body in thick sagittal slices, and a spinous process is several percent
# of the vertebra. Wrongly dropping a true 2% fragment costs about 0.01 Dice, while
# a stray one already holds ~7% of the surface (0.02 ** (2/3)), enough to set HD95.
POSTPROCESS_MIN_FRACTION = 0.02

_PRED_NAME = re.compile(r"^(?P<case>.+)_(?P<index>\d+)_(?P<count>\d+)_pred\.png$", re.IGNORECASE)
_LABEL_NAME = re.compile(r"^(?P<case>.+)_(?P<index>\d+)_(?P<count>\d+)\.png$", re.IGNORECASE)

# The eight in-plane symmetries of a rectangle (transposes only fit square planes).
TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity": lambda a: a,
    "flip_ud": np.flipud,
    "flip_lr": np.fliplr,
    "rot180": lambda a: np.flipud(np.fliplr(a)),
    "transpose": lambda a: a.T,
    "transpose_flip_ud": lambda a: np.flipud(a.T),
    "transpose_flip_lr": lambda a: np.fliplr(a.T),
    "transpose_rot180": lambda a: np.flipud(np.fliplr(a.T)),
}


# preprocess/mha2png.py converter_mask: SPIDER raw labels -> training labels.
SPIDER_RAW_TO_TRAIN = {100: 10, **{200 + i: 10 + i for i in range(1, 10)}}


def map_spider_raw_labels(array: np.ndarray) -> np.ndarray:
    mapped = array.copy()
    for raw, train in SPIDER_RAW_TO_TRAIN.items():
        mapped[array == raw] = train
    return mapped


class VolumeEvaluationError(RuntimeError):
    """Raised when slices cannot be rebuilt into an unambiguous volume."""


# ----------------------------------------------------------------------------
# Naming helpers
# ----------------------------------------------------------------------------
def volume_stem(path: str | Path) -> str:
    name = Path(path).name
    for suffix in VOLUME_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def case_key(name: str) -> str:
    """Normalise a case name so ``Case001``, ``case001`` and ``mask_case001`` match."""
    key = name.lower()
    return key[len("mask_"):] if key.startswith("mask_") else key


def find_reference_volumes(label_dir: str | Path) -> dict[str, Path]:
    label_dir = Path(label_dir)
    if not label_dir.is_dir():
        raise FileNotFoundError(f"3D label directory not found: {label_dir}")
    references: dict[str, Path] = {}
    for path in sorted(label_dir.iterdir()):
        if path.name.endswith(".raw") or not path.name.lower().endswith(VOLUME_SUFFIXES):
            continue
        key = case_key(volume_stem(path))
        if key in references:
            raise VolumeEvaluationError(f"Two 3D labels map to case {key!r}: {references[key].name}, {path.name}")
        references[key] = path
    if not references:
        raise FileNotFoundError(f"No {'/'.join(VOLUME_SUFFIXES)} files in {label_dir}")
    return references


def _group_slices(folder: str | Path, pattern: re.Pattern) -> dict[str, list[Path]]:
    """Group ``<case>_<i>_<n>[...].png`` files by case and validate completeness."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Slice directory not found: {folder}")
    grouped: dict[str, dict[int, Path]] = {}
    counts: dict[str, int] = {}
    for path in sorted(folder.iterdir()):
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        key = case_key(match.group("case"))
        index, count = int(match.group("index")), int(match.group("count"))
        if count <= 0 or not 0 <= index < count:
            raise VolumeEvaluationError(f"Invalid slice index in {path.name}")
        if counts.setdefault(key, count) != count:
            raise VolumeEvaluationError(f"Case {key!r} has inconsistent slice counts ({path.name})")
        if index in grouped.setdefault(key, {}):
            raise VolumeEvaluationError(f"Duplicate slice {index} for case {key!r}: {path.name}")
        grouped[key][index] = path
    result = {}
    for key, slices in grouped.items():
        missing = sorted(set(range(counts[key])) - set(slices))
        if missing:
            raise VolumeEvaluationError(f"Case {key!r} in {folder} is missing slices {missing}")
        result[key] = [slices[i] for i in range(counts[key])]
    return result


def collect_prediction_slices(folder: str | Path) -> dict[str, list[Path]]:
    grouped = _group_slices(folder, _PRED_NAME)
    if not grouped:
        raise VolumeEvaluationError(f"No *_pred.png files in {folder}")
    return grouped


def collect_label_slices(folder: str | Path) -> dict[str, list[Path]]:
    return _group_slices(folder, _LABEL_NAME)


def find_slice_axis(shape: tuple[int, ...]) -> int:
    if len(shape) != 3:
        raise VolumeEvaluationError(f"Expected a 3D volume, got shape {shape}")
    shortest = min(shape)
    axes = [axis for axis, size in enumerate(shape) if size == shortest]
    if len(axes) != 1:
        raise VolumeEvaluationError(f"Cannot infer the slice axis of shape {shape}: shortest axis is not unique")
    return axes[0]


# ----------------------------------------------------------------------------
# Alignment and reconstruction
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Alignment:
    axis: int
    transform: str
    reverse: bool

    def as_dict(self):
        return dict(axis=self.axis, transform=self.transform, reverse_slice_order=self.reverse)


def _read_png(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def infer_alignment(label_slices: list[Path], reference: np.ndarray) -> Alignment:
    """Find the transform that maps the GT PNG stack exactly onto ``reference``."""
    axis = find_slice_axis(reference.shape)
    count = reference.shape[axis]
    if len(label_slices) != count:
        raise VolumeEvaluationError(f"GT PNG stack has {len(label_slices)} slices, volume has {count}")
    planes = [_read_png(path) for path in label_slices]
    targets = [np.take(reference, i, axis=axis) for i in range(count)]
    scores = []
    for name, transform in TRANSFORMS.items():
        for reverse in (False, True):
            mismatch = 0
            for out_index in range(count):
                plane = transform(planes[count - 1 - out_index if reverse else out_index])
                target = targets[out_index]
                mismatch += (int(np.count_nonzero(plane != target)) if plane.shape == target.shape
                             else plane.size + target.size)
            if mismatch == 0:
                # TRANSFORMS is ordered from least to most invasive, so the
                # first exact candidate also breaks ties for symmetric stacks.
                return Alignment(axis, name, reverse)
            scores.append((mismatch, name, reverse))
    raise VolumeEvaluationError(f"No exact GT-PNG/volume alignment; best candidates={sorted(scores)[:3]}")


def _legacy_alignment(reference: np.ndarray) -> Alignment:
    """Original SPIDER rule (``utils.spider_reconstruction``): flip by class 1/3 position."""
    axis = find_slice_axis(reference.shape)
    one, three = np.where(reference == 1)[0], np.where(reference == 3)[0]
    if not len(one) or not len(three):
        raise VolumeEvaluationError("Legacy orientation requires labels 1 and 3 in the reference")
    return Alignment(axis, "identity" if one.mean() > three.mean() else "flip_ud", False)


def rebuild_volume(slices: list[Path], reference_shape: tuple[int, ...], alignment: Alignment,
                   png_layout: str = "prediction", num_classes: int = 20) -> np.ndarray:
    count = reference_shape[alignment.axis]
    if len(slices) != count:
        raise VolumeEvaluationError(f"Expected {count} slices, got {len(slices)}")
    transform = TRANSFORMS[alignment.transform]
    volume = np.zeros(reference_shape, dtype=np.uint8)
    for out_index in range(count):
        plane = _read_png(slices[count - 1 - out_index if alignment.reverse else out_index])
        if png_layout == "prediction":
            # test_slice saves flipud(prediction) relative to the dataset PNG layout.
            plane = plane[::-1]
        plane = transform(plane)
        selector = [slice(None)] * 3
        selector[alignment.axis] = out_index
        if plane.shape != volume[tuple(selector)].shape:
            raise VolumeEvaluationError(f"Slice {slices[out_index].name} has shape {plane.shape}, "
                                        f"expected {volume[tuple(selector)].shape}")
        volume[tuple(selector)] = plane
    if volume.max(initial=0) >= num_classes:
        raise VolumeEvaluationError(f"Prediction labels outside [0, {num_classes})")
    return volume


def remove_small_components(volume, min_fraction=POSTPROCESS_MIN_FRACTION, spacing=None):
    """Drop 26-connected components smaller than ``min_fraction`` of their class's largest one.

    Uses the prediction only. A removed voxel takes the label of the nearest kept
    voxel, background included: a speck outside the spine becomes background, while
    a wrong-level patch inside a vertebra becomes that vertebra instead of a hole.
    ``spacing`` (array-axis order) makes "nearest" physical for thick slices.
    Returns (cleaned volume, number of removed voxels).
    """
    removed = np.zeros(volume.shape, dtype=bool)
    for index, box in enumerate(ndimage.find_objects(volume), start=1):
        if box is None:
            continue
        components, count = ndimage.label(volume[box] == index, structure=np.ones((3, 3, 3)))
        if count > 1:
            sizes = np.bincount(components.ravel())
            sizes[0] = sizes[1:].max()  # component 0 is "not this class": never removed
            removed[box] |= (sizes < min_fraction * sizes[0])[components]
    if not removed.any():
        return volume, 0
    # The nearest kept voxel always lies within the removed bounding box plus one voxel.
    crop = tuple(slice(max(0, int(c.min()) - 1), int(c.max()) + 2) for c in np.nonzero(removed))
    nearest = ndimage.distance_transform_edt(removed[crop], sampling=spacing,
                                             return_distances=False, return_indices=True)
    cleaned = volume.copy()
    cleaned[crop] = volume[crop][tuple(nearest)]
    return cleaned, int(removed.sum())


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _crop_to_joint_foreground(pred: np.ndarray, gt: np.ndarray):
    """Crop to the joint bounding box plus a one-voxel margin (surface distances unchanged)."""
    coords = np.nonzero(np.logical_or(pred, gt))
    crop = tuple(slice(max(0, int(c.min()) - 1), min(size, int(c.max()) + 2))
                 for c, size in zip(coords, pred.shape))
    return pred[crop], gt[crop]


def calculate_metric_percase(pred, gt, spacing=None):
    """Return (dice, hd95, jaccard, asd) for one binary class (original conventions)."""
    pred = np.asarray(pred) > 0
    gt = np.asarray(gt) > 0
    if pred.sum() > 0 and gt.sum() > 0:
        pred_c, gt_c = _crop_to_joint_foreground(pred, gt)
        return (metric.binary.dc(pred_c, gt_c),
                metric.binary.hd95(pred_c, gt_c, voxelspacing=spacing),
                metric.binary.jc(pred_c, gt_c),
                metric.binary.asd(pred_c, gt_c, voxelspacing=spacing))
    if gt.sum() == 0:
        return np.nan, np.nan, np.nan, np.nan
    return 0, np.nan, 0, np.nan


def _nanmean(values, axis=None):
    """``np.nanmean`` without the all-NaN RuntimeWarning (all-NaN -> NaN)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.asarray(values, dtype=np.float64), axis=axis)


def _clean(value):
    value = float(value)
    return None if math.isnan(value) else value


# ----------------------------------------------------------------------------
# Evaluator
# ----------------------------------------------------------------------------
class VolumeEvaluator:
    """Rebuild prediction slices into 3D volumes and evaluate against 3D labels.

    Alignments are computed once per case (from GT PNG slices) and cached, so
    repeated evaluation during training only reads the new predictions.
    """

    def __init__(self, reference_dir, label_png_dir=None, num_classes=20, spacing="voxel",
                 orientation="auto", png_layout="prediction", postprocess=False,
                 postprocess_min_fraction=POSTPROCESS_MIN_FRACTION):
        if not 0 <= postprocess_min_fraction <= 1:
            raise ValueError("postprocess_min_fraction must be in [0, 1]")
        if spacing not in SPACING_MODES:
            raise ValueError(f"spacing must be one of {SPACING_MODES}")
        if orientation not in ORIENTATIONS:
            raise ValueError(f"orientation must be one of {ORIENTATIONS}")
        if png_layout not in PNG_LAYOUTS:
            raise ValueError(f"png_layout must be one of {PNG_LAYOUTS}")
        if orientation == "auto" and label_png_dir is None:
            raise ValueError("orientation='auto' needs label_png_dir (the GT PNG slices of the same split)")
        self.reference_dir = Path(reference_dir)
        self.label_png_dir = Path(label_png_dir) if label_png_dir is not None else None
        self.num_classes = int(num_classes)
        self.spacing = spacing
        self.orientation = orientation
        self.png_layout = png_layout
        self.postprocess = bool(postprocess)
        self.postprocess_min_fraction = float(postprocess_min_fraction)
        self.references = find_reference_volumes(self.reference_dir)
        self._label_slices = None
        self._alignments: dict[str, Alignment] = {}

    # -- preparation ---------------------------------------------------------
    def _reference(self, key):
        image = sitk.ReadImage(str(self.references[key]))
        array = sitk.GetArrayFromImage(image)
        if array.ndim != 3:
            raise VolumeEvaluationError(f"{self.references[key].name}: expected a 3D label volume")
        if array.max() >= self.num_classes and np.isin(np.unique(array[array >= self.num_classes]),
                                                        list(SPIDER_RAW_TO_TRAIN)).all():
            # Raw SPIDER labels (canal 100, discs 201-209): apply the preprocessing mapping.
            array = map_spider_raw_labels(array)
        if array.min() < 0 or array.max() >= self.num_classes:
            raise VolumeEvaluationError(
                f"{self.references[key].name}: labels {np.unique(array).tolist()} outside [0, {self.num_classes}); "
                "the 3D labels must use the same 0..19 mapping as the PNG labels")
        return image, array

    def alignment(self, key, reference=None):
        if key not in self._alignments:
            if reference is None:
                reference = self._reference(key)[1]
            if self.orientation == "legacy":
                self._alignments[key] = _legacy_alignment(reference)
            else:
                if self._label_slices is None:
                    self._label_slices = collect_label_slices(self.label_png_dir)
                if key not in self._label_slices:
                    raise VolumeEvaluationError(f"No GT PNG slices for case {key!r} in {self.label_png_dir}")
                try:
                    self._alignments[key] = infer_alignment(self._label_slices[key], reference)
                except VolumeEvaluationError as error:
                    raise VolumeEvaluationError(f"{self.references[key].name}: {error}") from None
        return self._alignments[key]

    def _match(self, cases):
        cases = set(cases)
        missing = sorted(set(self.references) - cases)
        unexpected = sorted(cases - set(self.references))
        if missing or unexpected:
            raise VolumeEvaluationError(
                f"Prediction/3D-label case mismatch in {self.reference_dir}: "
                f"no prediction for {missing[:10]}{'...' if len(missing) > 10 else ''}; "
                f"no 3D label for {unexpected[:10]}{'...' if len(unexpected) > 10 else ''}")
        return sorted(cases)

    def prepare(self, slice_names):
        """Fail fast: check that ``slice_names`` (e.g. a dataset's image list) form
        complete cases that all have a 3D label and an exact alignment."""
        grouped: dict[str, set[int]] = {}
        counts = {}
        for name in slice_names:
            match = _LABEL_NAME.fullmatch(Path(name).name)
            if not match:
                raise VolumeEvaluationError(f"Slice name {name!r} is not <case>_<index>_<count>.png")
            key = case_key(match.group("case"))
            grouped.setdefault(key, set()).add(int(match.group("index")))
            counts[key] = int(match.group("count"))
        for key, indices in grouped.items():
            if indices != set(range(counts[key])):
                raise VolumeEvaluationError(
                    f"Case {key!r} is incomplete in this split ({len(indices)}/{counts[key]} slices); "
                    "3D evaluation needs whole volumes per split")
        for key in self._match(grouped):
            self.alignment(key)
        return sorted(grouped)

    # -- main entry ----------------------------------------------------------
    def evaluate(self, prediction_dir, output_dir=None, verbose=True, log=print):
        predictions = collect_prediction_slices(prediction_dir)
        cases = self._match(predictions)
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

        per_case = []  # [case][class] -> (dice, hd95, jc, asd)
        alignments = {}
        removed_voxels = {}
        for key in cases:
            image, reference = self._reference(key)
            alignment = self.alignment(key, reference)
            alignments[key] = alignment.as_dict()
            prediction = rebuild_volume(predictions[key], reference.shape, alignment,
                                        self.png_layout, self.num_classes)
            if self.postprocess:
                prediction, removed_voxels[self.references[key].name] = remove_small_components(
                    prediction, self.postprocess_min_fraction, tuple(reversed(image.GetSpacing())))
            if output_dir is not None:
                out = sitk.GetImageFromArray(prediction)
                out.CopyInformation(image)
                sitk.WriteImage(out, str(Path(output_dir) / self.references[key].name))
            spacing = tuple(reversed(image.GetSpacing())) if self.spacing == "physical" else None
            rows = [calculate_metric_percase(prediction == c, reference == c, spacing)
                    for c in range(1, self.num_classes)]
            per_case.append(rows)
            if verbose:
                mean_i = _nanmean(rows, axis=0)
                log(f"case {self.references[key].name} dice:{mean_i[0]}  HD95:{mean_i[1]}  "
                    f"jc:{mean_i[2]}  ASD:{mean_i[3]}")

        metrics = np.asarray(per_case, dtype=np.float64)  # cases x classes x 4
        per_class = _nanmean(metrics, axis=0)             # classes x 4
        case_mean = _nanmean(_nanmean(metrics, axis=1), axis=0)
        class_macro = _nanmean(per_class, axis=0)
        names = ("dice", "hd95", "jaccard", "asd")
        report = {
            "reference_dir": str(self.reference_dir),
            "prediction_dir": str(prediction_dir),
            "num_cases": len(cases),
            "spacing": self.spacing,
            "orientation": self.orientation,
            "postprocess": {"enabled": self.postprocess,
                            **({"min_fraction": self.postprocess_min_fraction,
                                "removed_voxels": removed_voxels} if self.postprocess else {})},
            "mean": {n: _clean(v) for n, v in zip(names, case_mean)},
            "class_macro": {n: _clean(v) for n, v in zip(names, class_macro)},
            "classes": {str(c): {n: _clean(v) for n, v in zip(names, per_class[c - 1])}
                        for c in range(1, self.num_classes)},
            "cases": {self.references[k].name: {str(c): {n: _clean(v) for n, v in zip(names, metrics[i, c - 1])}
                                                 for c in range(1, self.num_classes)}
                      for i, k in enumerate(cases)},
            "alignments": {self.references[k].name: alignments[k] for k in cases},
        }
        unit = "mm (physical spacing)" if self.spacing == "physical" else "voxels"
        for c in range(1, self.num_classes):
            d, h, j, a = per_class[c - 1]
            log(f"Mean class {c} mean_dice {d} mean_hd95 {h}  mean jc {j}  mean ASD {a}")
        log(f"mean Dice:{case_mean[0]}  mean HD95:{case_mean[1]}  mean jc:{case_mean[2]}  "
            f"mean ASD:{case_mean[3]}  (3D, {len(cases)} cases, distances in {unit})")
        log(f"3D postprocess: {'on' if self.postprocess else 'off'}"
            + (f" (min_fraction={self.postprocess_min_fraction}, "
               f"{sum(removed_voxels.values())} voxels relabelled)" if self.postprocess else ""))
        if output_dir is not None:
            with open(Path(output_dir) / "metrics_3d.json", "w") as stream:
                json.dump(report, stream, indent=2)
        return report


# ----------------------------------------------------------------------------
# Config helpers (used by trainer.py and test.py)
# ----------------------------------------------------------------------------
def resolve_volume_label_dir(cfg, split):
    """Locate the 3D label directory for ``split``.

    Order: ``<split>_volume_label_dir`` -> (test only) legacy ``mha_label_path``
    -> ``<volume_root>/<split>/label`` -> ``<parent of root_path>/{mha,nii}/<split>/label``.
    """
    explicit = getattr(cfg, f"{split}_volume_label_dir", None)
    if explicit is None and split == "test":
        explicit = getattr(cfg, "mha_label_path", None)
    if explicit is not None:
        if not os.path.isdir(explicit):
            raise FileNotFoundError(f"3D label directory for {split} not found: {explicit}")
        return explicit
    roots = [getattr(cfg, "volume_root", None)]
    if roots[0] is None:
        parent = os.path.dirname(os.path.normpath(cfg.root_path))
        roots = [os.path.join(parent, "mha"), os.path.join(parent, "nii")]
    candidates = [os.path.join(root, split, "label") for root in roots]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    raise FileNotFoundError(
        f"No 3D label directory for split '{split}'. Tried {candidates}. Set `volume_root` "
        f"or `{split}_volume_label_dir` in the config, or `eval_3d: false` to use 2D slice metrics.")


def evaluator_from_config(cfg, split):
    return VolumeEvaluator(
        resolve_volume_label_dir(cfg, split),
        label_png_dir=os.path.join(cfg.root_path, split, "label"),
        num_classes=cfg.num_classes,
        spacing=getattr(cfg, "eval_spacing", "voxel"),
        orientation=getattr(cfg, "eval_orientation", "auto"),
        postprocess=getattr(cfg, "eval_postprocess", False),
        postprocess_min_fraction=getattr(cfg, "eval_postprocess_min_fraction", POSTPROCESS_MIN_FRACTION),
    )


def run_evaluation(slice_path, label_path, output_path=None, label_png_path=None, num_classes=20,
                   spacing="voxel", orientation="auto", png_layout="prediction", postprocess=False,
                   postprocess_min_fraction=POSTPROCESS_MIN_FRACTION):
    evaluator = VolumeEvaluator(label_path, label_png_path, num_classes, spacing, orientation, png_layout,
                                postprocess, postprocess_min_fraction)
    return evaluator.evaluate(slice_path, output_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild *_pred.png slices into 3D volumes and evaluate them")
    parser.add_argument("--slice-path", required=True, help="directory with <case>_<i>_<n>_pred.png")
    parser.add_argument("--label-path", required=True, help="3D labels (.mha/.mhd/.nrrd/.nii/.nii.gz)")
    parser.add_argument("--label-png-path", help="GT PNG slices of the same split (DATA_ROOT/<split>/label); "
                                                 "required for --orientation auto")
    parser.add_argument("--output-path", help="write rebuilt volumes and metrics_3d.json here")
    parser.add_argument("--num-classes", type=int, default=20)
    parser.add_argument("--spacing", choices=SPACING_MODES, default="voxel")
    parser.add_argument("--orientation", choices=ORIENTATIONS, default="auto")
    parser.add_argument("--png-layout", choices=PNG_LAYOUTS, default="prediction",
                        help="'prediction' for FTP-Net test_slice output (vertically flipped), "
                             "'dataset' for PNGs in the same layout as the GT slices")
    parser.add_argument("--postprocess", action="store_true",
                        help="remove small disconnected components of each class in 3D (prediction only)")
    parser.add_argument("--postprocess-min-fraction", type=float, default=POSTPROCESS_MIN_FRACTION)
    args = parser.parse_args(argv)
    run_evaluation(args.slice_path, args.label_path, args.output_path, args.label_png_path,
                   args.num_classes, args.spacing, args.orientation, args.png_layout,
                   args.postprocess, args.postprocess_min_fraction)


if __name__ == "__main__":
    main()
