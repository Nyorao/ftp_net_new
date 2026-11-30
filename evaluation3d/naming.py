"""Parse and validate the slice names produced by ``utils.test_slice``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


PREDICTION_NAME = re.compile(
    r"^(?P<case>.+)_(?P<index>\d+)_(?P<count>\d+)_pred\.png$",
    flags=re.IGNORECASE,
)


class SliceNameError(ValueError):
    """Raised when prediction slice names are ambiguous or incomplete."""


@dataclass(frozen=True, order=True)
class SliceName:
    index: int
    path: Path
    case: str
    count: int


def parse_prediction_name(path: str | Path) -> SliceName:
    """Parse ``<case>_<slice index>_<slice count>_pred.png`` exactly.

    The case name may itself contain underscores. Slice indices are converted
    to integers so that index 100 is ordered after index 99 rather than after
    index 10.
    """

    path = Path(path)
    match = PREDICTION_NAME.fullmatch(path.name)
    if match is None:
        raise SliceNameError(
            f"Unsupported prediction name {path.name!r}; expected "
            "<case>_<slice-index>_<slice-count>_pred.png"
        )

    index = int(match.group("index"))
    count = int(match.group("count"))
    if count <= 0:
        raise SliceNameError(f"Slice count must be positive in {path.name!r}")
    if not 0 <= index < count:
        raise SliceNameError(
            f"Slice index {index} is outside [0, {count}) in {path.name!r}"
        )

    return SliceName(
        case=match.group("case"),
        index=index,
        count=count,
        path=path,
    )


def collect_prediction_slices(folder: str | Path) -> dict[str, list[SliceName]]:
    """Collect, numerically sort, and validate all prediction PNGs."""

    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Prediction directory does not exist: {folder}")

    grouped: dict[str, list[SliceName]] = {}
    for path in sorted(folder.glob("*_pred.png")):
        item = parse_prediction_name(path)
        grouped.setdefault(item.case, []).append(item)

    if not grouped:
        raise SliceNameError(f"No *_pred.png files found in {folder}")

    for case, items in grouped.items():
        counts = {item.count for item in items}
        if len(counts) != 1:
            raise SliceNameError(
                f"Case {case!r} has inconsistent declared slice counts: "
                f"{sorted(counts)}"
            )

        declared_count = next(iter(counts))
        indices = [item.index for item in items]
        duplicate_indices = sorted(
            index for index in set(indices) if indices.count(index) > 1
        )
        if duplicate_indices:
            raise SliceNameError(
                f"Case {case!r} has duplicate slice indices: {duplicate_indices}"
            )

        expected = set(range(declared_count))
        missing = sorted(expected.difference(indices))
        unexpected = sorted(set(indices).difference(expected))
        if missing or unexpected:
            raise SliceNameError(
                f"Case {case!r} is incomplete: missing={missing}, "
                f"unexpected={unexpected}"
            )

        items.sort(key=lambda item: item.index)

    return grouped

