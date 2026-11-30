"""Side-by-side 3D reconstruction and evaluation pipeline.

This package intentionally does not modify or import the legacy test scripts.
"""

from .naming import SliceName, collect_prediction_slices, parse_prediction_name

__all__ = ["SliceName", "collect_prediction_slices", "parse_prediction_name"]

