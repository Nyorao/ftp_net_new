"""Dependency-free tests for the most error-prone filename logic."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation3d.naming import (
    SliceNameError,
    collect_prediction_slices,
    parse_prediction_name,
)


class PredictionNameTests(unittest.TestCase):
    def test_case_names_may_contain_underscores(self) -> None:
        item = parse_prediction_name("98_t2_SPACE_100_120_pred.png")
        self.assertEqual(item.case, "98_t2_SPACE")
        self.assertEqual(item.index, 100)
        self.assertEqual(item.count, 120)

    def test_prediction_suffix_is_required(self) -> None:
        with self.assertRaises(SliceNameError):
            parse_prediction_name("SPIDER_184_00_23.png")

    def test_numeric_sorting(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(12):
                (root / f"case_a_{index}_12_pred.png").touch()
            items = collect_prediction_slices(root)["case_a"]
            self.assertEqual([item.index for item in items], list(range(12)))

    def test_missing_slice_is_rejected(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "case_0_2_pred.png").touch()
            with self.assertRaises(SliceNameError):
                collect_prediction_slices(root)

    def test_prefix_collisions_remain_separate_cases(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "SPIDER_19_0_1_pred.png").touch()
            (root / "SPIDER_190_0_1_pred.png").touch()
            grouped = collect_prediction_slices(root)
            self.assertEqual(set(grouped), {"SPIDER_19", "SPIDER_190"})


if __name__ == "__main__":
    unittest.main()

