"""Small-volume integration tests for reconstruction and metric policies."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import SimpleITK as sitk

from evaluation3d.__main__ import _format_results
from evaluation3d.naming import collect_prediction_slices
from evaluation3d.pipeline import (
    calculate_class_metrics,
    evaluate_all,
    find_slice_axis,
    reconstruct_case,
)


class PipelineTests(unittest.TestCase):
    def test_terminal_output_contains_classes_and_mean_only(self) -> None:
        output = _format_results(
            {
                "case_count": 2,
                "classes": [
                    {
                        "class_id": 1,
                        "dice": 0.5,
                        "hd95": None,
                        "jaccard": 1 / 3,
                        "asd": None,
                    }
                ],
                "mean": {
                    "dice": 0.5,
                    "hd95": None,
                    "jaccard": 1 / 3,
                    "asd": None,
                },
            }
        )
        self.assertIn("Class", output)
        self.assertIn("MeanDice:    0.500000", output)
        self.assertIn("MeanHD95:    undefined", output)
        self.assertNotIn("case_a", output)

    def test_find_slice_axis_rejects_ties(self) -> None:
        self.assertEqual(find_slice_axis((5, 7, 2)), 2)
        with self.assertRaises(RuntimeError):
            find_slice_axis((5, 5, 7))

    def test_empty_class_policies_are_explicit(self) -> None:
        empty = np.zeros((2, 3, 4), dtype=np.uint8)
        foreground = empty.copy()
        foreground[0, 1, 2] = 1

        both_empty = calculate_class_metrics(
            "case", 1, empty, empty, (1.0, 1.0, 1.0)
        )
        false_positive = calculate_class_metrics(
            "case", 1, foreground, empty, (1.0, 1.0, 1.0)
        )
        missing = calculate_class_metrics(
            "case", 1, empty, foreground, (1.0, 1.0, 1.0)
        )

        self.assertEqual(both_empty.status, "both_empty")
        self.assertIsNone(both_empty.dice)
        self.assertEqual(false_positive.status, "false_positive")
        self.assertEqual(false_positive.dice, 0.0)
        self.assertEqual(missing.status, "missing_prediction")
        self.assertEqual(missing.dice, 0.0)

    def test_reconstruction_and_evaluation_end_to_end(self) -> None:
        reference = np.zeros((3, 4, 2), dtype=np.uint8)
        reference[0, 0, 0] = 1
        reference[2, 3, 1] = 3

        with TemporaryDirectory() as folder:
            root = Path(folder)
            slices_dir = root / "slices"
            references_dir = root / "references"
            predictions_dir = root / "predictions"
            slices_dir.mkdir()
            references_dir.mkdir()
            predictions_dir.mkdir()

            reference_image = sitk.GetImageFromArray(reference)
            reference_image.SetSpacing((0.5, 0.75, 2.0))
            reference_path = references_dir / "case_a.mha"
            sitk.WriteImage(reference_image, str(reference_path))

            for index in range(2):
                Image.fromarray(reference[:, :, index]).save(
                    slices_dir / f"case_a_{index}_2_pred.png"
                )

            grouped = collect_prediction_slices(slices_dir)
            prediction_path = predictions_dir / "case_a.mha"
            reconstruct_case(grouped["case_a"], reference_path, prediction_path)

            reconstructed = sitk.GetArrayFromImage(
                sitk.ReadImage(str(prediction_path))
            )
            np.testing.assert_array_equal(reconstructed, reference)

            result = evaluate_all(predictions_dir, references_dir, num_classes=4)
            self.assertEqual(result["mean"]["dice"], 1.0)
            self.assertEqual(result["mean"]["hd95"], 0.0)


if __name__ == "__main__":
    unittest.main()
