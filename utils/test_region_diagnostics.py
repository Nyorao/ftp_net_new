"""Numerical checks for the diagnostic definition (no training dependencies)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from utils.region_diagnostics import (
    REGIONS, RegionHistory, error_counts, plot_history, reference_regions, summarize,
)


class RegionDiagnosticsTests(unittest.TestCase):
    def test_partition_and_internal_class_boundary(self):
        gt = np.zeros((11, 11), dtype=np.int64)
        gt[2:9, 2:9] = 1
        gt[2:9, 6:9] = 2
        regions = reference_regions(gt, radius=1)
        self.assertTrue(regions["boundary"][5, 5])  # class 1 vs class 2
        self.assertTrue(regions["boundary"][1, 5])  # background side
        self.assertTrue(regions["foreground_interior"][5, 3])
        self.assertTrue(regions["background_interior"][0, 0])
        np.testing.assert_array_equal(sum(m.astype(int) for m in regions.values()), 1)

    def test_known_errors_and_shared_support(self):
        gt = np.zeros((11, 11), dtype=np.int64)
        gt[2:9, 2:9] = 1
        regions = reference_regions(gt, radius=1)
        prediction = gt.copy()
        prediction[2, 5] = 0
        prediction[5, 5] = 2  # wrong anatomical class, still foreground
        prediction[0, 0] = 1
        counts = error_counts(prediction, gt, regions)
        self.assertEqual([counts[r][0] for r in REGIONS], [1, 1, 1])
        self.assertEqual(sum(value[1] for value in counts.values()), gt.size)
        self.assertEqual(sum(v[0] for v in error_counts(gt, gt, regions).values()), 0)

    def test_frame_is_not_a_boundary_and_absent_regions_are_empty(self):
        for label in (0, 1):
            regions = reference_regions(np.full((9, 9), label, dtype=int))
            self.assertEqual(regions["boundary"].sum(), 0)
            self.assertEqual(regions["foreground_interior"].sum(), 81 if label else 0)

    @staticmethod
    def rows():
        return [dict(epoch=epoch, iteration=epoch * 10, sample="unit-test-only",
                     branch=branch, view="guided", region=region,
                     wrong=2 if branch == "LF" else 3,
                     pixels=10)
                for epoch in (0, 1) for branch in ("LF", "HF") for region in REGIONS]

    def test_summary_rejects_duplicates_and_unequal_regions(self):
        rows = self.rows()
        self.assertEqual(summarize(rows)[0, "LF", "boundary"], 0.2)
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1])
        rows[0]["pixels"] = 11
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_empty_regions_remain_nan(self):
        rows = self.rows()
        for row in rows:
            if row["region"] == "foreground_interior":
                row.update(wrong=0, pixels=0)
        self.assertTrue(np.isnan(summarize(rows)[0, "LF", "foreground_interior"]))

    def test_history_and_plot_exports(self):
        # Artificial fixtures are only software tests, never research outputs.
        with tempfile.TemporaryDirectory() as folder:
            history = RegionHistory(Path(folder) / "run", {"source": "unit test"})
            for epoch in (0, 1):
                history.append(epoch, epoch * 10, [
                    {k: v for k, v in row.items() if k not in ("epoch", "iteration")}
                    for row in self.rows() if row["epoch"] == epoch
                ])
            stem = plot_history(history.path)
            self.assertTrue(Path(str(stem) + ".png").is_file())
            self.assertTrue(Path(str(stem) + ".pdf").is_file())
            with self.assertRaises(ValueError):
                history.append(1, 10, [{}])

    def test_native_resolution_reference_and_model_state(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required for the inference integration check")
        from utils.region_diagnostics import measure_model

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def forward(self, inputs, step):
                logits = torch.zeros(1, 2, 2, 3)
                logits[:, 1] = self.weight
                return logits, logits

        model = Model().train()
        batch = dict(
            image=torch.zeros(1, 1, 2, 3), lf=torch.zeros(1, 1, 2, 3),
            hf=torch.zeros(1, 1, 2, 3), label=torch.ones(1, 1, 4, 6).long(),
            file_name=["native-resolution-test"],
            text={key: torch.ones(1, 3).long() for key in
                  ("input_ids", "attention_mask", "input_ids2", "attention_mask2")},
        )
        rows = measure_model(model, [batch])
        self.assertEqual(len(rows), 12)
        self.assertTrue(model.training)
        self.assertIsNone(model.weight.grad)
        for row in rows:
            self.assertEqual(row["wrong"], 0)
            self.assertEqual(row["pixels"], 6 if row["region"] == "foreground_interior" else 0)


if __name__ == "__main__":
    unittest.main()
