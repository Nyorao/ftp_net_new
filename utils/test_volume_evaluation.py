"""Round-trip tests for utils/png2mha_evaluate_order.py (MHA and NIfTI)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from monai.transforms import LoadImage
from PIL import Image

from utils.png2mha_evaluate_order import (VolumeEvaluationError, VolumeEvaluator,
                                          calculate_metric_percase, run_evaluation)
from utils.spider_reconstruction import reconstruct
from utils.utils import test_slice as save_slice_prediction  # alias: keep pytest from collecting it

NUM_CLASSES = 20


def make_volume(seed=0, shape=(36, 28, 5)):
    """Array (z, y, x) whose shortest axis (2) is the slice axis."""
    rng = np.random.RandomState(seed)
    vol = np.zeros(shape, np.uint8)
    for s in range(shape[2]):
        vol[3:9, 4:20, s] = 1                  # class 1 near the top of axis 0
        vol[20:30, 6:22, s] = 3                # class 3 further down
        vol[11:16, 2 + s:12 + s, s] = 10 + s   # varies per slice -> fixes slice order
    vol[rng.rand(*shape) > 0.97] = 9
    return vol


def write_label_pngs(volume, label_dir, case, flip=True):
    """Same slicing as preprocess/mha2png.py and nii2png.py (slice axis 2)."""
    count = volume.shape[2]
    for i in range(count):
        image = Image.fromarray(volume[:, :, i])
        if flip:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
        image.save(label_dir / f"{case}_{i}_{count}.png")


class OneHotNet(torch.nn.Module):
    """Returns the current label as logits, i.e. a perfect prediction."""
    target = None

    def forward(self, inputs, training=False):
        logits = torch.nn.functional.one_hot(self.target.long(), NUM_CLASSES).permute(2, 0, 1)[None].float()
        return logits, logits


def predict_with_test_slice(label_dir, out_dir, corrupt=None):
    """Write *_pred.png exactly as FTP-Net does (utils.utils.test_slice)."""
    loader = LoadImage(reader="PILReader", image_only=True)
    net = OneHotNet()
    text = {k: torch.ones(1, 4, dtype=torch.long) for k in ("input_ids", "attention_mask", "input_ids2", "attention_mask2")}
    torch.Tensor.cuda = lambda self, *a, **k: self
    for path in sorted(label_dir.glob("*.png")):
        label = torch.as_tensor(np.asarray(loader(str(path))))  # PILReader layout used by the dataset
        target = label.clone()
        if corrupt is not None:
            target = corrupt(path.name, target)
        net.target = target
        image = torch.zeros(1, 1, *label.shape)
        save_slice_prediction(image, image, image, label[None, None], dict(text), net, NUM_CLASSES,
                   patch_size=list(label.shape), test_save_path=str(out_dir), case=path.name,
                   compute_metrics=False)


class VolumeEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for sub in ("labels3d", "png_label", "pred"):
            (self.root / sub).mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _dataset(self, fmt):
        cases = {}
        for n, seed in enumerate((0, 1)):
            vol = make_volume(seed)
            image = sitk.GetImageFromArray(vol)
            image.SetSpacing((0.6, 0.6, 3.3))
            if fmt == "nii":   # MRSpineSeg naming: mask_caseXXX.nii.gz <-> CaseXXX_i_n.png
                ref_name, case = f"mask_case{n:03d}.nii.gz", f"Case{n:03d}"
            else:              # SPIDER naming: <case>.mha <-> <case>_i_n.png
                ref_name, case = f"{n + 1}_t2.mha", f"{n + 1}_t2"
            sitk.WriteImage(image, str(self.root / "labels3d" / ref_name))
            write_label_pngs(vol, self.root / "png_label", case, flip=(n == 0))
            cases[ref_name] = vol
        return cases

    def _evaluate(self, **kw):
        return run_evaluation(self.root / "pred", self.root / "labels3d", self.root / "out",
                              self.root / "png_label", NUM_CLASSES, **kw)

    def _check_perfect_roundtrip(self, fmt):
        cases = self._dataset(fmt)
        predict_with_test_slice(self.root / "png_label", self.root / "pred")
        report = self._evaluate(spacing="physical")
        self.assertEqual(report["num_cases"], 2)
        for name, vol in cases.items():
            rebuilt = sitk.ReadImage(str(self.root / "out" / name))
            np.testing.assert_array_equal(sitk.GetArrayFromImage(rebuilt), vol)
            np.testing.assert_allclose(rebuilt.GetSpacing(), (0.6, 0.6, 3.3), rtol=1e-6)
        self.assertAlmostEqual(report["mean"]["dice"], 1.0)
        self.assertAlmostEqual(report["mean"]["hd95"], 0.0)
        self.assertIsNone(report["classes"]["2"]["dice"])  # absent class -> excluded
        self.assertTrue((self.root / "out" / "metrics_3d.json").is_file())

    def test_mha_roundtrip_is_exact(self):
        self._check_perfect_roundtrip("mha")

    def test_nifti_roundtrip_is_exact(self):
        self._check_perfect_roundtrip("nii")

    def test_legacy_orientation_matches_old_spider_reconstruction(self):
        self._dataset("mha")
        predict_with_test_slice(self.root / "png_label", self.root / "pred")
        self._evaluate(orientation="legacy")
        for path in sorted((self.root / "labels3d").glob("*.mha")):
            old = reconstruct(self.root / "pred", path.name, sitk.ReadImage(str(path)))
            new = sitk.ReadImage(str(self.root / "out" / path.name))
            np.testing.assert_array_equal(sitk.GetArrayFromImage(old), sitk.GetArrayFromImage(new))

    def test_spacing_modes_and_missing_class(self):
        self._dataset("nii")

        def drop_class_3(name, target):
            target[target == 3] = 0
            return target

        predict_with_test_slice(self.root / "png_label", self.root / "pred", corrupt=drop_class_3)
        physical = self._evaluate(spacing="physical")
        voxel = self._evaluate(spacing="voxel")
        self.assertEqual(physical["classes"]["3"]["dice"], 0.0)
        self.assertIsNone(physical["classes"]["3"]["hd95"])
        self.assertAlmostEqual(physical["classes"]["1"]["dice"], 1.0)
        self.assertEqual(voxel["classes"]["1"]["dice"], physical["classes"]["1"]["dice"])

    def test_physical_hd95_uses_spacing(self):
        gt = np.zeros((10, 10, 10), bool)
        gt[2:5, 2:5, 2:5] = True
        pred = np.roll(gt, 2, axis=0)
        _, hd_voxel, _, _ = calculate_metric_percase(pred, gt, None)
        _, hd_mm, _, _ = calculate_metric_percase(pred, gt, (3.0, 1.0, 1.0))
        self.assertAlmostEqual(hd_voxel, 2.0)
        self.assertAlmostEqual(hd_mm, 6.0)

    def test_raw_spider_labels_are_mapped(self):
        vol = make_volume(0)
        raw = vol.copy()
        raw[vol == 10], raw[vol == 11] = 100, 201
        sitk.WriteImage(sitk.GetImageFromArray(raw), str(self.root / "labels3d" / "1_t2.mha"))
        write_label_pngs(vol, self.root / "png_label", "1_t2")
        predict_with_test_slice(self.root / "png_label", self.root / "pred")
        self.assertAlmostEqual(self._evaluate()["mean"]["dice"], 1.0)

    def test_prepare_rejects_incomplete_or_unmatched_cases(self):
        self._dataset("mha")
        evaluator = VolumeEvaluator(self.root / "labels3d", self.root / "png_label")
        names = sorted(p.name for p in (self.root / "png_label").glob("*.png"))
        self.assertEqual(evaluator.prepare(names), ["1_t2", "2_t2"])
        with self.assertRaises(VolumeEvaluationError):
            evaluator.prepare(names[1:])                       # case 1 incomplete
        with self.assertRaises(VolumeEvaluationError):
            evaluator.prepare([n for n in names if n.startswith("1_t2")])  # case 2 has no prediction


if __name__ == "__main__":
    unittest.main()
