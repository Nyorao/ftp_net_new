import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import SimpleITK as sitk

from utils.spider_reconstruction import reconstruct


class ReconstructionTest(unittest.TestCase):
    def test_roundtrip_both_png_layouts_and_orientations(self):
        for axis in range(3):
            for reverse in (False, True):
                shape = [17, 18, 19]
                shape[axis] = 12
                gt = np.zeros(shape, dtype=np.uint8)
                gt[1:3] = 1
                gt[-3:-1] = 3
                if reverse:
                    gt = gt[::-1].copy()
                ref = sitk.GetImageFromArray(gt)
                ref.SetSpacing((0.8, 0.9, 2.5))
                ref.SetOrigin((1.0, 3.0, -4.0))
                ref.SetDirection((-1., 0., 0., 0., 1., 0., 0., 0., -1.))
                for layout in ('dataset', 'prediction'):
                    with tempfile.TemporaryDirectory() as folder:
                        for i in range(12):
                            png = np.take(gt, i, axis=axis)
                            if not reverse:
                                png = png[::-1]
                            if layout == 'prediction':
                                png = png[::-1]
                            suffix = '_pred' if layout == 'prediction' else ''
                            Image.fromarray(png).save(Path(folder)/f'SPIDER_001_{i}_12{suffix}.png')
                        # A similar case prefix must not be included.
                        Image.fromarray(np.zeros((2, 2), np.uint8)).save(Path(folder)/'SPIDER_0010_0_12_pred.png')
                        restored = reconstruct(folder, 'SPIDER_001.mha', ref, layout)
                        np.testing.assert_array_equal(sitk.GetArrayFromImage(restored), gt)
                        self.assertEqual(restored.GetSpacing(), ref.GetSpacing())
                        self.assertEqual(restored.GetOrigin(), ref.GetOrigin())
                        self.assertEqual(restored.GetDirection(), ref.GetDirection())
                        # Missing slices fail rather than silently fill zeros.
                        (Path(folder)/f'SPIDER_001_11_12{suffix}.png').unlink()
                        with self.assertRaisesRegex(ValueError, 'Incomplete'):
                            reconstruct(folder, 'SPIDER_001.mha', ref, layout)


if __name__ == '__main__':
    unittest.main()
