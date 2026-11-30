import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from dataset.rare_augmentation import (RarePreservingAugment, context_crop, counts,
                                       retained, choose_text2, NEUTRAL_TEXT, CROP_TEXT)


class RareAugmentationTest(unittest.TestCase):
    def data(self):
        label = torch.zeros((1, 96, 128))
        label[:, 12:22, 4:14] = 9
        label[:, 24:27, 4:14] = 19
        label[:, 30:42, 4:14] = 8
        label[:, 44:47, 4:14] = 18
        label[:, 51:63, 4:14] = 7
        return {k: label.clone() for k in ('image', 'lf', 'hf', 'label')}

    def test_crop_preserves_targets_neighbors_and_alignment(self):
        data = self.data()
        cropped, changed = context_crop(data, np.random.RandomState(42))
        self.assertTrue(changed)
        for c in (9, 19, 8, 18, 7):
            self.assertEqual(int((data['label'] == c).sum()), int((cropped['label'] == c).sum()))
        for k in ('image', 'lf', 'hf'):
            self.assertTrue(torch.equal(cropped[k], cropped['label']))

    def test_retention_rejects_missing_class(self):
        original = self.data()['label']
        candidate = original.clone()
        candidate[candidate == 19] = 0
        self.assertFalse(retained(original, candidate))
        self.assertTrue(retained(original, original))

    def test_text_policy_keeps_evaluation_untouched(self):
        rng = np.random.RandomState(42)
        self.assertEqual(choose_text2('original', False, True, 1, rng), ('original', False))
        self.assertEqual(choose_text2('original', True, False, 0, rng), ('original', False))
        self.assertEqual(choose_text2('original', True, False, 1, rng), (NEUTRAL_TEXT, True))
        self.assertEqual(choose_text2('original', True, True, 1, rng), (CROP_TEXT, False))

    def test_fallback_and_seed_reproducibility(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = {}
            for k, tensor in self.data().items():
                paths[k] = str(Path(folder) / (k + '.png'))
                Image.fromarray(tensor[0].numpy().astype(np.uint8)).save(paths[k])
            aug = RarePreservingAugment([64, 64], crop_probability=1)
            a, info_a = aug(paths, seed=17)
            b, info_b = aug(paths, seed=17)
            self.assertTrue(torch.equal(a['label'], b['label']))
            self.assertEqual(info_a, info_b)
            self.assertGreaterEqual(info_a['rare_retention_ratio'], .7)
            with patch('dataset.rare_augmentation.retained', return_value=False):
                result, info = aug(paths, seed=17)
            self.assertTrue(info['rare_aug_fallback'])
            self.assertEqual(info['rare_aug_attempts'], 3)
            self.assertEqual(info['rare_retention_ratio'], 1.)
            self.assertTrue((counts(result['label']) > 0).all())

    def test_evaluation_counts_include_false_positives(self):
        from utils.utils import test_slice
        label = torch.zeros((1, 1, 8, 8), dtype=torch.long)
        label[:, :, 2:4, 2:4] = 9
        prediction = label[0, 0].clone()
        prediction[2, 2] = 0
        prediction[5, 5] = 9
        logits = torch.nn.functional.one_hot(prediction, 20).permute(2, 0, 1)[None].float()
        class FakeModel:
            def eval(self):
                return self
            def __call__(self, data, training=False):
                return logits, logits
        text = {k: torch.ones((1, 8), dtype=torch.long) for k in
                ('input_ids', 'input_ids2', 'attention_mask', 'attention_mask2')}
        x = torch.zeros((1, 1, 8, 8))
        with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
            _, statistics = test_slice(x, x, x, label, text, FakeModel(), 20,
                                       patch_size=[8, 8], return_counts=True)
        self.assertEqual(statistics[:, 9].tolist(), [3, 4, 4])


if __name__ == '__main__':
    unittest.main()
