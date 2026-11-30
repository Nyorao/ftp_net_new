"""Verify reconstruction using GT roundtrips; evaluate the existing fixed checkpoint."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import SimpleITK as sitk
from medpy import metric
from scipy.ndimage import find_objects
from utils.spider_reconstruction import reconstruct


def main():
    root = Path('/data/zhp/dateset_spine copy/spider')
    run = Path('save_models_qwen3_8_flash')
    out = Path('paper_review/qwen_diagnosis_20260923')
    out.mkdir(exist_ok=True, parents=True)
    mha_out = run / 'mha_corrected'
    mha_out.mkdir(exist_ok=True)
    rows, legacy_cases = [], []
    for path in sorted((root / 'mha/test/label').glob('*.mha')):
        ref = sitk.ReadImage(str(path))
        gt = sitk.GetArrayFromImage(ref)
        restored_gt = reconstruct(root / 'slice_png_order/test/label', path.name, ref, 'dataset')
        assert np.array_equal(sitk.GetArrayFromImage(restored_gt), gt), path.name
        result = reconstruct(run / 'test', path.name, ref)
        assert result.GetSpacing() == ref.GetSpacing()
        assert result.GetDirection() == ref.GetDirection()
        assert result.GetOrigin() == ref.GetOrigin()
        sitk.WriteImage(result, str(mha_out / path.name))
        pred = sitk.GetArrayFromImage(result)
        # Previously missing flip reverses the first in-plane array axis.
        slice_axis = int(np.argmin(gt.shape))
        legacy_pred = np.flip(pred, axis=next(i for i in range(3) if i != slice_axis))
        values, legacy = [], []
        for c in range(1, 20):
            p, g = pred == c, gt == c
            if not g.any():
                values.append([np.nan] * 4)
                continue
            legacy.append(metric.binary.dc(legacy_pred == c, g))
            # Remove common all-zero surroundings; distances and overlap are
            # unchanged, while avoiding whole-volume distance transforms.
            box = find_objects((p | g).astype(np.uint8))[0]
            p, g = p[box], g[box]
            values.append([metric.binary.dc(p, g), metric.binary.hd95(p, g),
                           metric.binary.jc(p, g), metric.binary.asd(p, g)]
                          if p.any() else [0, np.nan, 0, np.nan])
        means = np.nanmean(values, axis=0).tolist()
        rows.append(dict(case=path.name, gt_roundtrip_exact=True, mean=means))
        legacy_cases.append(float(np.mean(legacy)))
        print(path.name, means, flush=True)
        report = dict(metric_order=['Dice', 'HD95_voxels', 'Jaccard', 'ASD_voxels'],
                      cases=rows, mean=np.nanmean([r['mean'] for r in rows], axis=0).tolist(),
                      legacy_mean_dice=float(np.mean(legacy_cases)))
        (out / 'reconstruction_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('COMPLETE', json.dumps(report['mean']), 'legacy Dice', report['legacy_mean_dice'], flush=True)


if __name__ == '__main__':
    main()
