"""CPU-only audit; neither source data nor running experiments are modified."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from config import load_cfg_from_cfg_file
from dataset.dataset_frequency_text import Spider_dataset
from dataset.rare_augmentation import CROP_TEXT, NEUTRAL_TEXT


def main():
    torch.set_num_threads(1)
    root = Path('/data/zhp/dateset_spine copy/spider/slice_png_order')
    out = Path('paper_review/rare_augmentation_experiments_20260923')
    out.mkdir(exist_ok=True, parents=True)
    splits = {split: sorted(p.name for p in (root / split / 'image').glob('*.png'))
              for split in ('train', 'valid', 'test')}
    manifest = dict(labeled=splits['train'][:1492], unlabeled=splits['train'][1492:],
                    valid=splits['valid'], test=splits['test'])
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (out / 'split_manifest.json').write_text(json.dumps(dict(sha256=digest, **manifest), indent=2))
    report = dict(split_sha256=digest, experiments={})
    for name in ('s2', 's23', 's234'):
        cfg = load_cfg_from_cfg_file(f'configs/ftp_net_qwen_{name}.yaml')
        ds = Spider_dataset(image_path=cfg.root_path, mode='train', image_size=cfg.image_size,
                            tokenizer=cfg.bert_type, text_length=cfg.text_length,
                            text_subdir=cfg.text_subdir, strict_text=True,
                            augmentation=cfg.augmentation, labeled_count=cfg.labelnum)
        assert ds.image_list == splits['train']
        assert len(ds.rare_indices) == 52 and not ds.rare_flags[1492:].any()
        records = []
        for i in ds.rare_indices:
            for j in range(4):
                np.random.seed(42000 + 4 * i + j)
                sample = ds[i]
                assert sample['rare_retention_ratio'] >= .7
                assert sample['rare_aug_applied']
                if sample['aug_crop'] or sample['text2_dropped']:
                    prompt = CROP_TEXT if sample['aug_crop'] else NEUTRAL_TEXT
                    expected = ds.generate_text_encode(None, prompt)['input_ids2']
                    assert sample['text']['input_ids2'].equal(expected)
                    assert sample['text']['attention_mask2'].sum() > 0
                records.append(dict(file=sample['file_name'], seed=42000+4*i+j,
                                    crop=bool(sample['aug_crop']), drop=bool(sample['text2_dropped']),
                                    fallback=bool(sample['rare_aug_fallback']),
                                    retention=sample['rare_retention_ratio']))
        # A nominally unlabeled rare GT cannot trigger label-driven augmentation.
        sample = ds[1492]
        assert not sample['rare_aug_applied'] and not sample['aug_crop']
        report['experiments'][name] = dict(trials=len(records),
            min_retention=min(r['retention'] for r in records),
            crop_trials=sum(r['crop'] for r in records),
            drop_trials=sum(r['drop'] for r in records),
            fallback_trials=sum(r['fallback'] for r in records),
            labeled_rare_slices=len(ds.rare_indices))
        (out / (name+'_trials.json')).write_text(json.dumps(records, indent=2))
        print(name, report['experiments'][name], flush=True)
    (out / 'audit.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
