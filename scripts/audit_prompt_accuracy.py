"""Read-only prompt/GT audit; all outputs stay in the experiment directory."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from preprocess.gen_text2 import ANATOMY_TEXT_MAP, generate_dynamic_text
from preprocess.qwen3_8_flash_single_sample import validate_template_sentence

NAMES = dict(ANATOMY_TEXT_MAP)
NAMES[10] = 'the spinal canal located on the right side'


def parse(text):
    # Exact phrases with a trailing boundary: T1 cannot match T10, and a disc
    # mention cannot be mistaken for a vertebral mention.
    found = {c for c, name in NAMES.items() if c != 10
             and re.search(re.escape(name) + r'(?=[,.;\s]|$)', text)}
    if re.search(r'\bspinal canal\b', text): found.add(10)
    return found


def summarize(rows):
    n = len(rows)
    classes = {}
    for c in range(1, 20):
        tp = sum(c in r['gt'] and c in r['qwen'] for r in rows)
        fn = sum(c in r['gt'] and c not in r['qwen'] for r in rows)
        fp = sum(c not in r['gt'] and c in r['qwen'] for r in rows)
        tn = n-tp-fn-fp
        classes[str(c)] = dict(name=NAMES[c], tp=tp, fn=fn, fp=fp, tn=tn,
            precision=tp/(tp+fp) if tp+fp else None,
            recall=tp/(tp+fn) if tp+fn else None,
            accuracy=(tp+tn)/n, f1=2*tp/(2*tp+fn+fp) if 2*tp+fn+fp else None,
            positive_cases=len({r['case'] for r in rows if c in r['gt']}))
    tp, fn, fp = (sum(v[k] for v in classes.values()) for k in ('tp', 'fn', 'fp'))
    return dict(slices=n, cases=len({r['case'] for r in rows}),
        exact_set_accuracy=sum(r['gt']==r['qwen'] for r in rows)/n,
        binary_accuracy=1-(fn+fp)/(19*n), micro_precision=tp/(tp+fp),
        micro_recall=tp/(tp+fn), micro_f1=2*tp/(2*tp+fn+fp),
        mean_jaccard=float(np.mean([len(set(r['gt']) & set(r['qwen'])) /
            max(1, len(set(r['gt']) | set(r['qwen']))) if r['gt'] or r['qwen'] else 1 for r in rows])),
        omission_only=sum(bool(r['missing']) and not r['extra'] for r in rows),
        extra_only=sum(bool(r['extra']) and not r['missing'] for r in rows),
        both=sum(bool(r['missing']) and bool(r['extra']) for r in rows),
        invalid_template=sum(not r['template_valid'] for r in rows),
        gt_text_mismatch=sum(r['gt_text'] != r['gt'] for r in rows),
        gt_sentence_mismatch=sum(not r['gt_sentence_exact'] for r in rows), classes=classes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/data/zhp/dateset_spine copy/spider/slice_png_order')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    root, out = Path(a.root), Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    rows, fingerprints = [], {}
    for split in ('train', 'valid', 'test'):
        for i, path in enumerate(sorted((root/split/'image').glob('*.png'))):
            mask_path = root/split/'label'/path.name
            mask = np.asarray(Image.open(mask_path))
            assert mask.ndim == 2 and mask.min() >= 0 and mask.max() <= 19
            gt = set(np.unique(mask).tolist())-{0}
            qt = (root/split/'qwen_text'/f'{path.stem}.txt').read_text().strip()
            tt = (root/split/'text'/f'{path.stem}.txt').read_text().strip()
            q, t = parse(qt), parse(tt)
            try:
                validate_template_sentence(qt)
                valid = True
            except ValueError:
                valid = False
            key = f'{split}/{path.name}'
            fingerprints[key] = {k: hashlib.sha256(v).hexdigest() for k,v in
                [('label',mask_path.read_bytes()),('qwen',qt.encode()),('gt_text',tt.encode())]}
            rows.append(dict(split=split, subset=('train_labeled' if i<1492 else 'train_unlabeled')
                if split=='train' else split, index=i, sample=path.name,
                case=path.stem.rsplit('_',2)[0], gt=sorted(gt), qwen=sorted(q), gt_text=sorted(t),
                missing=sorted(gt-q), extra=sorted(q-gt), template_valid=valid,
                gt_sentence_exact=tt==generate_dynamic_text(mask),
                pixels={str(c):int((mask==c).sum()) for c in gt},
                qwen_sentence=qt, gt_sentence=tt))
    summary = {s:summarize([r for r in rows if r['subset']==s])
               for s in ('train_labeled','train_unlabeled','valid','test')}
    summary['all'] = summarize(rows)
    summary['train'] = summarize([r for r in rows if r['split']=='train'])
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    (out/'samples.json').write_text(json.dumps(rows, indent=2))
    (out/'source_sha256.json').write_text(json.dumps(fingerprints, indent=2))
    with (out/'class_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['subset','class']+list(summary['all']['classes']['1']))
        w.writeheader()
        for s,v in summary.items():
            for c,m in v['classes'].items(): w.writerow(dict(subset=s, **{'class':c}, **m))
    errors = Counter((tuple(r['missing']),tuple(r['extra'])) for r in rows if r['missing'] or r['extra'])
    (out/'error_patterns.json').write_text(json.dumps([
        dict(missing=m,extra=e,count=n) for (m,e),n in errors.most_common()],indent=2))
    print(json.dumps({s:{k:v for k,v in m.items() if k!='classes'} for s,m in summary.items()},indent=2))


if __name__ == '__main__':
    main()
