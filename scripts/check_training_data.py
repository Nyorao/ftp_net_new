"""Check what a config will really train on, before spending GPU time.

* every image has its label, frequency views and sample text;
* how many slices / cases contain each class, in each split and in the labeled
  subset (the first ``labelnum`` training slices). A class missing from the labeled
  subset can never be learned, even if it is present in train.

    python scripts/check_training_data.py --config configs/ftp_net_opt.yaml
"""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.runtime import parse_config  # noqa: E402

NAMES = ("L5 L4 L3 L2 L1 T12 T11 T10 T9 canal "
         "L5/S L4/5 L3/4 L2/3 L1/2 T12/L1 T11/12 T10/11 T9/10").split()


def main():
    args, _ = parse_config(description=__doc__.splitlines()[0])
    root, text = Path(args.root_path), getattr(args, "text_subdir", "text")
    print(f"root_path: {root}\nlabelnum: {args.labelnum}, max_samples: {args.max_samples}, text: {text}")
    ok, columns = True, {}
    for split in ("train", "valid", "test"):
        names = sorted(p.name for p in (root / split / "image").iterdir())
        for folder in ("label", "low_frequency", "high_frequency", text):
            suffix = ".txt" if folder == text else None
            missing = [n for n in names if not (root / split / folder / (
                Path(n).stem + suffix if suffix else n)).is_file()]
            if missing:
                ok = False
                print(f"ERROR {split}/{folder}: {len(missing)} of {len(names)} files missing, e.g. {missing[:3]}")
        present = np.zeros((len(names), 256), dtype=bool)
        for i, name in enumerate(names):
            path = root / split / "label" / name
            if path.is_file():
                present[i, np.unique(np.asarray(Image.open(path)))] = True
        if present[:, args.num_classes:].any():
            ok = False
            print(f"ERROR {split}/label: values outside 0..{args.num_classes - 1}: "
                  f"{np.flatnonzero(present[:, args.num_classes:].any(0)) + args.num_classes}")
        cases = np.array([re.sub(r"_\d+_\d+$", "", Path(n).stem) for n in names])
        columns[split] = present, cases
        if split == "train":
            columns["labeled"] = present[:args.labelnum], cases[:args.labelnum]
            if len(names) < args.max_samples:
                ok = False
                print(f"ERROR max_samples={args.max_samples} but train has {len(names)} slices")
    order = ("labeled", "train", "valid", "test")
    print(f"\n{'slices (cases)':<16}" + "".join(f"{c:>14}" for c in order))
    print(f"{'all':<16}" + "".join(f"{f'{len(columns[c][1])} ({len(set(columns[c][1]))})':>14}" for c in order))
    for index, name in enumerate(NAMES, start=1):
        cells = []
        for column in order:
            present, cases = columns[column]
            hit = present[:, index]
            cells.append(f"{hit.sum()} ({len(set(cases[hit]))})")
            if not hit.any():
                ok = False
        print(f"{index:>2} {name:<13}" + "".join(f"{c:>14}" for c in cells)
              + ("   <-- MISSING" if any(c.startswith("0 ") for c in cells) else ""))
    print("\nOK" if ok else "\nPROBLEMS FOUND (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
