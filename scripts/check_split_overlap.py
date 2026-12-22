"""Report cases and patients shared between train / valid / test.

Slices or series (T2, T2_SPACE) of one patient in two splits inflate every test
metric. The patient id is the first number in the file name (184_t2_3_15.png and
SPIDER_184_3_15.png -> 184). The argument may be the dataset root itself or a
folder that contains one or more of them (searched three levels deep).

    python scripts/check_split_overlap.py /data/zhp/dataset_spine_for_next
"""
import re
import sys
from itertools import combinations
from pathlib import Path

SPLITS = ("train", "valid", "test")


def find_roots(folder):
    """Every directory holding train/image, from ``folder`` down to three levels below."""
    found = {path.parents[1] for depth in range(4)
             for path in Path(folder).glob("*/" * depth + "train/image")}
    return sorted(found)


def ids(folder):
    cases, patients = set(), set()
    paths = list(Path(folder).glob("*.png"))
    for path in paths:
        case = re.sub(r"_\d+_\d+$", "", path.stem)
        number = re.search(r"\d+", case)
        cases.add(case)
        patients.add(int(number.group()) if number else case)
    return cases, patients, len(paths)


def check(root):
    print(f"\n{root}")
    splits = {name: ids(root / name / "image") for name in SPLITS}
    clean = True
    for name, (cases, patients, slices) in splits.items():
        print(f"{name}: {slices} slices, {len(cases)} cases, {len(patients)} patients")
        if not slices:
            print(f"  ERROR: no PNG in {root / name / 'image'}")
            clean = False
    for a, b in combinations(SPLITS, 2):
        for kind, x, y in zip(("cases", "patients"), splits[a], splits[b]):
            shared = sorted(x & y, key=str)
            clean &= not shared
            print(f"{a} & {b}: {len(shared)} shared {kind} {shared[:10]}")
    return clean


def main(folder):
    roots = find_roots(folder)
    if not roots:
        sys.exit(f"ERROR: no train/image folder in or below {folder}")
    return 0 if all([check(root) for root in roots]) else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
