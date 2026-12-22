"""Report cases and patients shared between train / valid / test.

Slices or series (T2, T2_SPACE) of one patient in two splits inflate every test
metric. The patient id is the first number in the file name (184_t2_3_15.png and
SPIDER_184_3_15.png -> 184).

    python scripts/check_split_overlap.py DATA_ROOT
"""
import re
import sys
from itertools import combinations
from pathlib import Path


def ids(folder):
    cases, patients = set(), set()
    for path in Path(folder).glob("*.png"):
        case = re.sub(r"_\d+_\d+$", "", path.stem)
        number = re.search(r"\d+", case)
        cases.add(case)
        patients.add(int(number.group()) if number else case)
    return cases, patients


def main(root):
    splits = {s: ids(Path(root) / s / "image") for s in ("train", "valid", "test")}
    for name, (cases, patients) in splits.items():
        print(f"{name}: {len(cases)} cases, {len(patients)} patients")
    clean = True
    for a, b in combinations(splits, 2):
        for kind, x, y in zip(("cases", "patients"), splits[a], splits[b]):
            shared = sorted(x & y, key=str)
            clean &= not shared
            print(f"{a} & {b}: {len(shared)} shared {kind} {shared[:10]}")
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
