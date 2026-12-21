"""Compare named NumPy arrays, ignoring non-semantic ZIP container metadata."""

import argparse
from pathlib import Path

import numpy as np


def compare(archive, rerun):
    files = sorted(archive.glob("*.npz"))
    if not files:
        raise ValueError("no arrays")
    for file in files:
        if file.name.startswith("latency-"):
            continue
        with np.load(file) as a, np.load(rerun / file.name) as b:
            if set(a.files) != set(b.files):
                raise ArithmeticError(file.name)
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k], strict=True, err_msg=f"{file.name}: {k}")
    print("All non-timing arrays match in", archive)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("rerun", type=Path)
    a = p.parse_args()
    compare(a.archive, a.rerun)
