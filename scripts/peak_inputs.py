"""Recreate the prospective high-water mark comparison panel from pinned inputs."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.artifacts import ensure, ROOT

MIXES = ("dclm-baseline-25p-dolma1.7-75p","dolma1.7-no-math-no-code","falcon-with-cc-top-20p")


def obtain(cache, out=None, *, offline=False):
    lock = json.loads((ROOT / "docs" / "peaks.json").read_text())
    names = [f"traces/{m}.tar.gz" for m in MIXES]
    if set(names) != set(lock):
        raise ValueError("panel lock does not match design")
    for name in names:
        ensure(cache, name, lock[name], offline)
    if out is not None:
        from scripts.datadecide import reduce_model

        out.mkdir(parents=True, exist_ok=True)
        singletons = []
        for name, mix in zip(names, MIXES, strict=True):
            reduce_model(cache / name, out, mix, singletons=singletons)
        with (out/"ineligible.csv").open("w",encoding="utf8",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["mixture","size","seed","step","items","suite","hits_sha256"])
            w.writerows(singletons)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    obtain(a.cache, a.out, offline=a.offline)
