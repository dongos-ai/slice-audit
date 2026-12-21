"""Fetch and validate the separate cold-chain panel using the original reducer."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.artifacts import ensure, ROOT
from scripts.datadecide import reduce_model


MIXES = ("dolma1.7-no-code", "falcon", "fineweb-pro")


def obtain(cache, out, *, offline=False):
    lock = json.loads((ROOT / "docs" / "chains.json").read_text())
    names = [f"traces/{m}.tar.gz" for m in MIXES]
    if set(names) != set(lock):
        raise ValueError("panel lock does not match design")
    for name in names:
        ensure(cache, name, lock[name], offline)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, mix in zip(names, MIXES, strict=True):
            reduce_model(cache / name, out, mix)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, help="reduce into this directory after all hashes pass")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    obtain(a.cache, a.out, offline=a.offline)
