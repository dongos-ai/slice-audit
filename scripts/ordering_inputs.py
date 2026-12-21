"""Fetch or reduce just the three frozen task-order transfer archives."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from scripts.artifacts import ensure, ROOT
from verify_trajectories import N, SCHEDULE, SUITE, require


MIXTURES = ("dclm-baseline-top-fw-10p", "dolma1.7-no-flan", "falcon-with-cc-top-tulu-10p")
FIELDS = ["mixture", "size", "seed", "step", "items", "suite", "hits_sha256"]


def design():
    for name in ("ORDERING", "FITTED-ORDER"):
        seal = ROOT / "docs" / (name + ".sha256")
        for line in seal.read_text(encoding="ascii").splitlines():
            digest, filename = line.split(maxsplit=1)
            require(sha256((ROOT / filename).read_bytes()).hexdigest() == digest, "changed " + filename)
    lock = json.loads((ROOT / "docs/ordering.json").read_text(encoding="ascii"))
    names = [f"traces/{m}.tar.gz" for m in MIXTURES]
    require(sorted(lock) == names, "wrong transfer input set")
    for name in names:
        meta = lock[name]
        require(meta["url"] == "https://huggingface.co/datasets/allenai/DataDecide-eval-instances/"
                "resolve/23f3b2e186ca6c39026e3efa00e4af397680c075/models/" + Path(name).name,
                "unexpected archive origin")
    return lock


def obtain(cache, out=None, *, offline=False):
    lock = design()
    if out is not None and (out.exists() or out.is_symlink()):
        raise FileExistsError("choose a new transfer directory")
    for name, meta in lock.items():
        ensure(cache, name, meta, offline)
    if out is None:
        return
    from scripts.datadecide import reduce_model

    out.mkdir(exist_ok=False, parents=True)
    short = []
    for name, mix in zip(lock, MIXTURES, strict=True):
        reduce_model(cache / name, out, mix, singletons=short)
    excluded = {r[:3]: r for r in short}
    require(len(excluded) == len(short), "duplicate singleton")
    with (out / "ineligible.csv").open("x", encoding="ascii", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(FIELDS)
        for mix in MIXTURES:
            for size, seed in sorted(SCHEDULE):
                if (out / f"{mix}-{size}-{seed}.npz").exists():
                    require((mix, size, seed) not in excluded, "overlapping exclusions")
                    continue
                record = excluded.pop((mix, size, seed), None)
                if record:
                    require(record[4:6] == (N, SUITE), "unaligned excluded model")
                    w.writerow(record)
                else:
                    w.writerow([mix, size, seed, "", 0, "", ""])
    require(not excluded, "unexpected singleton identity")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    obtain(a.cache, a.out, offline=a.offline)
