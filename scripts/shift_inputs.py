"""Frozen source names and orders for the DataDecide size-shift check.

This module can validate the plan without NumPy, network access, or opening
any of the smaller checkpoints. The reducer reads only explicitly named sizes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts.artifacts import ROOT, ensure
from verify_trajectories import unique_fields, require, SUITE

DOCS = ROOT / "docs"
SEAL = "b773ec9aa92fe6f0e0912a002a0721a8596dd6d6c4d96376af39d7544bf6f9c2"
METHODS = ("large", "small", "robust", "preserve", "trained")
SOURCE_LISTS = {
    "artifacts": "earlier",
    "chains": "earlier",
    "decisions": "fit",
    "peaks": "fit",
    "ordering": "transfer",
}
REMOTE = (
    "https://huggingface.co/datasets/allenai/DataDecide-eval-instances/resolve/"
    "23f3b2e186ca6c39026e3efa00e4af397680c075/models/"
)


def sources():
    """Return the exact union of the five earlier source lists."""
    out = {}
    for file, cohort in SOURCE_LISTS.items():
        old = json.loads(
            (DOCS / (file + ".json")).read_text(encoding="utf8"), object_pairs_hook=unique_fields
        )
        for name, meta in old.items():
            if not name.startswith("traces/"):
                continue
            match = re.fullmatch(r"traces/([a-z0-9.\-]+)\.tar\.gz", name)
            require(match and meta["url"] == REMOTE + Path(name).name, "unfamiliar source")
            mix = match[1]
            require(
                mix not in out and set(meta) == {"size", "sha256", "url"},
                "duplicate or incomplete source",
            )
            out[mix] = dict(cohort=cohort, **meta)
    require(len(out) == 16, "source inventory")
    return out


def validate(plan):
    require(
        set(plan) == {"sources", "members", "orders", "batch", "suite"}
        and plan["suite"] == SUITE
        and type(plan["batch"]) is int
        and plan["batch"] == 64,
        "study configuration",
    )
    require(plan["sources"] == sources(), "unmatched source lock")
    orders = plan["orders"]
    require(set(orders) == set(METHODS), "orders")
    for order in orders.values():
        require(
            type(order) is list
            and all(type(t) is int for t in order)
            and sorted(order) == list(range(8)),
            "invalid task order",
        )
    members = plan["members"]
    require(set(members) == set(plan["sources"]), "mixture inventory")
    expected = {}
    for mix, histories in members.items():
        for key, steps in histories.items():
            m = re.fullmatch(r"([1-9][0-9]*M|1B)/(0|[1-9][0-9]*)", key)
            require(
                m
                and type(steps) is list
                and steps
                and all(type(x) is int and x >= 0 for x in steps)
                and steps == sorted(set(steps)),
                "member ledger",
            )
            size, seed = m.groups()
            if size in ("1B", "750M"):
                continue
            require(int(size[:-1]) < 750, "unexpected size")
            positive = [x for x in steps if x > 0]
            if len(positive) >= 2:
                expected[f"{mix}-{size}-{seed}"] = positive
    require({n.rsplit("-", 2)[0] for n in expected} == set(members), "empty mixture")
    return expected


def design():
    raw = (DOCS / "SHIFT.sha256").read_bytes()
    require(sha256(raw).hexdigest() == SEAL, "changed SHIFT ledger")
    for line in raw.decode("ascii").splitlines():
        digest, name = line.split(maxsplit=1)
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, "changed " + name)
    plan = json.loads(
        (DOCS / "size-shift.json").read_text(encoding="ascii"), object_pairs_hook=unique_fields
    )
    return plan, validate(plan)


def reduce_one(args):
    from scripts.datadecide import reduce_model

    cache, out, offline, mix = args
    plan, expected = design()
    meta = plan["sources"][mix].copy()
    meta.pop("cohort")
    name = f"traces/{mix}.tar.gz"
    ensure(cache, name, meta, offline)
    sizes = {item.rsplit("-", 2)[1] for item in expected if item.rsplit("-", 2)[0] == mix}
    singleton = []
    reduce_model(cache / name, out, mix, singletons=singleton, include_sizes=sizes)
    return singleton


def obtain(cache, out, *, offline, workers=1):
    plan, expected = design()
    if not 1 <= workers <= len(plan["sources"]):
        raise ValueError("invalid worker count")
    if out.resolve().is_relative_to((ROOT / "results").resolve()):
        raise ValueError("choose a new output outside published results")
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(cache, out, offline, mix) for mix in sorted(plan["sources"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        singles = sorted(row for group in pool.map(reduce_one, jobs) for row in group)
    (out / "singletons.json").write_text(
        json.dumps(singles, separators=(",", ":")) + "\n", encoding="ascii", newline="\n"
    )
    require({file.stem for file in out.glob("*.npz")} == set(expected), "run inventory mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    obtain(a.cache, a.out, offline=a.offline, workers=a.workers)
