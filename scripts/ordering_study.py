"""Run the four frozen task orders on reduced transfer trajectories, without fitting."""

import argparse
import csv
import gzip
from itertools import pairwise
import json
from pathlib import Path

import numpy as np

from scripts.datadecide import TASKS
from scripts.ordering_inputs import FIELDS, MIXTURES, ROOT, SCHEDULE, SUITE, design
from scripts.peak_study import exercise


METHODS = ("small", "large", "greedy", "trained")
SIZES = (1172, 2376, 3270, 1221, 500, 1838, 1954, 1267)
BATCH = 64


def orders():
    """Check the frozen design before reading any transfer answers."""
    design()
    fit = json.loads((ROOT / "docs/fitted-order.json").read_text(encoding="ascii"))
    if fit["batch"] != BATCH or fit["names"] != list(TASKS) or fit["sizes"] != list(SIZES):
        raise ValueError("unexpected training suite or batch")
    tasks = range(len(SIZES))
    small = tuple(sorted(tasks, key=SIZES.__getitem__))
    result = dict(
        small=small,
        large=small[::-1],
        greedy=tuple(fit["plan"]["greedy"]),
        trained=tuple(fit["plan"]["order"]),
    )
    for order in result.values():
        if any(type(i) is not int for i in order) or sorted(order) != list(tasks):
            raise ValueError("invalid frozen task permutation")
    return result


def _inputs(folder):
    """Run each eligible file once. Never infer exclusion from a missing file."""
    expected = {(mix, size, str(seed)) for mix in MIXTURES for size, seed in SCHEDULE}
    with (folder / "ineligible.csv").open(encoding="ascii", newline="") as f:
        rows = csv.reader(f, strict=True)
        if next(rows, None) != FIELDS:
            raise ValueError("unexpected transfer exclusion fields")
        for row in rows:
            key = tuple(row[:3])
            if len(row) != len(FIELDS) or key not in expected:
                raise ValueError("duplicate or unknown transfer exclusion")
            expected.remove(key)
    files = sorted(folder.glob("*.npz"))
    if not files or {f.name for f in files} != {"-".join(key) + ".npz" for key in expected}:
        raise ValueError("missing or unexpected transfer trajectory")
    return files


def study(path, orders):
    """Keep suite columns fixed. Only the order of task visits changes."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as source:
        if sorted(source.files) != ["hits", "identity", "sizes", "steps", "tasks"]:
            raise ValueError("unexpected trajectory members")
        sizes, steps, hits = source["sizes"], source["steps"], source["hits"]
        if (
            sizes.dtype.kind not in "iu"
            or sizes.tolist() != list(SIZES)
            or source["tasks"].tolist() != list(TASKS)
            or source["identity"].tolist() != SUITE
        ):
            raise ValueError("different task suite or item identity")
        if (
            steps.ndim != 1
            or steps.dtype.kind not in "iu"
            or len(steps) < 2
            or steps[0] <= 0
            or any(a >= b for a, b in pairwise(steps))
            or hits.dtype != np.bool_
            or hits.shape != (len(steps), sum(SIZES))
            or np.any(hits.view(np.uint8) > 1)
        ):
            raise ValueError("invalid steps or correctness matrix")
    names = list(map(str, steps))
    hits.flags.writeable = False
    audits = {
        label: exercise(names, hits, SIZES, "record", orders[label], BATCH) for label in METHODS
    }
    histories = {tuple(r["decision"] for r in rows) for rows in audits.values()}
    if len(histories) != 1 or len(next(iter(histories))) != len(steps) - 1:
        raise ArithmeticError("incomplete or different promotions across task orders")
    return dict(run=path.stem, steps=steps.tolist(), audits=audits)


def produce(results, out):
    frozen = orders()
    paths = _inputs(Path(results) / "ordering_inputs")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    for path in paths:
        record = study(path, frozen)
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        dest = out / (path.stem + ".json.gz")
        with dest.open("xb") as f:
            with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream:
                stream.write(encoded.encode("ascii"))
        print(path.stem, len(record["steps"]) - 1, "offers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="root containing ordering_inputs")
    parser.add_argument("out", type=Path, help="new directory for per-run receipts")
    args = parser.parse_args()
    produce(args.results, args.out)


if __name__ == "__main__":
    main()
