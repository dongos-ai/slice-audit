"""Compare incumbent and successive exchanges using the original least-group controls."""

from functools import partial
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.coverage_study import checked
from scripts.decisions import REPS, evaluate
from scripts.least_study import marked, partition
from scripts.restarts import publish

METHODS = ("fresh", "least", "anchor", "shared")
CONTROLS = ("fresh", "least", "shared")


def schedules(sizes):
    groups = partition(sizes)
    return {
        "fresh": partial(checked, groups=tuple(np.arange(n) for n in sizes)),
        "least": partial(marked, groups=groups),
        "anchor": partial(marked, groups=groups, anchor=True),
        "shared": partial(checked, groups=tuple(np.zeros(n, dtype=int) for n in sizes)),
    }


def one(job):
    path, _, _ = job
    with np.load(path, allow_pickle=False) as z:
        sizes = tuple(map(int, z["sizes"]))
        keys = tuple(map(str, z["steps"]))
        hits = dict(zip(keys, z["hits"], strict=True))
    methods = schedules(sizes)
    if tuple(methods) != METHODS:
        raise ValueError("policy order changed")
    return evaluate(sizes, keys, hits, path.stem, REPS, coverage=methods)


if __name__ == "__main__":
    publish(one, METHODS, CONTROLS, __doc__)
