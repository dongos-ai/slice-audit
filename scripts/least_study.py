"""Price a least-group report on the locked incumbent panel."""

from functools import partial
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.coverage_study import checked
from scripts.decisions import evaluate, REPS
from scripts.restarts import publish
from src.least import audit_least

COUNT = 32
DEPTH = 256
POLICIES = ("fresh", "words", "least", "shared")


def partition(sizes):
    if any(n < COUNT for n in sizes):
        raise ValueError("task too small for 32 groups")
    return tuple(np.minimum(np.arange(n) // (n // COUNT), COUNT) for n in sizes)


def marked(sizes, initial, offers, choose, score, *, groups, seeds, anchor=False):
    """Reconstruct the expected public transcript without using model answers."""
    position = 0

    def release(report):
        nonlocal position
        if type(report) is not tuple or len(report) != len(sizes) or position >= offers:
            raise ArithmeticError("wrong marker report shape")
        for task, (j, labels) in enumerate(zip(report, groups, strict=True)):
            rng = np.random.default_rng([seeds[position + 1], task])
            if position == 0:
                ids = np.random.default_rng([seeds[0], task]).permutation(len(labels))
                counts = np.bincount(labels[ids[:DEPTH]], minlength=COUNT)[:COUNT]
                ties = np.flatnonzero(counts == counts.min())
                expected = ties[int(rng.integers(len(ties)))]
            else:
                expected = rng.integers(COUNT)
            if type(j) is not int or j != expected:
                raise ArithmeticError("incorrect public marker")
        position += 1

    rows = audit_least(sizes, initial, offers, choose, score, groups=groups, count=COUNT,
                       depth=DEPTH, disclose=release, seeds=seeds, anchor=anchor)
    if position != offers:
        raise ArithmeticError("missing marker report")
    return rows


def schedules(sizes):
    groups = partition(sizes)
    return {
        "fresh": partial(checked, groups=tuple(np.arange(n) for n in sizes)),
        "words": partial(checked, groups=groups),
        "least": partial(marked, groups=groups),
        "shared": partial(checked, groups=tuple(np.zeros(n, dtype=int) for n in sizes)),
    }


def one(job):
    path, _, _ = job
    with np.load(path, allow_pickle=False) as z:
        sizes = tuple(map(int, z["sizes"]))
        keys = tuple(map(str, z["steps"]))
        hits = dict(zip(keys, z["hits"], strict=True))
    methods = schedules(sizes)
    if tuple(methods) != POLICIES:
        raise ValueError("policy order changed")
    return evaluate(sizes, keys, hits, path.stem, REPS, coverage=methods)


if __name__ == "__main__":
    publish(one, POLICIES, ("fresh", "shared"), __doc__)
