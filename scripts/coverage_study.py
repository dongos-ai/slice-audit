"""Reprice interleaving at six resolutions on the locked incumbent panel."""

from functools import partial
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.decisions import evaluate, REPS
from scripts.restarts import publish
from src.coverage import audit_coverage

LEVELS = {"fresh": None, "g512": 512, "g128": 128, "g32": 32, "g8": 8, "shared": 1}


def partition(sizes, g):
    # Item IDs are local to each task and independent of model outputs.
    return tuple(np.arange(n, dtype=np.int64) * (n if g is None else min(g, n)) // n for n in sizes)


def checked(sizes, initial, offers, choose, score, *, groups, seeds):
    """Validate every *complete planned* label sequence against the fresh draw."""
    calls = 0

    def disclose(words):
        nonlocal calls
        if type(words) is not tuple or len(words) != len(sizes) or calls >= offers:
            raise ArithmeticError("wrong coverage report shape")
        for i, (w, labels) in enumerate(zip(words, groups, strict=True)):
            order = np.random.default_rng([seeds[calls + 1], i]).permutation(len(labels))
            if type(w) is not tuple or w != tuple(labels[order].tolist()):
                raise ArithmeticError("truncated or changed coverage report")
        calls += 1

    rows = audit_coverage(
        sizes, initial, offers, choose, score, groups=groups, seeds=seeds, disclose=disclose
    )
    if calls != offers:
        raise ArithmeticError("missing report")
    return rows


def schedules(sizes):
    return {name: partial(checked, groups=partition(sizes, g)) for name, g in LEVELS.items()}


def one(job):
    path, _, _ = job
    with np.load(path, allow_pickle=False) as z:
        sizes = tuple(map(int, z["sizes"]))
        keys = tuple(map(str, z["steps"]))
        hits = dict(zip(keys, z["hits"], strict=True))
    return evaluate(sizes, keys, hits, path.stem, REPS, coverage=schedules(sizes))


if __name__ == "__main__":
    publish(one, tuple(LEVELS), ("fresh", "shared"), __doc__)
