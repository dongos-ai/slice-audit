"""Inspect the 15 timed uniform/routed ARC pairs without running either model.

Both trials pay for every requested question. A common ID across two trials
is workload overlap only. Eligibility uses the other task's 64-item pilot.
"""

import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_scale as check
from verify_trajectories import require, unique_fields


@dataclass(frozen=True)
class Pair:
    size: str
    rep: int
    flips: tuple
    split: str
    same_batches: bool
    aligned: int
    prefix: int
    both: int
    avoided: int
    extra: int
    choice_saving: int
    time_saving: float

    @property
    def saved(self):
        return self.avoided - self.extra

    @property
    def union(self):
        return self.both + self.avoided + self.extra


def compare(size, rep, uniform, routed, prior, current):
    """Compare two validated trials by their issued IDs, retaining batch boundaries."""
    n = sum(check.arc.SIZES)
    require(len(prior) == len(current) == n, "incorrect panel length")
    sequences = []
    for row, method in ((uniform, "uniform"), (routed, "routed")):
        require(
            (row["method"], row["rep"], row["seed"]) == (method, rep, check.seed(size, rep)),
            "unpaired method, repetition or seed",
        )
        ids = [q for batch in row["batches"] for q in batch]
        require(
            len(ids) == row["questions"] == len(set(ids))
            and all(type(q) is int and 0 <= q < n for q in ids),
            "invalid IDs or charges",
        )
        sequences.append(ids)
    u, r = sequences
    require(uniform["batches"] and routed["batches"], "empty trial")
    pilot = uniform["batches"][0]
    cut = check.arc.SIZES[0]
    require(
        pilot == routed["batches"][0] and len(pilot) == 128
        and all(q < cut for q in pilot[:64]) and all(q >= cut for q in pilot[64:]),
        "unequal or invalid pilot",
    )
    flips = tuple(sum(prior[q] != current[q] for q in ids) for ids in (pilot[:64], pilot[64:]))
    split = "".join(task for task, other in zip("CE", reversed(flips)) if other <= 7)
    same = uniform["batches"] == routed["batches"]
    if not split:
        require(
            same and all(uniform[k] == routed[k] for k in ("decision", "reason", "choices")),
            "unsplit policies diverged",
        )
    aligned = sum(a == b for a, b in zip(u, r))
    prefix = next((i for i, (a, b) in enumerate(zip(u, r)) if a != b), min(len(u), len(r)))
    both = len(set(u).intersection(r))
    return Pair(
        size, rep, flips, split, same, aligned, prefix, both, len(u) - both, len(r) - both,
        uniform["choices"] - routed["choices"], 1 - routed["seconds"] / uniform["seconds"],
    )


def pairs(root=check.ROOT):
    """Reuse the deposited census, likelihood, rotation and timed request checks."""
    root = Path(root)
    prior, truth, choices, meta = check.calibration(root / "arc")
    revisions = check.pins()
    out = []
    for size in check.SIZES:
        with gzip.open(root / "scale" / f"{size}.json.gz", "rt", encoding="utf8") as f:
            data = json.load(f, object_pairs_hook=unique_fields)
        check.identity(data, size, revisions[size], meta)
        pred = check.predictions(data, choices)
        current = bytes(x == y for x, y in zip(pred, truth, strict=True))
        verdict = check.score(prior, current)["decision"]
        runs = check.timed(data, choices, prior, current, verdict)
        for rep in range(3):
            out.append(compare(size, rep, runs[rep, "uniform"], runs[rep, "routed"], prior, current))
    return out


def report(rows):
    print("U = uniform, R = routed. Flips count changes in correctness on each 64-question pilot.")
    print("Challenge/Easy. A task can split if the other has at most 7 flips. A dash means neither.")
    print(" Size Rep   C/E Split Same Aligned Prefix Both/union U-only R-only Saved Choices   Time")
    for p in rows:
        flips = f"{p.flips[0]}/{p.flips[1]}"
        overlap = f"{p.both}/{p.union}"
        same = "yes" if p.same_batches else "no"
        print(
            f"{p.size:>5} {p.rep:3} {flips:>5} {p.split or '-':>5} {same:>4} {p.aligned:7} "
            f"{p.prefix:6} {overlap:>10} {p.avoided:6} {p.extra:6} {p.saved:+5} "
            f"{p.choice_saving:+7} {p.time_saving:+6.1%}"
        )
    total = len(rows)
    print("Same requires identical ordered batches. Aligned counts matching positions in the")
    print("flattened ID lists. Prefix stops at the first difference. Both/union ignores order.")
    print("Saved and Choices are U minus R. Time is 1 minus R/U for that pair.")
    print(
        f"{sum(p.same_batches for p in rows)}/{total} identical request sequences, "
        f"{sum(not p.split for p in rows)}/{total} without an eligible split."
    )
    print(
        f"R avoided {sum(p.avoided for p in rows):,} questions and added "
        f"{sum(p.extra for p in rows):,} across pairs. "
        f"Net saved {sum(p.saved for p in rows):+,}."
    )
    print("Cache credit is zero. Each trial pays for every ID. Identical requests rule out")
    print("fewer scores as the source of a time difference. Policy overhead and timing noise remain.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=check.ROOT, help="results directory")
    report(pairs(parser.parse_args().root))
