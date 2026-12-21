"""Measure cumulative drops on the original census path. No sampled verdicts."""

import argparse
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verify_decisions import OFFSETS, ROOT, TASKS, check_table, panels, require  # noqa: E402


def replay(name, steps, counts, tasks=TASKS):
    """Count a release at most once per comparator, even if several tasks fell."""
    rows, worst = [], None
    accepted = initial = peak = incumbent = 0
    best = [0] * len(tasks)  # Earliest accepted step attaining each task maximum.
    for j, step in enumerate(steps[1:], 1):
        scores = counts[j]
        ship = all(
            100 * (old - new) <= 3 * n
            for old, new, n in zip(counts[incumbent], scores, tasks.values(), strict=True)
        )
        rows.append(
            dict(
                run=name,
                offer=j - 1,
                ref=steps[incumbent],
                step=step,
                truth="ship" if ship else "block",
            )
        )
        if not ship:
            continue
        accepted += 1
        below_initial = below_peak = False
        for g, (task, n) in enumerate(tasks.items()):
            before, now = counts[best[g]][g], scores[g]
            below_initial |= 100 * (counts[0][g] - now) > 3 * n
            below_peak |= 100 * (before - now) > 3 * n
            drop = Fraction(before - now, n)
            if worst is None or drop > worst["drop"]:
                worst = dict(
                    drop=drop,
                    run=name,
                    task=task,
                    n=n,
                    peak=steps[best[g]],
                    ref=steps[incumbent],
                    step=step,
                    high=before,
                    local=counts[incumbent][g],
                    now=now,
                )
            if now > before:
                best[g] = j
        initial += below_initial
        peak += below_peak
        incumbent = j
    return rows, (accepted, initial, peak), worst


def check(root=ROOT):
    census, runs, worst = [], {}, None
    for name, _, _, steps, hits, _ in panels(root / "decision_inputs"):
        counts = [[row.count(1, a, b) for a, b in pairwise(OFFSETS)] for row in hits]
        rows, runs[name], example = replay(name, steps, counts)
        census.extend(rows)
        if example and (worst is None or example["drop"] > worst["drop"]):
            worst = example
    require(len(runs) == 18 and len(census) == 500 and worst is not None, "wrong incumbent panel")
    check_table(root / "decisions/census.csv", census)
    return runs, worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=ROOT)
    runs, w = check(parser.parse_args().results)
    print("Census releases with any task down more than 3 percentage points")
    print(f"{'Run':39}  Shipped  vs initial  vs peak")
    for name, (shipped, initial, peak) in runs.items():
        print(f"{name:39} {shipped:8} {initial:11} {peak:8}")
    for label, tally in (("Total releases", sum), ("Runs affected", lambda x: sum(map(bool, x)))):
        a, b, c = map(tally, zip(*runs.values()))
        print(f"{label:39} {a:8} {b:11} {c:8}")
    print(f"Worst drop {float(100 * w['drop']):.4f} points on {w['run']} / {w['task']}")
    print(f"Correct out of {w['n']} at peak, incumbent and release")
    for field, value in (("peak", "high"), ("ref", "local"), ("step", "now")):
        print(f"  step {w[field]:6}  {w[value]:4}")
    print("The census path stays fixed. No sampled audits enter these counts.")
