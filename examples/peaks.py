"""Replay a real development trajectory through the installed peak auditor.

Run python examples/peaks.py from a checkout after installing the package.
Each lookup simulates a purchase from a fixed table of recorded answers.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
from sliceaudit.peak import audit_peaks


def main():
    root = Path(__file__).resolve().parents[1]
    archive = root / "results/decision_inputs/falcon-with-cc-750M-2.npz"
    with np.load(archive, allow_pickle=False) as panel:
        sizes = tuple(map(int, panel["sizes"]))
        tasks = tuple(map(str, panel["tasks"]))
        steps = tuple(map(str, panel["steps"]))
        answers = dict(zip(steps, panel["hits"], strict=True))

    def choose(incumbent, decisions):
        # Keep offering the next checkpoint, even after a rejection.
        return steps[1 + len(decisions)]

    def score(model, ids):
        calls.append(model)
        return answers[model][ids]  # True means correct.

    print(archive.stem, "| peak rule on all", len(steps) - 1, "offers")
    reference = None
    for policy in ("complete", "eager", "commit", "record", "terminal", "lazy"):
        calls = []
        records = audit_peaks(sizes, steps[0], len(steps) - 1, choose, score, policy=policy)
        path = [(r.decision, r.next_incumbent, r.failed_task) for r in records]
        if reference is None:
            reference = path
        elif path != reference:
            raise ArithmeticError(f"{policy} diverged from the peak census")
        switches = sum(a != b for a, b in pairwise(calls))
        print(f"{policy:8} {sum(r.paid for r in records):8,} purchases  {switches:5,} switches")

    # Explain the first disagreement using the full archive after the audits.
    # Until then both rules have exactly the same set of accepted models.
    offsets = np.cumsum((0,) + sizes[:-1])
    counts = {k: np.add.reduceat(v, offsets, dtype=np.int64) for k, v in answers.items()}
    tolerance = 3 * np.array(sizes) // 100
    accepted = [steps[0]]
    for row in records:
        current, new = accepted[-1], row.challenger
        local_pass = np.all(counts[new] >= counts[current] - tolerance)
        if row.decision == "ship":
            accepted.append(new)
        elif local_pass:
            g = row.failed_task
            best = max(accepted, key=lambda key: counts[key][g])
            print(f"First local pass blocked by the peak rule at step {new}")
            print(f"{tasks[g]} | {sizes[g]} questions | allowed drop {tolerance[g]}")
            for label, step in (("peak", best), ("incumbent", current), ("offer", new)):
                print(f"{label:9} step {step:>6}  {counts[step][g]:,} correct")
            return
    raise ArithmeticError("expected a drift case on this development trajectory")


if __name__ == "__main__":
    main()
