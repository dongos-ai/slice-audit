"""Select a pilot configuration on dev, never on test."""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gate import audit, bucketize, full, low_margin, BLOCK


def screen(folder, output):
    data = np.load(folder / "pilot.npz")
    sets = bucketize(data["group"], data["good"])
    risk = low_margin(data["base"])
    candidates = [(0, 0, 0)] + [
        (p, e, t) for p in [32, 64, 128] for e in [256, 512, 768] for t in [0.10, 0.20, 0.30]
    ]
    rows = []
    for p, e, t in candidates:
        costs = [[], []]
        wrong = 0
        for j, cc in enumerate(data["correct"]):
            errors = ~cc
            truth = full(sets, errors)
            for seed in range(12):
                r = audit(sets, risk, lambda i: errors[i], 731 + seed, prefix=p, extra=e, trigger=t)
                costs[int(truth == BLOCK)].append(r.calls)
                wrong += r.outcome != truth
        row = dict(
            prefix=p,
            extra=e,
            trigger=t,
            calls=np.mean(costs[0] + costs[1]),
            ship=np.mean(costs[0]),
            block=np.mean(costs[1]),
            errors=wrong,
        )
        rows.append(row)
    rows.sort(key=lambda r: r["calls"])
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Best", rows[0])
    print("No probes", next(r for r in rows if not r["prefix"]))


if __name__ == "__main__":
    screen(Path(sys.argv[1]), Path(sys.argv[2]))
