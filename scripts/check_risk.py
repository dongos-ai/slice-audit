"""Count complete binary orderings at both null boundaries. No Monte Carlo."""

from collections import defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import json
from math import comb
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bounds import BLOCK, SHIP, MORE, LOOKS, RISK_DEN, decision


@lru_cache(maxsize=4096)
def count_paths(n, bad, f, groups=8):
    """Compress histories by sample size and hits. Count every suffix exactly once."""
    total = comb(n, f)
    alive = {0: 1}
    resolved = {SHIP: 0, BLOCK: 0}
    previous = 0
    for m in [q for q in LOOKS if q < n] + [n]:
        next_paths = defaultdict(int)
        block = m - previous
        choices = [comb(block, j) for j in range(min(f, block) + 1)]
        for x, count in alive.items():
            for j in range(max(0, f - x - (n - m)), min(block, f - x) + 1):
                next_paths[x + j] += count * choices[j]
        alive = {}
        for x, count in next_paths.items():
            vote = decision(n, bad, m, x, groups)
            if vote == MORE:
                alive[x] = count
            else:
                resolved[vote] += count * comb(n - m, f - x)
        previous = m
    if alive or sum(resolved.values()) != total:
        raise ArithmeticError("paths dropped or double counted")
    return {name: Fraction(v, total) for name, v in resolved.items()}


def audit_conditions(folder):
    with (folder / "locales.csv").open() as f:
        sizes = {(int(r["old_correct"]), int(r["first_block"])) for r in csv.DictReader(f)}
    observed = json.loads((folder / "examples.json").read_text())
    for record in observed.values():
        for s in record["checks"]:
            if s["phase"] == "check" and s["m"] == 0 and 0 < s["bad"] <= s["n"]:
                sizes.add((int(s["n"]), int(s["bad"])))
    records = []
    for n, bad in sorted(sizes):
        false_ship = count_paths(n, bad, bad)[SHIP]
        false_block = count_paths(n, bad, bad - 1)[BLOCK]
        if false_ship > Fraction(1, RISK_DEN) or false_block > Fraction(1, 8 * RISK_DEN):
            raise ArithmeticError("risk budget exceeded")
        records.append(
            dict(
                remaining=n,
                first_block=bad,
                false_clear_at_boundary=float(false_ship),
                false_alarm_at_boundary=float(false_block),
            )
        )
    with (folder / "risk_checks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("Integer path-count verification passed on", len(records), "distinct suffix states.")


if __name__ == "__main__":
    audit_conditions(Path(sys.argv[1]))
