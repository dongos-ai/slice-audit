"""A standard-library audit of two outcomes for the same model update."""

from pathlib import Path
import json
import csv
from fractions import Fraction
from math import comb
from statistics import mean
from src.bounds import decision, BLOCK, SHIP, RISK_DEN, LOOKS

HERE = Path(__file__).resolve().parent
P = HERE / "results"


def main():
    with (P / "updates.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (P / "locales.csv").open() as f:
        groups = list(csv.DictReader(f))
    with (P / "misses.json").open() as f:
        example = json.load(f)[0]
    n = int(example["candidate"])
    row = rows[n]
    group = next(g for g in groups if g["locale"] == example["locale"] and int(g["candidate"]) == n)
    eligible = int(group["old_correct"])
    cutoff = eligible // 20 + 1
    lost = int(group["lost"])
    hit = json.loads((P / "examples.json").read_text())[str(n)]
    print(f"Update {n}, accuracy change {float(row['net_change']) * 100:+.2f} percentage points")
    print(f"{group['locale']} lost {lost}/{eligible} previously correct. Block at {cutoff}.")
    print(f"Repeat 0: {hit['outcome']} after {hit['calls']:,} total requests.")
    N, b, m, x = (example[k] for k in ["remaining_population", "remaining_bad", "sampled", "hits"])
    p = Fraction(sum(comb(m, i) * comb(N - m, b - i) for i in range(x + 1)), comb(N, b))
    threshold = Fraction(1, RISK_DEN * len(LOOKS))
    verdict = decision(N, b, m, x, 8)
    if not (p <= threshold and verdict == SHIP and lost >= cutoff and hit["outcome"] == BLOCK):
        raise ArithmeticError("stored decision audit failed")
    print(
        f"Repeat {example['repeat']}: {verdict} after {example['calls']:,} requests. This was a miss."
    )
    print(
        f"The random stage saw {x} hits in {m} draws. Exact lower tail {float(p):.6f} <= {float(threshold):.6f}."
    )
    mean_gate = mean(float(r["focused_calls"]) for r in rows)
    mean_uniform = mean(float(r["uniform_gate_calls"]) for r in rows)
    print(f"{len(rows)} updates, {sum(r['truth'] == 'block' for r in rows)} blocking.")
    print(
        f"Mean requests {mean_gate:,.1f} focused vs {mean_uniform:,.1f} uniform ({1 - mean_gate / mean_uniform:.1%} fewer)."
    )
    print("This checks recorded decisions. Run replay.py for the complete randomized experiment.")


if __name__ == "__main__":
    main()
