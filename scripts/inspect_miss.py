"""Find every false release and reconstruct the exact path that cleared each failed group."""

import argparse
import csv
import gzip
from math import comb
from fractions import Fraction
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import archive, seed_for
from src.gate import audit, bucketize, full, BLOCK, SHIP
from src.bounds import RISK_DEN, LOOKS
from src.data import LANGS
from src.design import PROBE


def lower(n, k, m, x):
    return Fraction(sum(comb(m, i) * comb(n - m, k - i) for i in range(x + 1)), comb(n, k))


def find(panel, dest):
    data = archive(panel)
    ids = bucketize(data["language"], data["truth"] == data["reference"])
    mistakes = []
    with gzip.open(dest / "trials.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["method"] != "focused" or int(row["block"]):
                continue
            j = int(row["candidate"])
            r = int(row["repeat"])
            wrong = data["candidates"][j] != data["truth"]
            if full(ids, wrong) != BLOCK:
                continue
            record = audit(
                ids, data["risk"], lambda i: wrong[i], seed_for(j, r), detail=True, **PROBE
            )
            if record.outcome != SHIP or record.calls != int(row["calls"]):
                raise ArithmeticError("could not reproduce bad decision")
            for g, idx in enumerate(ids):
                f_count = int(wrong[idx].sum())
                target = len(idx) // 20 + 1
                if f_count < target:
                    continue
                end = [x for x in record.checks if x["group"] == g and x["phase"] == "check"][-1]
                bound = lower(end["n"], end["bad"], end["m"], end["x"])
                if bound * RISK_DEN * len(LOOKS) > 1:
                    raise ArithmeticError("invalid early stop")
                mistakes.append(
                    dict(
                        candidate=j,
                        repeat=r,
                        seed=seed_for(j, r),
                        locale=LANGS[g],
                        eligible=len(idx),
                        failures=f_count,
                        first_block=target,
                        seen_in_probe=len(idx) - end["n"],
                        probe_failures=target - end["bad"],
                        remaining_population=end["n"],
                        remaining_bad=end["bad"],
                        sampled=end["m"],
                        hits=end["x"],
                        one_sided_tail=float(bound),
                        limit=1 / (RISK_DEN * len(LOOKS)),
                        calls=record.calls,
                        rounds=record.rounds,
                        checks=record.checks,
                    )
                )
    (dest / "misses.json").write_text(json.dumps(mistakes, indent=2) + "\n")
    print(f"Reconstructed {len(mistakes)} missed locale(s).")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    find(a.panel, a.dest)
