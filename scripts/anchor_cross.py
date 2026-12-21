"""Post-design accounting diagnostic for successive and incumbent exchanges.

Cross each recorded path (challengers, promotions and every task's stopping
depths) with both exchange rules. Off-diagonals force those choices even if
the audit would have stopped elsewhere. They have no live-policy verdict.
Use verify_anchor.py --exact separately to verify the actual stopping rules.
"""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_decisions as v
from verify_anchor import POLICIES
from verify_least import GROUPS, PREFIX, index
from verify_trajectories import require


@dataclass(frozen=True)
class Stop:
    ref: str
    depths: tuple[int, ...]
    ship: bool
    paid: int


def read_path(rows, run, rep, policy, steps):
    """Check identities before matching offers by their common challenger."""
    ref = str(steps[0])
    path = []
    for i, step in enumerate(steps[1:]):
        row = next(rows, None)
        where = f"{run} rep {rep} {policy} offer {i}"
        require(
            row is not None
            and None not in row
            and None not in row.values()
            and tuple(row[k] for k in v.HEADER[:6])
            == (run, str(rep), policy, str(i), ref, str(step))
            and row["decision"] in ("ship", "block"),
            where + " identity or verdict",
        )
        ship = row["decision"] == "ship"
        if policy in ("least", "anchor"):
            depths = tuple(int(row[t]) for t in v.TASKS)
            n = sum(depths)
            paid = int(row["paid"])
            require(
                all(0 < d <= s for d, s in zip(depths, v.SIZES, strict=True))
                and n == int(row["candidate"])
                and n <= paid <= 2 * n
                and paid - n == int(row["reference"])
                and 2 * n - paid == int(row["reuse"]),
                where + " charges",
            )
            path.append(Stop(ref, depths, ship, paid))
        if ship:
            ref = str(step)
    return path


def schedule(run, rep, offers):
    """Regenerate the first group words and all disclosures once for both paths."""
    words = []
    ties = []
    for order in v.draw(run, rep, "all"):
        width = len(order) // GROUPS
        word = bytes(min(item // width, GROUPS) for item in order)
        words.append(word)
        counts = [word.count(j, 0, PREFIX) for j in range(GROUPS)]
        low = min(counts)
        ties.append([j for j, count in enumerate(counts) if count == low])
    marks = []
    for i in range(offers):
        key = f"chain-1/release/{run}/{rep}/{i}".encode()
        seed = int.from_bytes(sha256(key).digest()[:16], "big")
        if i == 0:
            marks.append(tuple(t[index(seed, g, len(t))] for g, t in enumerate(ties)))
        else:
            marks.append(tuple(index(seed, g, GROUPS) for g in range(len(words))))
    return tuple(words), marks


@lru_cache(maxsize=GROUPS**2)
def swap(a, b):
    pair = bytes((a, b))
    return bytes.maketrans(pair, pair[::-1])


def exchange(base, new):
    words, old = base
    return tuple(
        w if a == b else w.translate(swap(a, b)) for w, a, b in zip(words, old, new, strict=True)
    ), new


def charge(cache, words, stop, counts):
    """Every label draws a prefix of its own fixed private queue, residual included.

    A challenger appears for the first time. A promotion keeps just its paid
    prefixes. Otherwise the incumbent keeps the componentwise maximum.
    """
    paid = sum(stop.depths)
    for g, (word, d) in enumerate(zip(words, stop.depths, strict=True)):
        key = word, d
        if key not in counts:
            counts[key] = tuple(word.count(j, 0, d) for j in range(GROUPS + 1))
        prefix = counts[key]
        union = tuple(map(max, cache[g], prefix))
        paid += sum(union) - sum(cache[g])
        cache[g] = prefix if stop.ship else union
    return paid


def price(least, anchor, words, marks):
    """Return a two-by-two bill, indexed by recorded path then exchange rule."""
    require(len(least) == len(anchor) == len(marks) > 0, "unpaired offers")
    out = Counter(trials=1, offers=len(marks), later=max(0, len(marks) - 2))
    out["trial_verdict_diff"] = int(
        any(x.ship != y.ship for x, y in zip(least, anchor, strict=True))
    )
    previous = words, marks[0]
    bases = {"L": previous, "A": previous}
    caches = {k: [(0,) * (GROUPS + 1)] * len(words) for k in ("LL", "LA", "AL", "AA")}
    for i, (left, right, mark) in enumerate(zip(least, anchor, marks, strict=True)):
        previous = exchange(previous, mark)
        anchored = {p: exchange(base, mark) for p, base in bases.items()}
        counts = {}  # Only identical (full task word, depth) pairs can share counts.
        for p, stop in (("L", left), ("A", right)):
            if stop.ship:
                bases[p] = anchored[p]
            for rule, plan in (("L", previous), ("A", anchored[p])):
                cell = p + rule
                bill = charge(caches[cell], plan[0], stop, counts)
                if p == rule:
                    require(bill == stop.paid, f"offer {i} {cell} diagonal charge")
                out[cell] += bill
        # Compare actual plans, including differences inherited through a promotion.
        changed = sum(a != b for a, b in zip(previous[0], anchored["A"][0], strict=True))
        out["word_diff"] += changed > 0
        out["task_word_diff"] += changed
        if i >= 2:
            out["prior_block_L"] += not least[i - 1].ship
            out["prior_block_A"] += not anchor[i - 1].ship
            out["block_word_diff"] += not anchor[i - 1].ship and changed > 0
        if left.ref == right.ref:
            depth = left.depths != right.depths
            bill = left.paid != right.paid
            out["matched"] += 1
            out["matched_word"] += changed > 0
            out["matched_depth"] += depth
            out["matched_bill"] += bill
            out["matched_both"] += depth and bill
    return out


def attribution(c):
    """Exact savings from L to A, averaged over the two switch orders."""
    rule = Fraction((c["LL"] - c["LA"]) + (c["AL"] - c["AA"]), 2)
    path = Fraction((c["LL"] - c["AL"]) + (c["LA"] - c["AA"]), 2)
    require(rule + path == c["LL"] - c["AA"], "attribution mismatch")
    return rule, path


def analyze(root):
    runs = {}
    with gzip.open(Path(root) / "anchor/offers.csv.gz", "rt", encoding="utf8", newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == v.HEADER, "offer schema")
        for run, _, _, steps, _, _ in v.panels(Path(root) / "decision_inputs"):
            totals = runs[run] = Counter()
            for rep in range(v.REPS):
                paths = {p: read_path(rows, run, rep, p, steps) for p in POLICIES}
                plans = schedule(run, rep, len(steps) - 1)
                try:
                    totals.update(price(paths["least"], paths["anchor"], *plans))
                except ValueError as exc:
                    raise ValueError(f"{run} rep {rep} {exc}") from exc
        require(runs and next(rows, None) is None, "empty or trailing offers")
    return runs


def report(runs):
    total = Counter()
    for row in runs.values():
        total.update(row)
    rule, path = attribution(total)
    # Match the study's equal-run estimand. Each run uses its own successive bill.
    means = [sum(attribution(r)[j] / r["LL"] for r in runs.values()) / len(runs) for j in range(2)]
    print("Post-design diagnostic. Each cell counts paid model-question scores.")
    print("Frozen path            Successive rule     Anchor rule")
    for p, label in (("L", "Successive"), ("A", "Anchor")):
        print(f"{label:20} {total[p + 'L']:>17,} {total[p + 'A']:>15,}")
    print("Off-diagonals force recorded depths and promotions. They are accounting scenarios only.")
    print("Savings from successive to anchor, averaging both switch orders")
    print(
        f"  Total   {float(rule + path):+,.1f} scores"
        f"   exchange {float(rule):+,.1f}   path/depth {float(path):+,.1f}"
    )
    print(
        f"  Equal run   {float(sum(means)):+.6%}"
        f"   exchange {float(means[0]):+.6%}   path/depth {float(means[1]):+.6%}"
    )
    print(f"Verdict paths differed in {total['trial_verdict_diff']:,}/{total['trials']:,} trials.")
    print(
        f"Across {total['later']:,} offers from offer 3 onward, prior rejection on"
        f" {total['prior_block_L']:,} successive and"
        f" {total['prior_block_A']:,} anchor offers. Of the latter,"
        f" {total['block_word_diff']:,} had a changed word."
    )
    print(
        f"Full group words differed on {total['word_diff']:,}/{total['offers']:,} offers"
        f" ({total['task_word_diff']:,} task words), including inherited differences."
    )
    print(
        f"Same model pair on {total['matched']:,} offers, {total['matched_word']:,} with changed words."
        f" Different depths on {total['matched_depth']:,}, bills on {total['matched_bill']:,},"
        f" both on {total['matched_both']:,}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    report(analyze(parser.parse_args().root))
