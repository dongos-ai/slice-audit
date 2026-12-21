"""Re-pair the archived fresh and shared scores within each training run.

Use Python 3.10+ without site packages. This descriptive check treats the
per-replay bills as inputs. Run verify_chains.py to check them against the
stopping ledger. The 32² cross-pairs reuse the original 32 draws per policy.
"""

import argparse
import csv
from fractions import Fraction
from math import fsum
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "results/chains/replications.csv"
HEADER = (
    "run mixture size edges blocked census all_references rep policy "
    "paid uncached loads wrong_clear wrong_block"
).split()
REPS = 32
N = 13_598
METHODS = ("shared", "fresh")
MIXES = ("dolma1.7-no-code", "falcon", "fineweb-pro")
MODELS = {"1B-2": 27, "1B-4": 27, "1B-5": 27, "750M-2": 50, "750M-14": 22, "750M-15": 22}
IRREGULAR = {"falcon-750M-2": 48, "fineweb-pro-1B-5": 28}


def read_bills(stream):
    """Require the full experimental grid and align on repetition labels, never row order."""
    rows = csv.DictReader(stream)
    if rows.fieldnames != HEADER:
        raise ValueError("unexpected replication header")
    runs = {
        f"{mix}-{model}": {p: [None] * REPS for p in METHODS} for mix in MIXES for model in MODELS
    }
    blocked = {}
    for row in rows:
        name, policy = row["run"], row["policy"]
        if None in row or None in row.values() or name not in runs or policy not in METHODS:
            raise ValueError(f"malformed replication at line {rows.line_num}")
        mix, size, seed = name.rsplit("-", 2)
        edges = IRREGULAR.get(name, MODELS[f"{size}-{seed}"])
        nums = [row[k] for k in HEADER if k not in ("run", "mixture", "size", "policy")]
        if not all(x.isascii() and x.isdecimal() and str(int(x)) == x for x in nums):
            raise ValueError(f"invalid integer at line {rows.line_num}")
        e, failures, full, refs, r, paid, requests, loads, clear, block = map(int, nums)
        # Eight active tasks buy at least 64 paired responses per edge.
        # The largest task allows 52 rounds. After edge zero its first
        # reference visit finds the previous candidate already resident.
        if (
            (row["mixture"], row["size"], e) != (mix, size, edges)
            or (full, refs) != ((e + 1) * N, e * N)
            or failures != blocked.setdefault(name, failures)
            or not (clear <= failures <= e - block)
            or not (
                512 * (e + 1) <= paid <= full
                and max(paid, 1024 * e) <= requests <= min(2 * paid, 2 * refs)
            )
            or requests % 2
            or not (e + 1 <= loads <= 103 * e + 1)
            or (loads - e - 1) % 2
        ):
            raise ValueError(f"inconsistent chain at line {rows.line_num}")
        series = runs[name][policy]
        if r >= REPS or series[r] is not None:
            raise ValueError(f"invalid or duplicate repetition at line {rows.line_num}")
        series[r] = paid
    for name, methods in runs.items():
        if any(None in series for series in methods.values()):
            raise ValueError(f"missing repetition in {name}")
    return runs


def max_matches(shared, fresh, allow_equal):
    """Maximum disjoint shared losses, counting ties only if allow_equal.

    Scan shared from cheapest to dearest. If a shared bill is too small
    to match the cheapest remaining fresh bill, it cannot match any.
    Otherwise give it that cheapest match. If both are already matched in
    an optimum, the larger shared bill can take the other fresh bill.
    With only one already matched the same swap also preserves the count.
    """
    targets = sorted(fresh)
    matched = 0
    for s in sorted(shared):
        f = targets[matched]
        if s > f or (allow_equal and s == f):
            matched += 1
    return matched


def sensitivity(run, shared, fresh):
    """Count strict wins and ties. A positive saving favors shared order."""
    n = len(shared)
    if not n or n != len(fresh) or any(type(x) is not int or x <= 0 for x in (*shared, *fresh)):
        raise ValueError("expected equally sized positive integer bills")
    matched_wins = sum(s < f for s, f in zip(shared, fresh, strict=True))
    matched_ties = sum(s == f for s, f in zip(shared, fresh, strict=True))
    wins = sum(s < f for s in shared for f in fresh)
    ties = sum(s == f for s in shared for f in fresh)
    high, low = max(shared), min(fresh)
    return dict(
        run=run,
        matched=n,
        matched_wins=matched_wins,
        matched_ties=matched_ties,
        matched_losses=n - matched_wins - matched_ties,
        cross_pairs=n * n,
        wins=wins,
        ties=ties,
        losses=n * n - wins - ties,
        min_wins=n - max_matches(shared, fresh, True),
        max_losses=max_matches(shared, fresh, False),
        shared_rep=shared.index(high),
        shared_paid=high,
        fresh_rep=fresh.index(low),
        fresh_paid=low,
        worst_gap=low - high,
        worst_ratio=high / low,
        worst_saving=1 - high / low,
        run_saving=1 - sum(shared) / sum(fresh),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE, help="path to replications.csv")
    parser.add_argument("--csv", type=Path, help="write one sensitivity row per training run")
    args = parser.parse_args(argv)
    with args.input.open(newline="", encoding="utf8") as f:
        rows = [sensitivity(run, **costs) for run, costs in read_bills(f).items()]
    if args.csv:
        if args.csv.exists() and any(
            p.exists() and args.csv.samefile(p) for p in (ARCHIVE, args.input)
        ):
            parser.error("choose a fresh output path")
        with args.csv.open("w", encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def total(k):
        return sum(row[k] for row in rows)

    worst = max(rows, key=lambda r: Fraction(r["shared_paid"], r["fresh_paid"]))
    print(f"Matched by repetition index, shared won {total('matched_wins')}/{total('matched')}.")
    print(
        f"Across {total('cross_pairs'):,} within-run pairs, shared won {total('wins'):,}, "
        f"tied {total('ties'):,} and lost {total('losses'):,}."
    )
    separated = sum(r["shared_paid"] < r["fresh_paid"] for r in rows)
    print(f"Every shared bill was lower than every fresh bill in {separated}/{len(rows)} runs.")
    print(
        f"Every one-to-one pairing gives at least {total('min_wins')} shared wins "
        f"and at most {total('max_losses')} shared losses in {total('matched')} pairs."
    )
    print(
        f"Worst relative pair in {worst['run']} had shared #{worst['shared_rep']} at "
        f"{worst['shared_paid']:,} vs fresh #{worst['fresh_rep']} at {worst['fresh_paid']:,} "
        f"({worst['worst_saving']:+.2%} saving)."
    )
    gap = min(rows, key=lambda r: r["worst_gap"])
    print(
        f"Smallest fresh minus shared difference was {gap['worst_gap']:,} scores in "
        f"{gap['run']} (fresh #{gap['fresh_rep']}, shared #{gap['shared_rep']})."
    )
    effect = fsum(r["run_saving"] for r in rows) / len(rows)
    print(
        f"Re-pairing leaves the mean run saving at {effect:.2%}. All comparisons reuse the same draws."
    )


if __name__ == "__main__":
    main()
