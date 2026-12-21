"""Account for each model's first, second and later uses in the anchor study.

Use all recorded draws. Force the incumbent transitions to census decisions,
replaying a complete policy path only if the recorded transitions differed.
The sampled tests still set their own depths. See docs/ANCHOR-USES.md.
"""

import argparse
from collections import Counter
import csv
import gzip
from itertools import pairwise
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.anchor_cross import Stop, read_path
import verify_anchor as a
import verify_decisions as v
from verify_trajectories import require

PAIR = ("least", "anchor")


def by_use(steps, path):
    """Count both sides of each offer, including fully cached appearances."""
    seen = Counter({str(steps[0]): 0})
    bill = Counter()
    for step, stop in zip(steps[1:], path, strict=True):
        n = sum(stop.depths)
        require(stop.ref in seen and str(step) not in seen, "invalid reference or challenger")
        require(0 < n <= stop.paid <= 2 * n, "invalid offer charge")
        for key, paid in ((stop.ref, stop.paid - n), (str(step), n)):
            seen[key] += 1
            band = min(3, seen[key])
            require(band != 1 or paid == n, "cache hit on first use")
            bill[band, "uses"] += 1
            bill[band, "asked"] += n
            bill[band, "paid"] += paid
    bill["eligible"] = sum(k >= 3 for k in seen.values())
    return bill


def force(run, rep, policy, steps, hits, oracle, path):
    """On a divergence, replay even after the incumbent identities rejoin.

    An earlier promotion can change the retained word or cache forever.
    Stop.ship records the sampled vote. Only oracle controls the next model.
    """
    first = next(
        (i for i, row in enumerate(path) if row.ship != (oracle[i + 1] == i + 1)), None
    )
    if first is None:
        return path
    ref = 0
    draws = a.plans(run, rep, len(path), lambda _: ref)
    den = 40 * len(path)
    cache = [set() for _ in v.SIZES]
    replay = []
    for j in range(1, len(steps)):
        orders = next(draws)[policy]
        vote = v.exact_votes(hits[ref], hits[j], orders, [den])[den]
        depths = vote[-1]
        paid = sum(depths)
        for order, d, held in zip(orders, depths, cache, strict=True):
            prefix = set(order[:d])
            paid += len(prefix - held)
            if oracle[j] == j:
                held.clear()
            held.update(prefix)
        replay.append(Stop(str(steps[ref]), depths, vote[0] == "ship", paid))
        ref = oracle[j]
    require(replay[: first + 1] == path[: first + 1], "replay disagrees before intervention")
    return replay


def analyze(root):
    root = Path(root)
    live = {p: Counter() for p in PAIR}
    forced = {p: Counter() for p in PAIR}
    stats = Counter()
    with gzip.open(root / "anchor/offers.csv.gz", "rt", encoding="utf8", newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == v.HEADER, "offer schema")
        for run, _, _, steps, hits, _ in v.panels(root / "decision_inputs"):
            totals = [tuple(h.count(1, i, j) for i, j in pairwise(v.OFFSETS)) for h in hits]
            oracle, _, _ = v.release_truth(totals)
            for rep in range(v.REPS):
                paths = {p: read_path(rows, run, rep, p, steps) for p in a.POLICIES}
                stats["trials"] += 1
                stats["discordant"] += any(
                    x.ship != y.ship for x, y in zip(paths["least"], paths["anchor"], strict=True)
                )
                for p in PAIR:
                    path = paths[p]
                    replay = force(run, rep, p, steps, hits, oracle, path)
                    stats[p] += replay is not path
                    stats[p, "other_ref"] += sum(
                        r.ref != str(steps[oracle[i]]) for i, r in enumerate(path)
                    )
                    bill = by_use(steps, path)
                    live[p].update(bill)
                    forced[p].update(bill if replay is path else by_use(steps, replay))
        require(stats["trials"] and next(rows, None) is None, "empty or trailing offers")
    return stats, live, forced


def differences(bills, band):
    """Positive means fewer purchases under the incumbent's saved plan."""
    left, right = (bills[p] for p in PAIR)
    asked = left[band, "asked"] - right[band, "asked"]
    paid = left[band, "paid"] - right[band, "paid"]
    return asked, paid - asked, paid


def table(bills):
    left, right = (bills[p] for p in PAIR)
    print("Use     Uses L / A            Paid L        Paid A      Asked L-A     Hits A-L     Saved L-A")
    for band, name in ((1, "1"), (2, "2"), (3, "3+")):
        uses = f"{left[band,'uses']:,} / {right[band,'uses']:,}"
        asked, hits, paid = differences(bills, band)
        print(
            f"{name:<7} {uses:<17} {left[band,'paid']:>11,} {right[band,'paid']:>13,}"
            f" {asked:+14,} {hits:+12,} {paid:+13,}"
        )
    saving = sum(differences(bills, k)[2] for k in (1, 2, 3))
    print(f"Total saved {saving:+,} scores. Models reaching use 3, counted once per draw")
    print(
        f"  L {left['eligible']:,}/{left[1,'uses']:,}   A {right['eligible']:,}/{right[1,'uses']:,}"
    )


def report(stats, live, forced):
    print("Post-design diagnostic. L successive, A anchor. One score per model and question.")
    print(f"Different live verdict paths in {stats['discordant']:,}/{stats['trials']:,} pairs.")
    for p in PAIR:
        print(
            f"  {p} departed from census verdicts on {stats[p]:,} paths,"
            f" using another incumbent on {stats[p,'other_ref']:,} offers."
        )
    if any(stats[p] for p in PAIR):
        print("Recorded live decisions")
        table(live)
        print("Census promotions forced on both designs, all draws retained")
    else:
        print("Recorded and forced-census paths agree on every draw.")
    table(forced)
    print("Under ideal forced-census draws, expected savings on uses 1 and 2 are zero.")
    print("Expected savings equal the expected hit advantage on uses 3+.")
    print("Observed differences can have either sign. The archived challengers ignore the marks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    report(*analyze(parser.parse_args().root))
