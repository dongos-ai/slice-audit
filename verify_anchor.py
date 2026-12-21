"""Reconstruct incumbent-anchored exchanges, including the verdict-dependent resets.

The previous audit's marks act on the previous plan in one control and on
the incumbent's first plan in the new method. Rebuild per-model purchases
from first principles with --exact. The replay cannot prove secrecy.
"""

from csv import DictReader
from hashlib import sha256
import gzip
from pathlib import Path

import verify_coverage as common
import verify_decisions as v
from verify_least import Marked, GROUPS, PREFIX
from verify_trajectories import require

POLICIES = ("fresh", "least", "anchor", "shared")


class Anchored(Marked):
    def __init__(self, shared, groups=GROUPS, prefix=PREFIX):
        super().__init__(shared, groups, prefix)
        self.base = None

    def offer(self, seed, task, *, promoted):
        # Bind this reference to the order used when it first appeared
        # as a challenger. The first incumbent starts with the first draw.
        if self.base is not None:
            if promoted:
                self.base = (self.word, self.mark)
            self.word, self.mark = self.base
        order = super().offer(seed, task)
        if self.base is None:
            self.base = (self.word, self.mark)
        return order


def plans(name, rep, count, incumbent):
    shared = v.draw(name, rep, "all")
    previous = [Marked(order) for order in shared]
    first = [Anchored(order) for order in shared]
    for i in range(count):
        fresh = v.draw(name, rep, i)
        seed = int.from_bytes(
            sha256(f"chain-1/release/{name}/{rep}/{i}".encode()).digest()[:16], "big"
        )
        promoted = i > 0 and incumbent("anchor") == i
        orders = {
            "fresh": fresh,
            "shared": shared,
            "anchor": [q.offer(seed, g, promoted=promoted) for g, q in enumerate(first)],
            "least": [q.offer(seed, g) for g, q in enumerate(previous)],
        }
        for cur, base in zip(previous, first, strict=True):
            require(cur.mark == base.mark, "inconsistent planned disclosure")
        yield orders


def check_views(views, label):
    fresh, least, anchor, shared = views
    for other in (fresh, least, anchor):
        common.nested((other, shared), label)
    for _, _, history, total in [least, anchor]:
        # At common depth D equal to the maximum of this task's stops,
        # each plan adds at most one eligible group's worth beyond the
        # first prefix. A variable stop cannot increase that upper bound.
        width = len(v.SIZES)
        changes = len(history) // width - 1
        limit = sum(
            min(n, max(history[g::width]) + changes * (n // GROUPS)) for g, n in enumerate(v.SIZES)
        )
        require(total <= limit, label + " expanded cache")


STUDY = common.Study(
    "anchor", POLICIES, plans, check_views, shared_first=("least", "anchor"), adaptive=True
)


def primary(rows):
    paired = {}
    for r in rows:
        if r["policy"] in ("anchor", "least"):
            record = paired.setdefault(r["run"], {})
            require(
                r["policy"] not in record and int(r["paid"]) > 0, "duplicate or empty paired total"
            )
            record[r["policy"]] = int(r["paid"])
    require(paired and all(len(d) == 2 for d in paired.values()), "missing paired total")
    values = [1 - d["anchor"] / d["least"] for d in paired.values()]
    stats = v.effects([(name, "", x) for name, x in zip(paired, values, strict=True)])
    return {
        **{k: stats[k] for k in ("mean", "lo", "hi")},
        "wins": sum(x > 0 for x in values),
        "ties": sum(x == 0 for x in values),
        "min": min(values),
        "max": max(values),
    }


def control(root):
    # Every old offer, not just a matching total, must replay exactly.
    with (
        gzip.open(Path(root) / "least/offers.csv.gz", "rt", encoding="utf8", newline="") as old,
        gzip.open(Path(root) / "anchor/offers.csv.gz", "rt", encoding="utf8", newline="") as new,
    ):
        left, right = DictReader(old), DictReader(new)
        require(left.fieldnames == right.fieldnames == v.HEADER, "control schema")
        prior = (r for r in left if r["policy"] == "least")
        for r in right:
            if r["policy"] == "least":
                require(next(prior, None) == r, "successive exchange differs from archive")
        require(next(prior, None) is None, "missing successive exchange")


def decomposition(root):
    """Compute the no-reordering floor at each path's own observed depths.

    Each model/task must pay for at least its maximum requested depth. Every
    additional charge is identifiable exactly as a failure of prefix nesting.
    A different stop or a changed reference can also change the floor.
    """
    out = {}
    with gzip.open(
        Path(root) / "anchor/offers.csv.gz", "rt", encoding="utf8", newline=""
    ) as stream:
        from itertools import groupby

        groups = groupby(DictReader(stream), lambda r: (r["run"], r["rep"], r["policy"]))
        for (run, rep, policy), rows in groups:
            longest = {}
            paid = requested = 0
            for row in rows:
                sizes = [int(row[t]) for t in v.TASKS]
                requested += 2 * sum(sizes)
                paid += int(row["paid"])
                for model in (row["ref"], row["step"]):
                    if model not in longest:
                        longest[model] = sizes
                    else:
                        longest[model] = list(map(max, longest[model], sizes))
            floor = sum(map(sum, longest.values()))
            label = run + " " + rep + " " + policy
            require(floor <= paid <= requested, label + " invalid ordering cost")
            if policy == "shared":
                require(floor == paid, label + " shared prefixes are not nested")
            rec = out.setdefault(policy, dict(requested=0, paid=0, floor=0, extra=0))
            rec["requested"] += requested
            rec["paid"] += paid
            rec["floor"] += floor
            rec["extra"] += paid - floor
    return out


def verify(root=v.ROOT, *, exact=False, progress=None):
    control(root)
    report, rows = common.check_archive(root, STUDY, exact=exact, progress=progress)
    costs = decomposition(root)
    for p in POLICIES:
        total = report["policies"][p]
        require(
            costs[p]["paid"] == total["paid"]
            and costs[p]["requested"] == total["paid"] + total["reuse"],
            p + " budget decomposition",
        )
    return report, primary(rows), costs


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    parser.add_argument(
        "--exact", action="store_true", help="replay all orders, votes and purchases"
    )
    args = parser.parse_args()
    progress = (lambda name: print("Replayed", name, flush=True)) if args.exact else None
    report, p, costs = verify(args.root, exact=args.exact, progress=progress)
    print(
        "Checked fresh, successive, incumbent and shared controls.",
        "Every draw and stopping path replayed."
        if args.exact
        else "Use --exact to replay the draws.",
    )
    print(
        f"Anchor vs successive {p['mean']:+.6%}  [{p['lo']:+.6%}, {p['hi']:+.6%}]  "
        f"{p['wins']}/{report['runs']} wins and {p['ties']} ties  "
        f"range {p['min']:+.5%} to {p['max']:+.5%}"
    )
    for label, row in costs.items():
        summary = report["policies"][label]
        print(
            f"{label:7}  {row['requested']:>11,} asked  {row['paid']:>11,} paid  "
            f"{row['floor']:>11,} depth floor + {row['extra']:>9,} additional  "
            f"{summary['false_clear']} false pass, {summary['false_block']} false block, "
            f"{summary['wrong_final']} wrong final"
        )


if __name__ == "__main__":
    main()
