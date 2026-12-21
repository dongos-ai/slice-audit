"""Check planned-coverage costs from the incumbent archive with Python 3.10+.

The quick pass checks census truth, endpoint controls, stopping bounds and
necessary overlap inequalities. --exact also replays all permutations, votes
and item purchases. The ledger cannot establish what a controller actually saw.
"""

import argparse
from collections.abc import Callable
import csv
from dataclasses import dataclass
import gzip
from itertools import combinations, pairwise
import json
from pathlib import Path

import verify_decisions as v
from verify_restarts import anchors, summarize
from verify_trajectories import require

POLICIES = ("fresh", "g512", "g128", "g32", "g8", "shared")
CONTROLS = ("fresh", "shared")


class Queues:
    """One task's private orders, read again from the beginning on each offer."""

    def __init__(self, shared, groups, *, residual=False):
        n = len(shared)
        k = min(groups, n)
        if residual:
            self.labels = [min(i // (n // k), k) for i in range(n)]
        else:
            self.labels = [i * k // n for i in range(n)]
        self.queues = [[] for _ in range(k + int(residual))]
        for item in shared:
            self.queues[self.labels[item]].append(item)

    def order(self, fresh):
        return self.read(map(self.labels.__getitem__, fresh))

    def read(self, word):
        cursors = list(map(iter, self.queues))
        return [next(cursors[label]) for label in word]


def plans(name, rep, count):
    """Each fresh order supplies the same planned slots to every resolution."""
    shared = v.draw(name, rep, "all")
    groups = {
        p: [Queues(order, int(p[1:])) for order in shared] for p in POLICIES if p not in CONTROLS
    }
    for i in range(count):
        fresh = v.draw(name, rep, i)
        orders = {"fresh": fresh, "shared": shared}
        for p, tasks in groups.items():
            orders[p] = [q.order(order) for q, order in zip(tasks, fresh, strict=True)]
        yield orders


def nested(views, label):
    """All partitions refine the next, including tasks capped at singletons.

    At equal depths a coarse group pays max_t sum_j c[t,j] distinct items
    versus sum_j max_t c[t,j] in its fine subgroups. Increasing any one depth
    by k adds at most k. Compare only matching incumbents, counting requests
    from their own promotion through this offer before any replacement.
    """
    for (fine, a, x, fx), (coarse, b, y, cy) in combinations(views, 2):
        if a == b:
            extra = sum(max(0, j - i) for i, j in zip(x, y, strict=True))
            require(cy <= fx + extra, f"{label} {fine} to {coarse} nested cache")


@dataclass(frozen=True)
class Study:
    """The replay panels share all accounting, differing only in their orders."""

    folder: str
    policies: tuple[str, ...]
    plans: Callable
    check_views: Callable
    shared_first: tuple[str, ...] = ()
    adaptive: bool = False


COVERAGE = Study("coverage", POLICIES, plans, nested)


def check_run(name, steps, hits, rows, controls, *, exact=False, reps=v.REPS, study=COVERAGE):
    """Retain one repetition of rows and at most one offer's mixed orders."""
    totals = [tuple(h.count(1, a, b) for a, b in pairwise(v.OFFSETS)) for h in hits]
    oracle, _, _ = v.release_truth(totals)
    count = len(steps) - 1
    den = 40 * count
    bills = []
    for rep in range(reps):
        ledger = {p: [next(rows, None) for _ in range(count)] for p in study.policies}
        states = {p: v.State() for p in study.policies}
        caches = {p: v.Cache() for p in study.policies}
        retained = dict.fromkeys(study.policies, 0)
        # Adaptive schedulers may see only the previously reconstructed
        # incumbent identities. No current vote or future bill is supplied.
        if study.adaptive:
            draws = study.plans(name, rep, count, lambda p: states[p].incumbent)
        else:
            draws = study.plans(name, rep, count)
        for i in range(count):
            where = f"{name} rep {rep} offer {i}"
            j = i + 1
            orders = next(draws) if exact else None
            views = []
            for p, state in states.items():
                label = f"{where} {p}"
                row = ledger[p][i]
                ref = state.incumbent
                identity = name, str(rep), p, str(i), str(steps[ref]), str(steps[j])
                require(
                    row is not None
                    and None not in row
                    and None not in row.values()
                    and tuple(row[k] for k in v.HEADER[:6]) == identity,
                    label + " identity",
                )
                if i == 0 and p in study.shared_first:
                    require(
                        (row | {"policy": "shared"}) == ledger["shared"][0],
                        label + " first shared order",
                    )
                losses = tuple(a - b for a, b in zip(totals[ref], totals[j], strict=True))
                veto = any(x >= k for x, k in zip(losses, v.LIMIT, strict=True))
                require(row["truth"] == ("block" if veto else "ship"), label + " local truth")
                depths = tuple(int(row[t]) for t in v.TASKS)
                vote = row["decision"], int(row["group"]), row["reason"], int(row["rounds"]), depths
                v.bounds(vote, losses, label)
                candidate = sum(depths)
                reuse, paid = int(row["reuse"]), int(row["paid"])
                require(
                    candidate == int(row["candidate"])
                    and candidate - reuse == int(row["reference"])
                    and paid == 2 * candidate - reuse,
                    label + " charges",
                )
                items = None
                if orders is not None:
                    expected = v.exact_votes(hits[ref], hits[j], orders[p], [den])[den]
                    require(vote == expected, label + " exact audit")
                    items = tuple(frozenset(o[:d]) for o, d in zip(orders[p], depths, strict=True))
                ship = row["decision"] == "ship"
                caches[p].account(depths, reuse, ship, p != "shared", label, items)
                history = state.history + depths
                union = retained[p] + candidate - reuse
                views.append((p, ref, history, union))
                retained[p] = candidate if ship else union
                state.history = depths if ship else history
                state.incumbent = j if ship else ref
                state.other_reference += ref != oracle[i]
                state.false_clear += ship and veto
                state.false_block += not ship and not veto
                state.paid += paid
                state.reuse += reuse
            study.check_views(views, where)
        for p, state in states.items():
            if p in CONTROLS:
                for i, row in enumerate(ledger[p]):
                    require(row == next(controls, None), f"{name} rep {rep} {p} offer {i} control")
            bills.append(
                dict(
                    run=name,
                    rep=rep,
                    policy=p,
                    offers=count,
                    census=v.N * len(steps),
                    **{k: getattr(state, k) for k in v.PATH_TOTALS},
                    final=steps[state.incumbent],
                    oracle_final=steps[oracle[-1]],
                )
            )
    return bills


def endpoints(rows):
    return (r for r in anchors(rows) if r["policy"] in CONTROLS)


def check_archive(root, study, *, exact=False, progress=None):
    root = Path(root)
    output, original = root / study.folder, root / "decisions"
    runs = []
    with (
        gzip.open(output / "offers.csv.gz", "rt", encoding="utf8", newline="") as source,
        gzip.open(original / "offers.csv.gz", "rt", encoding="utf8", newline="") as previous,
    ):
        rows, prior = csv.DictReader(source), csv.DictReader(previous)
        require(rows.fieldnames == prior.fieldnames == v.HEADER, "unexpected offer schema")
        controls = endpoints(prior)
        for name, mix, size, steps, hits, _ in v.panels(root / "decision_inputs"):
            bills = check_run(
                name, steps, hits, rows, controls, exact=exact, reps=v.REPS, study=study
            )
            runs.append((name, mix, size, len(steps), bills))
            if progress:
                progress(name)
        require(next(rows, None) is None, f"extra {study.folder} offers")
        require(next(controls, None) is None, "extra control offers")
    paths = [bill for *_, bills in runs for bill in bills]
    v.check_table(output / "paths.csv", paths)
    with (original / "paths.csv").open(encoding="utf8", newline="") as stream:
        table = csv.DictReader(stream)
        require(table.fieldnames == list(paths[0]), "original path schema")
        controls = endpoints(table)
        for bill in paths:
            if bill["policy"] in CONTROLS:
                expected = {k: str(x) for k, x in bill.items()}
                require(next(controls, None) == expected, "original control path differs")
        require(next(controls, None) is None, "extra control paths")
    details, summary = summarize(runs, study.policies)
    v.check_table(output / "runs.csv", details)
    recorded = json.loads(
        (output / "summary.json").read_text(encoding="utf8"), object_pairs_hook=v.unique_fields
    )
    v.compare(summary, recorded, "summary")
    return summary, details


def verify(root=v.ROOT, *, exact=False, progress=None):
    return check_archive(root, COVERAGE, exact=exact, progress=progress)[0]


def cli(study, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT, help="results directory")
    parser.add_argument("--exact", action="store_true", help="replay every draw and cache hit")
    args = parser.parse_args()
    progress = (lambda name: print("Replayed", name, flush=True)) if args.exact else None
    report, details = check_archive(args.root, study, exact=args.exact, progress=progress)
    print(
        f"Matched fresh and shared across {report['runs']} runs, "
        f"{report['checkpoints']} checkpoints and {report['offers']} offers."
    )
    policies = report["policies"]
    for name, row in policies.items():
        print(
            f"{name:7}  {row['paid']:>11,} paid  {row['reuse']:>11,} reused  "
            f"{row['mean']:+7.2%} vs fresh [{row['lo']:+.2%}, {row['hi']:+.2%}]  "
            f"{row['wins']} wins  {row['any_error']} error paths  {row['wrong_final']} wrong final"
        )
    print(
        "Replayed every seeded vote and purchase."
        if args.exact
        else "Checked stop and cache bounds. Use --exact for seeded replay."
    )
    return report, details


def main():
    report, _ = cli(COVERAGE, __doc__)
    policies = report["policies"]
    if policies["shared"]["mean"] > 0:
        ratio = policies["g32"]["mean"] / policies["shared"]["mean"]
        print(f"32 groups retained {ratio:.2%} of the shared-order mean saving.")


if __name__ == "__main__":
    main()
