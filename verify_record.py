"""Verify the record and terminal policies from archived Boolean answers.

Run python -S verify_record.py [results] [--json]. The verifier derives
minimal fixed-prefix depths from positions of hits and misses. It checks both
new histories and the two PEAK comparators used here, in all three settings.
The separate PEAK verifier covers the remaining policies.
"""

import argparse
from itertools import accumulate, pairwise
import json
from pathlib import Path

import verify_peaks as p
from verify_peaks import require, v


PANELS = ("development", "additional")
METHODS = ("lazy", "terminal", "record", "commit")


def _position(bits, value, needed):
    """Length of the shortest prefix containing needed copies of value."""
    if not needed:
        return 0
    lo, hi = needed - 1, len(bits)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if bits.count(value, 0, mid) >= needed:
            hi = mid
        else:
            lo = mid
    return hi


def _plan(sizes, hits):
    """Derive one unbatched vote depth and one future threshold depth per cell."""
    require(sizes and all(type(n) is int and n > 0 for n in sizes), "invalid sizes")
    offsets = tuple(accumulate(sizes, initial=0))
    require(len(hits) >= 2, "need an initial model and a challenger")
    peak = [0] * len(sizes)
    plan = []
    for row in hits:
        require(
            type(row) is bytes and len(row) == offsets[-1] and max(row) <= 1,
            "invalid correctness array",
        )
        cells, counts = [], []
        for t, (a, b) in enumerate(pairwise(offsets)):
            bits = row[a:b]
            n = len(bits)
            score, drop = bits.count(1), 3 * n // 100
            counts.append(score)
            threshold = max(0, peak[t] - drop)
            if score < threshold:
                # The (n-threshold+1)th miss rules out even a tie.
                cells.append((False, _position(bits, 0, n - threshold + 1), None))
                continue
            clear = _position(bits, 1, threshold)
            # A strict threshold increase requires the exact score. Otherwise
            # it suffices to rule out any score that would raise it.
            ceiling = max(drop, peak[t])
            fix = n if score > ceiling else _position(bits, 0, n - ceiling)
            cells.append((True, clear, max(clear, fix)))
        if all(ok for ok, _, _ in cells):
            peak = list(map(max, peak, counts))
        plan.append(cells)
    return plan


def _derive(sizes, plan, order, batch):
    """Convert the vote and threshold requirements to whole purchased batches."""
    require(
        type(batch) is int and 1 <= batch <= 64
        and all(type(t) is int for t in order) and sorted(order) == list(range(len(sizes))),
        "invalid comparison configuration",
    )

    def rounded(t, needed):
        return min(sizes[t], ((needed + batch - 1) // batch) * batch)

    initial = [rounded(t, cell[2]) for t, cell in enumerate(plan[0])]
    # The initial score always needs at least one bit to fix its threshold.
    # All subsequent scored models are new, and no earlier one is revisited.
    depths = {"record": [initial], "terminal": [initial], "commit": [list(sizes)]}
    traces = {method: [] for method in depths}
    for i, cells in enumerate(plan[1:], 1):
        failed = None
        vote = [0] * len(sizes)
        for t in order:
            ok, needed, _ = cells[t]
            vote[t] = rounded(t, needed)
            if not ok:
                failed = t
                break
        for method, history in depths.items():
            if failed is not None or (method == "terminal" and i == len(plan) - 1):
                purchases = vote
            elif method == "commit":
                purchases = list(sizes)
            else:
                purchases = [rounded(t, cell[2]) for t, cell in enumerate(cells)]
            history.append(purchases)
            traces[method].append(
                dict(
                    decision="ship" if failed is None else "block",
                    failed_task=failed,
                    depths=[d.copy() for d in history],
                    paid=sum(purchases) + (sum(history[0]) if i == 1 else 0),
                    switches=int(any(purchases)),
                )
            )
    return traces


def derive(sizes, hits, order, batch):
    """Return the three no-revisit trajectories for an ordered suite."""
    return _derive(sizes, _plan(sizes, hits), order, batch)


def _contained(histories):
    """Check the cumulative model-item sets at every completed offer."""
    for offers in zip(*(histories[m] for m in METHODS), strict=True):
        require(len({r["failed_task"] for r in offers}) == 1, "different first blocker")
        for rows in zip(*(r["depths"] for r in offers), strict=True):
            for lazy, terminal, record, commit in zip(*rows, strict=True):
                require(lazy <= terminal <= record <= commit, "purchase not contained")


def _metrics(rows, width):
    return dict(
        paid=sum(r["paid"] for r in rows),
        switches=sum(r["switches"] for r in rows),
        partial=sum(sum(r["depths"][-1]) < width for r in rows),
        revisit_offers=0,
        reference_paid=0,
    )


def audit(name, steps, hits, info, old, new):
    """Check one trajectory against the same input and both PEAK comparators."""
    fields = {"run", "steps", "audits"}
    require(len(steps) == len(hits), name + " trajectory length")
    for data, expected in ((old, fields | {"local", "receipt"}), (new, fields)):
        require(
            type(data) is dict and set(data) == expected
            and data["run"] == name and p.plain(data["steps"]) == p.plain(steps)
            and type(data["audits"]) is dict and data["audits"].keys() == p.CONFIGS.keys(),
            name + " identities or configurations",
        )
    counts = [[row.count(1, a, b) for a, b in pairwise(v.OFFSETS)] for row in hits]
    accepted = p.truth(counts)
    local = sorted(set(v.release_truth(counts)[0]))
    require(p.plain(old["local"]) == p.plain(local), name + " incumbent decisions")
    minimum = p.check(p.SIZES, counts, old["receipt"])
    require(accepted == old["receipt"]["accepted"], name + " census")
    plan = _plan(p.SIZES, hits)
    methods = {}
    for variant, (order, batch) in p.CONFIGS.items():
        label = name + " " + variant
        prior, current = old["audits"][variant], new["audits"][variant]
        require(
            type(prior) is dict and set(prior) == set(p.POLICIES)
            and type(current) is dict and set(current) == {"record", "terminal"},
            label + " policy set",
        )
        actual = {"lazy": prior["lazy"], "commit": prior["commit"], **current}
        bills = {}
        bills["lazy"] = p.compare_rows(
            label + " lazy", hits, p.SIZES, accepted, actual["lazy"], order, batch, "lazy", True
        )
        expected = _derive(p.SIZES, plan, order, batch)
        for method in METHODS[1:]:
            require(
                p.plain(actual[method]) == p.plain(expected[method]),
                f"{label} {method} disagrees with derived depths or charges",
            )
            bills[method] = _metrics(expected[method], sum(p.SIZES))
        _contained(actual)
        require(all(x["paid"] >= minimum for x in bills.values()), label + " below minimum")
        methods[variant] = bills
    return dict(
        name=name, available=info, offers=len(steps) - 1,
        peak=len(accepted) - 1, minimum=minimum, methods=methods,
    )


def summarize(runs):
    require(runs, "empty record panel")
    counts = {key: sum(r[key] for r in runs) for key in ("offers", "peak", "minimum")}
    methods = {}
    for variant in p.CONFIGS:
        totals = {}
        for method in METHODS:
            bills = [r["methods"][variant][method] for r in runs]
            totals[method] = {key: sum(b[key] for b in bills) for key in p.METRICS}
        methods[variant] = dict(totals=totals)
    return dict(runs=runs, counts=counts, methods=methods)


def verify(root=v.ROOT, *, panels=PANELS):
    root = Path(root)
    results = {}
    for panel in panels:
        require(panel in PANELS and panel not in results, "unexpected record panel")
        original = panel == "development"
        folder = root / ("decision_inputs" if original else "peak_inputs")
        mixes = v.MIXTURES if original else p.NEW_MIXES
        source, dest = root / "peaks" / panel, root / "record" / panel
        runs = []
        for name, _, _, steps, hits, info in p.panel_runs(folder, mixes):
            filename = name + ".json.gz"
            old, new = p.read(source / filename), p.read(dest / filename)
            runs.append(audit(name, steps, hits, info, old, new))
        names = {run["name"] + ".json.gz" for run in runs}
        for base in (source, dest):
            require({f.name for f in base.glob("*.json.gz")} == names, panel + " result coverage")
        results[panel] = summarize(runs)
    require(results, "no record panels")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=v.ROOT)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--json", action="store_true", help="emit all per-run and panel totals")
    args = parser.parse_args()
    results = verify(args.root, panels=(args.panel,) if args.panel else PANELS)
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    for panel, report in results.items():
        print(panel, len(report["runs"]), "runs", report["counts"]["offers"], "offers")
        for variant, summary in report["methods"].items():
            print(f"  {variant:<8} {'scores':>12} {'switches':>10} {'partial':>9}")
            for method, totals in summary["totals"].items():
                print(
                    f"  {method:<8} {totals['paid']:12,} {totals['switches']:10,}"
                    f" {totals['partial']:9,}"
                )
    print("Every prefix satisfies Lazy <= Terminal <= Record <= Commit for each model and task.")


if __name__ == "__main__":
    main()
