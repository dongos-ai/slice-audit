"""Build a standalone task-order exhibit from verified training and transfer scores."""

import argparse
from collections import Counter
from functools import cache
from itertools import permutations
from pathlib import Path

import verify_ordering as study
import verify_peaks as panels
from scripts.order_prices import costs
from scripts.ordering_report import METHODS
from verify_peaks import plain, require


MARKER = "__ORDERING_DATA__"


def _pack(sizes, runs):
    """Approvals are already fully charged in fixed, including all cleanup."""
    computed = costs(sizes, (run[4] for run in runs))
    return [
        [[fixed, mask, list(visits) if mask else [0] * len(sizes)] for fixed, mask, visits in rows]
        for rows in computed._runs
    ]


def _prices(offers, orders):
    """Price the exported triples independently of the original pricing object."""
    bills, failures = {}, {}
    for method, order in orders.items():
        paid = 0
        first = []
        for fixed, mask, visits in offers:
            paid += fixed
            if mask:
                for task in order:
                    paid += visits[task]
                    if mask & (1 << task):
                        first.append(task)
                        break
        bills[method] = paid
        failures[method] = first
    changes = {
        m: sum(a != b for a, b in zip(blockers, failures["trained"], strict=True))
        for m, blockers in failures.items()
    }
    return bills, changes


def _check_panel(offers, sizes, orders, expected, label):
    """Recover the complete price distribution from just the browser data."""
    width = len(sizes)
    require(bool(offers), label + " empty panel")
    for fixed, mask, visits in offers:
        require(
            type(fixed) is int
            and 0 <= fixed <= 2 * sum(sizes)
            and type(mask) is int
            and 0 <= mask < (1 << width)
            and len(visits) == width,
            label + " malformed offer",
        )
        for t, (depth, n) in enumerate(zip(visits, sizes, strict=True)):
            require(
                type(depth) is int
                and 0 <= depth <= n
                and (depth == n or depth % 64 == 0)
                and (mask or depth == 0)
                and (depth or not mask & (1 << t)),
                label + " inconsistent visit",
            )
    fixed = sum(row[0] for row in offers)
    rejects = [(mask, visits) for _, mask, visits in offers if mask]

    @cache
    def charge(seen, task):
        return sum(visits[task] for mask, visits in rejects if not mask & seen)

    bills, _ = _prices(offers, orders)
    histogram = Counter()
    best = None
    for order in permutations(range(width)):
        paid, seen = fixed, 0
        for t in order:
            paid += charge(seen, t)
            seen |= 1 << t
        histogram[paid] += 1
        if best is None or paid < best[0]:
            best = paid, order
    low, first = best
    actual = dict(
        prices=bills,
        total=sum(n * bill for bill, n in histogram.items()),
        count=sum(histogram.values()),
        best=first,
        best_paid=low,
        ties=histogram[low],
        worst=max(histogram),
        cheaper=sum(n for bill, n in histogram.items() if bill < bills["trained"]),
        equal=histogram[bills["trained"]],
    )
    for key, value in actual.items():
        require(plain(value) == plain(expected[key]), f"{label} {key} mismatch")


def validate(packet):
    """A mismatch between exported work and any operational bill aborts the build."""
    report, sizes = packet["report"], packet["sizes"]
    orders = report["orders"]
    require(
        len(packet["tasks"]) == len(sizes) and 0 < len(sizes) <= 8 and set(orders) == set(METHODS),
        "task or order count",
    )
    for order in orders.values():
        require(
            all(type(t) is int for t in order) and sorted(order) == list(range(len(sizes))),
            "invalid permutation",
        )
    _check_panel(packet["training"], sizes, orders, report["fit"], "training")
    names = [run["run"] for run in packet["runs"]]
    require(names == sorted(set(names)), "transfer run order")
    flat = []
    for run, row in zip(packet["runs"], report["runs"], strict=True):
        steps, offers = run["steps"], run["offers"]
        require(
            run["run"] == row["run"]
            and len(steps) == row["offers"] + 1 == len(offers) + 1
            and steps == sorted(set(steps))
            and sum(bool(mask) for _, mask, _ in offers) == row["rejections"],
            "transfer trajectory mismatch",
        )
        flat.extend(offers)
    _check_panel(flat, sizes, orders, report["test"], "transfer")
    separate = switches = 0
    for run, row in zip(packet["runs"], report["runs"], strict=True):
        best = row["best"]
        require(sorted(best) == list(range(len(sizes))), "invalid run optimum")
        prices, changes = _prices(run["offers"], dict(orders, hindsight=best))
        separate += prices["hindsight"]
        switches += row["switches"]
        require(prices.pop("hindsight") == row["best_paid"], run["run"] + " hindsight bill")
        changes.pop("hindsight")
        require(plain(prices) == plain(row["paid"]), run["run"] + " bills")
        require(plain(changes) == plain(row["changed"]), run["run"] + " first failures")
    require(separate == report["test"]["separate"], "separate run optima")
    require(switches == report["test"]["switches"], "transfer switches")
    require(plain(report["primary"]["paid"]) == plain(report["test"]["prices"]), "primary bills")


def partial(root):
    """Keep only the information needed to reprice one incomplete log.

    The views of the two loggers stay separate. In particular the upper
    charge of a skipped task never uses its observed depth in another log.
    """
    from verify_censored import verify
    from verify_peaks import read

    reports = verify(root)
    packet = {}
    for logger, report in reports.items():
        group = {"orders": report["orders"]}
        for panel in ("fit", "test"):
            data = read(root / "censored" / f"{logger}-{panel}.json.gz")
            base = 0
            rows = []
            for run in data["runs"]:
                for paid, q, depths, failed in run["offers"]:
                    if failed is None:
                        base += paid
                    else:
                        base += paid - sum(depths)
                        rows.append([failed, depths, q])
            group[panel] = {"fixed": base, "rows": rows}
        packet[logger] = group
    return packet


def purchases(root, report):
    """Reconcile all archived purchase procedures with the full price distribution."""
    from scripts.acquisition_price import verify as all_prices
    from scripts.batch_certificate import verify as batches
    from scripts.learn_certificate import verify as sweeps

    return reconcile(report, all_prices(root), batches(root), sweeps(root))


def reconcile(report, all_prices, batches, sweeps):
    data = {"large": {}, "small": {}}
    for logger, group in data.items():
        for panel in ("fit", "test"):
            whole, batch, sweep = (src[logger][panel] for src in (all_prices, batches, sweeps))
            reference = report[panel]
            seen = reference["prices"][logger]
            modes = {"width-batch": batch, **batch["controls"], "sweep": sweep}
            require(
                set(modes)
                == {
                    "width-batch",
                    "width-vote",
                    "chronological-vote",
                    "chronological-batch",
                    "sweep",
                }
                and whole["seen"] == seen
                and whole["cheapest"] <= whole["actual"] <= whole["worst"] <= whole["census_extra"]
                and whole["census"] == seen + whole["census_extra"]
                and whole["retrieved"] == seen + whole["actual"]
                and sweep["tied"] == reference["ties"],
                "acquisition account mismatch",
            )
            rows = {}
            for key, result in modes.items():
                require(
                    result["seen"] == seen
                    and result["total"] == reference["best_paid"]
                    and tuple(result["order"]) == tuple(reference["best"])
                    and 0 <= batch["floor"] <= result["extra"] <= whole["actual"]
                    and result["calls"] <= result["extra"] <= result["calls"] * 64,
                    "acquisition method mismatch",
                )
                rows[key] = {k: result[k] for k in ("extra", "calls", "cells")}
            group[panel] = dict(
                seen=seen,
                floor=batch["floor"],
                all=whole["actual"],
                census=whole["census_extra"],
                policies=rows,
            )
    return data


def build(root):
    """Recheck the input identities on the second read before extracting prices."""
    root = Path(root)
    report = study.verify(root)
    locked = study.sealed()
    training = [
        run
        for folder, mixtures in (
            ("decision_inputs", panels.v.MIXTURES),
            ("peak_inputs", panels.NEW_MIXES),
        )
        for run in panels.panel_runs(root / folder, mixtures)
    ]
    require(plain(study.manifest(training)) == plain(locked["runs"]), "changed training archive")
    transfer, missing = study.inputs(root / "ordering_inputs")
    require(missing == report["ineligible"], "changed transfer exclusions")
    transfer = sorted(transfer, key=lambda run: run[0])
    sizes = list(panels.SIZES)
    packet = dict(
        report=report,
        tasks=list(panels.v.TASKS),
        sizes=sizes,
        runs=[
            dict(run=run[0], steps=list(run[3]), offers=offers)
            for run, offers in zip(transfer, _pack(sizes, transfer), strict=True)
        ],
        training=[offer for run in _pack(sizes, training) for offer in run],
    )
    require(len(packet["training"]) == locked["plan"]["offers"], "training offer count")
    validate(packet)
    packet["censored"] = partial(root)
    packet["purchases"] = purchases(root, report)
    return packet


def render(packet):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    require(template.count(MARKER) == 1, "missing or duplicated ordering payload")
    return template.replace(MARKER, plain(packet).replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--figure", type=Path, help="also draw the normalized purchase comparison")
    args = parser.parse_args()
    data = build(args.results)
    args.out.write_text(render(data), encoding="utf8", newline="\n")
    if args.figure:
        from scripts.acquisition_figure import figure

        args.figure.write_text(figure(data["purchases"]), encoding="utf8", newline="\n")
