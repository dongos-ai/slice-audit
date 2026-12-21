"""Audit the fitted orders without importing the library or the optimizer.

Recover every partial logger record from archived answers. Enumerate all
40,320 permutations on these records alone before using hidden bit values
to measure the realised bills and reported blockers on fixed proposals.
"""

import argparse
from itertools import accumulate, pairwise, permutations
import json
from pathlib import Path

from scripts.censored_bound import verify_prices
from scripts.order_prices import costs
from verify_ordering import inputs, manifest, sealed
from verify_peaks import NEW_MIXES, ORDER, SIZES, panel_runs, plain, read, require, v
from verify_record import _derive, _plan


def recover(hits, ordered, sizes=SIZES, batch=64):
    """Identify every depth and post-commit threshold independently."""
    bills = _derive(sizes, _plan(sizes, hits), ordered, batch)["record"]
    cuts = list(accumulate(sizes, initial=0))
    after = []
    required = [0] * len(sizes)
    for i, bits in enumerate(hits):
        if not i or bills[i - 1]["failed_task"] is None:
            for t, (a, b) in enumerate(pairwise(cuts)):
                required[t] = max(required[t], bits.count(1, a, b) - 3 * (b - a) // 100)
        if i:
            receipt = bills[i - 1]
            after.append(
                [receipt["paid"], required.copy(), receipt["depths"][-1], receipt["failed_task"]]
            )
    return after


def naive(rows, k):
    """Exhaustively optimize the free-pass shortcut. It is not a bound."""
    table = [[0] * k for _ in range(k)]
    fixed = 0
    for paid, _, depths, fail in rows:
        if fail is None:
            fixed += paid
        else:
            fixed += paid - sum(depths)
            for t, d in enumerate(depths):
                table[fail][t] += d

    def bill(seq):
        return fixed + sum(table[f][t] for j, f in enumerate(seq) for t in seq[: j + 1])

    price, order = min((bill(order), order) for order in permutations(range(k)))
    return list(order), price


def history(root, panel):
    if panel == "fit":
        runs = [
            run
            for folder, mixes in (("decision_inputs", v.MIXTURES), ("peak_inputs", NEW_MIXES))
            for run in panel_runs(root / folder, mixes)
        ]
        require(plain(manifest(runs)) == plain(sealed()["runs"]), "different training data")
    else:
        runs, _ = inputs(root / "ordering_inputs")
    return sorted(runs)


def fit_plans(path):
    """Load the proposals. Verify their optimality separately."""
    saved = read(path)
    require(type(saved) is dict and set(saved) == {"plans", "prices"}, "fit fields")
    plans = saved["plans"]
    require(type(plans) is dict and set(plans) == {"robust", "preserve", "naive"}, "plan names")
    return plans, saved["prices"]


def measure(rows, runs, logger, choices, prices):
    full = costs(SIZES, (run[4] for run in runs))
    ref = full.details(logger)
    require(full.price(logger) == sum(r[0] for r in rows), "inconsistent logger charges")
    report = {}
    for key, order in choices.items():
        low, high, possible = prices[key]
        details = full.details(order)
        delta = []
        changes = 0
        for path, base in zip(details, ref, strict=True):
            delta.append(sum(y[0] - x[0] for x, y in zip(path, base, strict=True)))
            for (_, f), (_, g) in zip(path, base, strict=True):
                require((f is None) == (g is None), "a census verdict changed")
                changes += f != g
        actual = full.price(order)
        require(low <= actual <= high and changes <= possible, "observed data outside certificate")
        require(sum(delta) == full.price(logger) - actual, "run costs")
        report[key] = dict(
            lower=low,
            upper=high,
            possible=possible,
            paid=actual,
            changes=changes,
            wins=sum(d > 0 for d in delta),
            ties=delta.count(0),
            losses=sum(d < 0 for d in delta),
            delta=delta,
        )
    return report


def verify(root=v.ROOT, *, folder=None):
    root = Path(root)
    folder = folder or root / "censored"
    names = {
        label + "-" + suffix + ".json.gz"
        for label in ("large", "small")
        for suffix in ("fit", "test", "plan")
    }
    require({p.name for p in folder.glob("*.json.gz")} == names, "log or fit receipt inventory")
    locked = sealed()["plan"]
    reports = {}
    for label, order in (("large", ORDER[::-1]), ("small", ORDER)):
        study = {}
        for panel in ("fit", "test"):
            runs = history(root, panel)
            ledgers = [
                dict(name=name, models=list(map(str, steps)), offers=recover(data, order))
                for name, _, _, steps, data, _ in runs
            ]
            log = dict(panel=panel, sizes=SIZES, order=order, batch=64, runs=ledgers)
            saved = read(folder / f"{label}-{panel}.json.gz")
            require(plain(saved) == plain(log), f"{label} {panel} altered committed log")
            rows = [offer for run in saved["runs"] for offer in run["offers"]]
            if panel == "fit":
                plans, promised = fit_plans(folder / f"{label}-plan.json.gz")
                blind, under = naive(rows, len(SIZES))
                require(plain(plans["naive"]) == plain(blind), "free-pass replay")
                choices = dict(
                    logger=list(order), **plans, trained=locked["order"], greedy=locked["greedy"]
                )
                study["orders"] = choices
                study["naive_prediction"] = under
            bounds = verify_prices(SIZES, order, rows, choices)
            prices = bounds.pop("prices")
            if panel == "fit":
                for method in ("robust", "preserve"):
                    require(
                        plain(plans[method]) == plain(bounds[method]), method + " optimum mismatch"
                    )
                require(
                    plain(promised) == plain({name: prices[name] for name in plans}), "price drift"
                )
                require(prices["preserve"][2] == 0, "alterable training explanation")
            require(
                prices["logger"] == [sum(r[0] for r in rows)] * 2 + [0], "uncertain logging price"
            )
            actual = measure(rows, runs, order, choices, prices)
            study[panel] = dict(
                runs=len(runs),
                offers=len(rows),
                reject=sum(r[3] is not None for r in rows),
                census=(len(rows) + len(runs)) * sum(SIZES),
                bounds=bounds,
                prices=actual,
            )
        reports[label] = study
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    p.add_argument("--folder", type=Path)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    report = verify(a.root, folder=a.folder)
    if a.json:
        print(json.dumps(report, indent=2))
        return
    for name, study in report.items():
        for split in ("fit", "test"):
            panel = study[split]
            print(
                name,
                split,
                panel["runs"],
                "runs,",
                panel["offers"],
                "offers,",
                panel["reject"],
                "blocks",
            )
            for method, row in panel["prices"].items():
                print(
                    f"  {method:10} {row['lower']:>10,} <= {row['paid']:>10,} <= {row['upper']:>10,}"
                    f"  first failures changed {row['changes']:3} of {row['possible']:3} possible"
                )
    print("Both partial-log plans, every logged offer and all price bounds verified.")


if __name__ == "__main__":
    main()
