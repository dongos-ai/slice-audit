"""Price verified peak audits under a hypothetical linear switch charge.

Each question costs one. A switch costs lambda questions. The first model
is free to load. Positive savings always favor Lazy. No wall times enter.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verify_record


PRICES = (0, 1, 10, 100)
COMPARATORS = ("record", "terminal", "commit")
METHODS = ("lazy", *COMPARATORS)


def ratio(x):
    return f"{x.numerator}/{x.denominator}"


def contrast(saved, extra_switches):
    """The comparator's bill minus Lazy's is saved - lambda * extra_switches."""
    if type(saved) is not int or saved < 0 or type(extra_switches) is not int:
        raise ValueError("expected integer differences and nested question purchases")
    if extra_switches == 0:
        tie = "all" if saved == 0 else "none"
    else:
        root = Fraction(saved, extra_switches)
        tie = ratio(root) if root >= 0 else "none"
    return dict(saved=saved, extra_switches=extra_switches, break_even=tie)


def compare(runs):
    """Pool the two cost coefficients, then intersect the per-run weak losses.

    An equal question bill and fewer Lazy switches gives a tie at zero only.
    More generally, an advantage in both costs rules out any nonnegative tie.
    """
    if not runs:
        raise ValueError("empty comparison")
    pooled = contrast(
        sum(r["saved"] for r in runs.values()),
        sum(r["extra_switches"] for r in runs.values()),
    )
    tied, never, roots = [], [], {}
    for name, row in runs.items():
        tie = row["break_even"]
        if tie == "all":
            tied.append(name)
        elif tie == "none":
            never.append(name)
        else:
            roots[name] = Fraction(tie)
    last = max(roots.values(), default=None)
    reverse = any(row["extra_switches"] < 0 for row in runs.values())
    if never or (reverse and last is not None and last > 0):
        cutoff = "never"
    elif reverse:
        cutoff = "zero only"
    else:
        cutoff = "from " + ratio(last if last is not None else Fraction(0))
    at = {}
    for price in PRICES:
        margins = [r["saved"] - price * r["extra_switches"] for r in runs.values()]
        at[str(price)] = dict(
            wins=sum(m > 0 for m in margins),
            ties=margins.count(0),
            losses=sum(m < 0 for m in margins),
            pooled_saved=sum(margins),
        )
    return dict(
        **pooled,
        largest_finite=ratio(last) if last is not None else None,
        largest_runs=[name for name, root in roots.items() if root == last],
        no_lazy_win=cutoff,
        always_tied=tied,
        never_tied=never,
        at=at,
    )


def bills(methods):
    out = {}
    for key in METHODS:
        q, s = methods[key]["paid"], methods[key]["switches"]
        if type(q) is not int or type(s) is not int or not 0 <= s < q:
            raise ValueError("invalid purchase or switch count")
        out[key] = dict(paid=q, switches=s)
    if not (out["lazy"]["paid"] <= out["terminal"]["paid"]
            <= out["record"]["paid"] <= out["commit"]["paid"]):
        raise ValueError("non-nested purchases")
    return out


def end_credit(totals):
    return {k: totals["record"][k] - totals["terminal"][k] for k in ("paid", "switches")}


def setting(report, variant):
    """Maintain the same named trajectory pairs for all three comparisons."""
    runs = []
    names = set()
    for item in report["runs"]:
        name = item["name"]
        if not name or name in names:
            raise ValueError("missing or repeated trajectory")
        names.add(name)
        row = bills(item["methods"][variant])
        comparisons = {
            k: contrast(
                row[k]["paid"] - row["lazy"]["paid"],
                row["lazy"]["switches"] - row[k]["switches"],
            )
            for k in COMPARATORS
        }
        runs.append(dict(name=name, totals=row, comparisons=comparisons, end_credit=end_credit(row)))
    totals = bills(report["methods"][variant]["totals"])
    for policy, bill in totals.items():
        for key, value in bill.items():
            if value != sum(r["totals"][policy][key] for r in runs):
                raise ValueError("published totals disagree with trajectory bills")
    return dict(
        totals=totals,
        comparisons={
            k: compare({r["name"]: r["comparisons"][k] for r in runs}) for k in COMPARATORS
        },
        runs=runs,
        end_credit=end_credit(totals),
    )


def prices(root):
    reports = verify_record.verify(root)
    return {
        panel: {key: setting(report, key) for key in report["methods"]}
        for panel, report in reports.items()
    }


def display(results):
    print("Hypothetical switch prices in questions. The first model loads free. No clock data.")
    print("Lazy wins / ties / losses by run. Last tie excludes runs tied at every price.")
    for panel, variants in results.items():
        for label, report in variants.items():
            lazy = report["totals"]["lazy"]
            end = report["end_credit"]
            print(
                f"\n{panel} {label}, {len(report['runs'])} runs. Lazy {lazy['paid']:,} questions, "
                f"{lazy['switches']:,} switches. Known end saves {end['paid']:,} questions "
                f"and {end['switches']:,} switches."
            )
            columns = "".join(f"{'at ' + str(x):>10}" for x in PRICES)
            print(
                f"{'vs':9} {'questions':>10} {'switches':>9} {'pooled tie':>15} "
                f"{'last tie':>15} {'no Lazy wins':>20}{columns}"
            )
            for key, item in report["comparisons"].items():
                bill = report["totals"][key]
                cells = [
                    f"{a['wins']}/{a['ties']}/{a['losses']}" for a in item["at"].values()
                ]
                print(
                    f"{key:9} {bill['paid']:10,} {bill['switches']:9,} {item['break_even']:>15} "
                    f"{item['largest_finite'] or '-':>15} {item['no_lazy_win']:>20}"
                    + "".join(f"{cell:>10}" for cell in cells)
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--json", action="store_true", help="include each run and exact price ratios")
    args = parser.parse_args()
    results = prices(args.root)
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        display(results)


if __name__ == "__main__":
    main()
