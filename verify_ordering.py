"""Rebuild the training optimum and check transfer on every archived offer.

Uses only the standard library. Full scores determine the true verdict, first
failure and accepted path. The no-revisit checker reconstructs every prefix.
An independent visit-price calculation prices all fixed orders.
"""

import argparse
import csv
from hashlib import sha256
from itertools import accumulate, pairwise, permutations
import json
from math import factorial
from pathlib import Path

import verify_peaks as p
from scripts.order_prices import costs
from scripts.ordering_report import METHODS, summarize
from verify_peaks import plain, require, v
from verify_record import _derive, _plan

DOCS = Path(__file__).resolve().parent / "docs"
MIXES = ("dclm-baseline-top-fw-10p", "dolma1.7-no-flan", "falcon-with-cc-top-tulu-10p")
# These local ledgers cover the design and the pre-transfer fitted schedule.
SEALS = {
    "ORDERING": "3e2c9815e2a17443b7ab086b873c5cf8f521e11919a723c9e35f52af50281a5c",
    "FITTED-ORDER": "9e0a01201d22811521d864ae753781bab04c3c4d0255dcecf1872fcdfa0e8db0",
}
# Digest over the observed post-study steps, labels and exclusion rows.
TRANSFER = "3ffa232cd34a7681e8476ec43ff26eabe16cfd18d2b4e7707a4f4354ad2da8da"


def sealed():
    for stem, expected in SEALS.items():
        ledger = (DOCS / (stem + ".sha256")).read_bytes()
        require(sha256(ledger).hexdigest() == expected, "changed " + stem + " ledger")
        for line in ledger.decode("ascii").splitlines():
            digest, filename = line.split(maxsplit=1)
            file = DOCS.parent / filename
            require(sha256(file.read_bytes()).hexdigest() == digest, "changed " + filename)
    return json.loads((DOCS / "fitted-order.json").read_text(encoding="ascii"))


def manifest(runs):
    return {
        name: dict(steps=list(steps), sha256=sha256(b"".join(hits)).hexdigest())
        for name, _, _, steps, hits, _ in runs
    }


def enumerate_orders(f, orders):
    """Check the full lexicographic enumeration, including ties."""
    width = len(f.greedy)
    prices = []
    trained = f.price(orders["trained"])
    for expected, (order, paid) in zip(permutations(range(width)), f.prices(), strict=True):
        require(expected == order and type(paid) is int and paid >= 0, "bad enumeration")
        prices.append((paid, order))
    amount, best = min(prices)
    require(len(prices) == factorial(width) and f.price(best) == amount, "missing optimum")
    totals = {m: f.price(order) for m, order in orders.items()}
    for m, order in orders.items():
        require((totals[m], order) in prices, "operational permutation missing")
    return dict(
        best=best,
        best_paid=amount,
        ties=sum(bill == amount for bill, _ in prices),
        cheaper=sum(bill < trained for bill, _ in prices),
        equal=sum(bill == trained for bill, _ in prices),
        prices=totals,
        count=len(prices),
        total=sum(bill for bill, _ in prices),
        worst=max(prices)[0],
    )


def initial_and_pass(sizes, hits, order):
    rows = _derive(sizes, _plan(sizes, hits), order, 64)["record"]
    initial = sum(rows[0]["depths"][0])
    return initial + sum(sum(r["depths"][-1]) for r in rows if r["decision"] == "ship")


def training(root):
    locked = sealed()
    runs = [
        row
        for folder, mixtures in (("decision_inputs", v.MIXTURES), ("peak_inputs", p.NEW_MIXES))
        for row in p.panel_runs(root / folder, mixtures)
    ]
    data = [row[4] for row in runs]
    require(len(runs) == len(manifest(runs)) == 35, "wrong training panel")
    f = costs(p.SIZES, data)
    orders = dict(
        small=p.ORDER, large=p.ORDER[::-1], greedy=f.greedy, trained=tuple(locked["plan"]["order"])
    )
    full = enumerate_orders(f, orders)
    fitted = dict(
        batch=64, names=list(v.TASKS), sizes=p.SIZES, runs=manifest(runs),
        plan=dict(
            order=full["best"], total=full["best_paid"], greedy=f.greedy,
            greedy_total=f.price(f.greedy), trajectories=len(data),
            offers=sum(len(run) - 1 for run in data),
            # With no tasks visited on rejections, only pass and initial fees remain.
            base=sum(initial_and_pass(p.SIZES, hits, p.ORDER) for hits in data),
        ),
    )
    require(plain(locked) == plain(fitted), "frozen fit differs from exhaustive pricing")
    return orders, full


def exclusions(folder):
    with (folder / "ineligible.csv").open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader, None) == "mixture size seed step items suite hits_sha256".split(),
                "exclusion fields")
        rows = list(reader)
    names = []
    for mix, size, seed, step, n, suite, digest in rows:
        require(mix in MIXES and (size, int(seed)) in v.SCHEDULE and str(int(seed)) == seed,
                "excluded unknown model")
        if step:
            require(int(step) > 0 and n == str(v.N) and suite == v.SUITE and
                    len(digest) == 64 and bytes.fromhex(digest).hex() == digest,
                    "invalid excluded checkpoint")
        else:
            require((n, suite, digest) == ("0", "", ""), "absent model has data")
        names.append((mix, size, int(seed)))
    require(names == sorted(set(names)), "exclusion order or duplicate")
    return rows, frozenset(names)


def inputs(folder):
    missing, skip = exclusions(folder)
    runs = list(v.panels(folder, mixtures=MIXES, exclusions=skip))
    require(len(runs) + len(skip) == len(MIXES) * len(v.SCHEDULE), "transfer run count")
    fingerprint = sha256(plain([missing, manifest(runs)]).encode("ascii")).hexdigest()
    require(fingerprint == TRANSFER, "transfer input digest " + fingerprint)
    return runs, missing


def census(sizes, hits):
    """Evaluate every task on every checkpoint, updating peaks only after a pass."""
    cuts = list(accumulate(sizes, initial=0))
    peak = [0] * len(sizes)
    failures = []
    for i, row in enumerate(hits):
        counts = [row.count(1, a, b) for a, b in pairwise(cuts)]
        missed = {t for t, n in enumerate(sizes) if 100 * (peak[t] - counts[t]) > 3 * n}
        if not missed:
            peak = list(map(max, peak, counts))
        if i:
            failures.append(missed)
    return failures


def audit_run(run, receipt, orders, details, sizes=p.SIZES, *, methods=METHODS):
    name, mix, size, steps, hits, _ = run
    require(set(receipt) == {"run", "steps", "audits"} and receipt["run"] == name and
            plain(receipt["steps"]) == plain(steps), name + " checkpoint order")
    audits = receipt["audits"]
    require(set(orders) == set(audits) == set(methods), name + " method set")
    failures = census(sizes, hits)
    plan = _plan(sizes, hits)
    paid, changed, switches = {}, {}, {}
    for method, order in orders.items():
        rows = audits[method]
        label = f"{name} {method}"
        truth = _derive(sizes, plan, order, 64)["record"]
        require(plain(truth) == plain(rows), label + " prefix, vote or switch history")
        paid[method] = sum(r["paid"] for r in rows)
        switches[method] = sum(r["switches"] for r in rows)
        changed[method] = sum(
            a["failed_task"] != b["failed_task"]
            for a, b in zip(rows, audits["trained"], strict=True)
        )
        for row, fail, price in zip(rows, failures, details[method], strict=True):
            first = next((t for t in order if t in fail), None)
            require(row["failed_task"] == first and (row["decision"] == "ship") == (not fail),
                    label + " census")
            require((row["paid"], first) == price, label + " price")
    require(len(set(switches.values())) == 1, name + " changed switch count")
    return dict(
        run=name, mix=mix, size=size, offers=len(failures), rejections=sum(map(bool, failures)),
        paid=paid, changed=changed, switches=switches["trained"],
    )


def verify(root=v.ROOT, *, source=None, receipts=None):
    orders, fit = training(root)
    runs, missing = inputs(source or root / "ordering_inputs")
    folder = receipts or root / "ordering"
    require({x.name for x in folder.iterdir()} == {r[0]+".json.gz" for r in runs}, "receipt set")
    f = costs(p.SIZES, [r[4] for r in runs])
    require(set(r[0] for r in runs).isdisjoint(sealed()["runs"]), "training overlap")
    details = {m: f.details(order) for m, order in orders.items()}
    rows = []
    for i, run in enumerate(runs):
        receipt = p.read(folder / (run[0] + ".json.gz"))
        row = audit_run(run, receipt, orders, {m: d[i] for m, d in details.items()})
        row["best_paid"], row["best"] = min(
            (bill, order) for order, bill in costs(p.SIZES, [run[4]]).prices()
        )
        rows.append(row)
    summary = summarize(rows)
    test = enumerate_orders(f, orders)
    require(summary["primary"]["paid"] == test["prices"], "pooled bills")
    test["separate"] = sum(r["best_paid"] for r in rows)
    test["switches"] = sum(r["switches"] for r in rows)
    require(test["separate"] <= test["best_paid"] <= test["prices"]["trained"], "optima")
    return dict(orders=orders, fit=fit, test=test, ineligible=missing, **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = verify(args.root, source=args.inputs, receipts=args.receipts)
    if args.json:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    else:
        s = result["primary"]
        lo, hi = result["interval"] or (float("nan"), float("nan"))
        print(f"{s['runs']} runs, {s['offers']} offers, all 4 operational histories per offer")
        print(f"Trained vs large first {s['mean']:.4%} [{lo:.4%}, {hi:.4%}]")
        print(f"Material gain {result['material']}, cheaper orders {result['test']['cheaper']}/40320")
        print("Use --json for every run, subgroup, method and exclusion.")


if __name__ == "__main__":
    main()
