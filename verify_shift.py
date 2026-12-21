"""Independently reprice an order chosen from incomplete large-model logs at smaller scales.

No source models, scoring library, or NumPy are needed. The size manifest
was frozen before reduction. The outcome digest below was added afterwards.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.order_prices import costs
from scripts.shift_inputs import design, METHODS
from scripts.shift_contrast import summarize, FEE, FLOOR
from verify_censored import recover, fit_plans
from verify_ordering import audit_run, enumerate_orders, manifest, sealed
from verify_peaks import plain, read, ORDER, SIZES, v
from verify_trajectories import array, N, SUITE, TASKS, require, unique_fields

INPUT_DIGEST = "e78013bf8c27f24a7173e61cfc81297fb8d517c8f51872e8c94e78abb4a25e01"
FIELDS = "mixture size seed steps first last items identity file".split()


def load_one(path, steps):
    """Preserve an irregular schedule exactly as inventoried, including the last step."""
    with ZipFile(path) as z:
        keys = ("hits", "identity", "tasks", "steps", "sizes")
        require(sorted(z.namelist()) == sorted(k + ".npy" for k in keys), "trajectory members")
        require(array(z, "steps", (len(steps),)) == tuple(steps), "step ledger")
        require(array(z, "identity", ()) == (SUITE,), "suite")
        require(array(z, "tasks", (len(TASKS),)) == tuple(TASKS), "task labels")
        require(array(z, "sizes", (len(SIZES),)) == tuple(SIZES), "task sizes")
        bits = array(z, "hits", (len(steps), N))
    return [bits[i : i + N] for i in range(0, len(bits), N)]


def check_inventory(folder, expected):
    """Check all CSV counts against the locked step names before scoring."""
    mixtures = defaultdict(list)
    for name, steps in expected.items():
        mix, size, seed = name.rsplit("-", 2)
        mixtures[mix].append(
            [
                mix,
                size,
                seed,
                str(len(steps)),
                str(steps[0]),
                str(steps[-1]),
                str(N),
                SUITE,
                name + ".npz",
            ]
        )
    files = {name + ".npz" for name in expected}
    files.update(name + ".csv" for name in mixtures)
    files.add("singletons.json")
    require({p.name for p in folder.iterdir()} == files, "input inventory")
    require(json.loads((folder / "singletons.json").read_bytes()) == [], "unexpected singletons")
    for mix, rows in sorted(mixtures.items()):
        with (folder / (mix + ".csv")).open(encoding="ascii", newline="") as f:
            reader = csv.reader(f, strict=True)
            require(
                next(reader, None) == FIELDS and sorted(reader) == sorted(rows),
                "mixture manifest " + mix,
            )


def load(folder, expected):
    check_inventory(folder, expected)
    runs = []
    for name, steps in sorted(expected.items()):
        mix, size, _ = name.rsplit("-", 2)
        hits = load_one(folder / (name + ".npz"), steps)
        runs.append((name, mix, size, steps, hits, None))
    return runs


def fingerprint(runs):
    return sha256(plain(manifest(runs)).encode("ascii")).hexdigest()


def check_orders(plan, root):
    """Connect the pre-reduction list to prior training receipts and fee."""
    locked = sealed()["plan"]
    log_orders, _ = fit_plans(root / "censored" / "large-plan.json.gz")
    orders = dict(
        large=ORDER[::-1],
        small=ORDER,
        robust=log_orders["robust"],
        preserve=log_orders["preserve"],
        trained=locked["order"],
    )
    require(plain(orders) == plain(plan["orders"]), "different order")
    require(plain(orders["robust"]) == plain(locked["greedy"]), "different rate rule")
    fee = read(root / "batches" / "large-fit.json.gz")
    require(
        fee["extra"] == FEE
        and fee["order"] == orders["trained"]
        and fee["total"] == locked["total"],
        "unmatched acquisition",
    )
    # Verify that the floor used for the cost comparison is tied to the
    # same training order and log. Full purchase checks also run in verify_all.
    from scripts.insertion_floor import bound
    from verify_censored import history

    training = history(root, "fit")
    necessary = bound(read(root / "censored" / "large-fit.json.gz"), [r[4] for r in training])
    require(
        necessary["floor"] == FLOOR
        and necessary["order"] == orders["trained"]
        and necessary["total"] == fee["total"],
        "unmatched floor",
    )


def headroom(pooled, robust, economics):
    """A best single order cannot recoup a fee bigger than this saving."""
    gap = robust - pooled["best_paid"]
    require(gap >= 0 and gap >= economics["gross"], "hindsight smaller than operational gain")
    return dict(
        best=pooled["best"],
        best_paid=pooled["best_paid"],
        ties=pooled["ties"],
        compared=pooled["count"],
        gross=gap,
        net=gap - economics["fee"],
        net_at_floor=gap - economics["floor"],
    )


def retrospective(pricer, runs, orders, log, prices, economics, pooled):
    """Post-study bounds. Keep the observed five-order comparison separate."""
    from scripts.shared_log import interval
    from scripts.shift_flex import bounds

    low, high = interval(SIZES, orders["large"], log, orders["robust"], orders["trained"])
    x, y = prices["robust"], prices["trained"]
    separate = (x[0] - y[1], x[1] - y[0])
    minimum = bounds(pricer, runs)
    require(
        minimum["global"] == pooled["best_paid"]
        and separate[0] <= low <= economics["gross"] <= high <= separate[1],
        "inconsistent post-study price bounds",
    )
    return dict(
        separate=separate,
        common=(low, high),
        hindsight=minimum,
    )


def audit(runs, directory, plan):
    """Use separate prefix, full-vote and all-permutation price calculations."""
    from scripts.shift_checks import analyze

    orders = {k: tuple(o) for k, o in plan["orders"].items()}
    require(
        {p.name for p in directory.iterdir()} == {r[0] + ".json.gz" for r in runs}, "receipt set"
    )
    f = costs(SIZES, [r[4] for r in runs])
    details = {m: f.details(order) for m, order in orders.items()}
    rows, log = [], []
    for i, run in enumerate(runs):
        name, mix, _, _, hits, _ = run
        record = read(directory / (name + ".json.gz"))
        detail = {method: values[i] for method, values in details.items()}
        row = audit_run(run, record, orders, detail, methods=METHODS)
        row["cohort"] = plan["sources"][mix]["cohort"]
        rows.append(row)
        log.extend(recover(hits, orders["large"]))
    results = summarize(rows)
    accounting = analyze(orders, details, log, SIZES)
    require(results["primary"]["paid"] == accounting["paid"], "charge totals")
    # Freeze the five observed bills before attaching the hindsight diagnostic.
    pooled = enumerate_orders(f, orders)
    require(pooled["prices"] == accounting["paid"], "all-order pricing differs")
    results.update(
        runs=rows,
        accounting=accounting,
        retrospective=retrospective(
            f, runs, orders, log, accounting["prices"], results["economics"], pooled
        ),
        headroom=headroom(pooled, accounting["paid"]["robust"], results["economics"]),
    )
    return results


def verify(root=v.ROOT, *, source=None, receipts=None):
    from scripts.shift_overlap import collisions

    root = Path(root)
    plan, expected = design()
    check_orders(plan, root)
    runs = load(source or root / "shift_inputs", expected)
    digest = fingerprint(runs)
    require(digest == INPUT_DIGEST, "changed answer ledger " + digest)
    duplicates = collisions(root, runs, plan)
    study = audit(runs, receipts or root / "shift", plan)
    counts = Counter(r[2] for r in runs)
    summary = study["primary"]
    require(
        summary["runs"] == len(expected) == 208
        and summary["n_mixtures"] == 16
        and summary["offers"] == 6164
        and sum(len(r[3]) for r in runs) == 6372
        and dict(counts)
        == {"4M": 16, "20M": 16, "60M": 16, "90M": 16, "150M": 48, "300M": 48, "530M": 48},
        "coverage",
    )
    return dict(
        orders=plan["orders"],
        input_digest=digest,
        duplicates=duplicates,
        coverage=True,
        material=study["above_2pct"],
        **study,
    )


def check_published(path, report):
    """Reject changed summaries, even if their claimed headline has not changed."""
    published = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    require(plain(report) == plain(published), "published size-shift report differs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--receipts", type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    report = verify(source=args.inputs, receipts=args.receipts)
    if args.inputs is None and args.receipts is None:
        check_published(v.ROOT / "shift.json", report)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        s, e, h = report["primary"], report["economics"], report["headroom"]
        print(
            f"{s['runs']} smaller histories · {s['offers']} offers · "
            f"{s['offers'] * len(METHODS)} exact decisions · {s['rejections']} rejections"
        )
        lo, hi = report["interval"]
        print(
            f"Robust vs Large  {s['mean']:.5%} [{lo:.5%}, {hi:.5%}]   material gain {report['material']}"
        )
        print(f"Trained vs Robust  gross {e['gross']:+,}   after acquisition {e['net']:+,} answers")
        print(f"Best fixed order vs Robust in hindsight  {h['gross']:,} of {e['fee']:,} fee")


if __name__ == "__main__":
    main()
