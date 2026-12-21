"""Lower bound on the extra answers needed to certify an order AND its price.

Keep the proposals, task-local question order and batches fixed. Every
unread bit is free. After learning, use the actual trajectories to price
certificates on this particular instance, including hypothetical prefixes
that a learner did not buy. This script never selects the learner's order.

The winner must be known through its first failure on every rejection.
At an unresolved cell on that path, keep everything else fixed and force
a pass or failure on the last question. Both cost n, but only the pass
pays for a later positive-cost blocker. The exact winning bill would be
ambiguous. Charge all such decisive prefixes missing from the original log.

Now insert one task t earlier in the winning or logging order. Until the
first known failure, only t can be unknown. Every rival must cost at least
the winning bill, plus one for an earlier lexicographic rival. The still
unknown cells bearing on that inequality all belong to t. Take the largest
necessary charge for each t and sum across disjoint tasks. Restricting the
rivals and relaxing the query choices can only weaken this lower bound.
"""

import argparse
from fractions import Fraction
from itertools import accumulate, pairwise
import json
from math import ceil
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.learn_certificate import _read, necessary  # noqa: E402
from scripts.order_prices import costs  # noqa: E402
from verify_censored import history, recover  # noqa: E402
from verify_peaks import ORDER, SIZES, plain, read, require, v  # noqa: E402


def _curve(bits, q, batch, tail):
    """Cheapest rival suffix after each actual prefix of the inserted task.

    A pass needs q hits plus the misses already seen. A failure needs
    n-q+1 misses plus the hits already seen. Appending only the desired
    outcome attains either feasible price. A pass then pays the known tail.
    At the first decisive batch only one alternative remains and its
    rounded cost equals the observed depth, even on a short last batch.
    """
    n = len(bits)
    require(0 < q <= n and tail > 0, "missing hurdle or known failure")

    def rounded(count):
        return min(n, ((count + batch - 1) // batch) * batch)

    points = []
    depth = hits = 0
    while True:
        misses = depth - hits
        if hits >= q or misses > n - q:
            price = depth + (tail if hits >= q else 0)
            points.append((depth, price))
            return points
        low = min(rounded(n - q + 1 + hits), rounded(q + misses) + tail)
        points.append((depth, low))
        end = min(n, depth + batch)
        hits += bits.count(1, depth, end)
        depth = end


def _hull(points):
    """Upper concave envelope of (extra answers, least possible rival bill)."""
    hull = []
    for x, y in points:
        if hull:
            require(x > hull[-1][0] and y >= hull[-1][1], "nonmonotone purchase frontier")
        while len(hull) >= 2:
            a, b = hull[-2]
            c, d = hull[-1]
            if (d - b) * (x - c) > (y - d) * (c - a):
                break
            hull.pop()
        hull.append((x, y))
    return hull


def _fractional(curves, gain):
    """Minimum cost to gain this much in the relaxed, separable problem.

    Mixing prefixes permits each row's upper hull. Its slopes decrease,
    so buying segments in decreasing slope order respects each row. Check
    the supporting line on every original point as a separate dual proof.
    For slope s, each row's gain is at most s times its cost plus the
    largest intercept among its points. Sum and solve for total cost.
    """
    if gain <= 0:
        return Fraction()
    segments = []
    for points in curves:
        for (x, y), (u, v_) in pairwise(_hull(points)):
            if v_ > y:
                segments.append((Fraction(v_ - y, u - x), v_ - y))
    paid = Fraction()
    remaining = gain
    for slope, capacity in sorted(segments, reverse=True):
        take = min(remaining, capacity)
        paid += take / slope
        remaining -= take
        if not remaining:
            a, b = slope.numerator, slope.denominator
            intercept = sum(
                max(b * (y - points[0][1]) - a * x for x, y in points) for points in curves
            )
            require(paid == Fraction(b * gain - intercept, a), "supporting price mismatch")
            return paid
    raise ValueError("even complete retrieval cannot certify this rival")


def _attainable(curves, n, batch, price):
    """Round up to the next possible sum of prefix costs for one task.

    Every row can stop after any whole number of batches through its
    decisive depth d. Only rows reaching n can take a short last batch.
    If exactly j do so, their combined cost is j*n. All other rows together
    can buy any integer number of batches from zero through
    sum(floor(d/batch)) - j*floor(n/batch). Minimize over j. Any purchases
    after an already decisive prefix can be dropped for this inequality.
    """
    lo = ceil(price)
    ends = [points[-1][0] for points in curves]
    whole = sum(d // batch for d in ends)
    tails = ends.count(n) if n % batch else 0
    best = sum(ends)
    require(best >= lo, "fractional bound exceeds full cost")
    for j in range(tails + 1):
        batches = max(0, (lo - j * n + batch - 1) // batch)
        if batches <= whole - j * (n // batch):
            best = min(best, j * n + batches * batch)
    return best


def _insertions(base, task):
    """Move task earlier. Moving it later could expose many hidden tasks."""
    position = base.index(task)
    for i in range(position):
        yield base[:i] + (task,) + base[i:position] + base[position + 1 :]


def _rival(rows, fixed, sizes, batch, offsets, task, order, target, actual):
    low = fixed
    curves = []
    for bits, q, known in rows:
        tail = None
        for t in order:
            if known[t] is None:
                require(t == task and tail is None, "unexpected second unknown task")
                tail = 0
                continue
            amount, failed = known[t]
            if tail is None:
                low += amount
            else:
                tail += amount
            if failed:
                break
        else:
            raise ValueError("insertion lost its known blocker")
        if tail is not None:
            cell = bits[offsets[task] : offsets[task + 1]]
            points = _curve(cell, q[task], batch, tail)
            curves.append(points)
            low += points[0][1]
    require(
        low + sum(p[-1][1] - p[0][1] for p in curves) == actual >= target,
        "rival does not reconcile with full prices",
    )
    fractional = _fractional(curves, target - low)
    return dict(
        order=list(order),
        target=target,
        lower=low,
        actual=actual,
        cells=len(curves),
        fractional=str(fractional),
        ceil=ceil(fractional),
        additional=_attainable(curves, sizes[task], batch, fractional),
    )


def bound(log, trajectories):
    """Compute a hindsight certificate lower bound from trusted partial logs and full bits."""
    sizes, batch = tuple(log["sizes"]), log["batch"]
    logger = tuple(log["order"])
    require(1 <= len(sizes) <= 8, "expected one to eight tasks")
    trajectories = tuple(trajectories)
    full = costs(sizes, trajectories, batch)
    total, winner = min((bill, seq) for seq, bill in full.prices())
    offsets = tuple(accumulate(sizes, initial=0))
    rows = []
    mandatory = cells = fixed = 0
    for run, hits, visits in zip(log["runs"], trajectories, full._runs, strict=True):
        require(plain(run["offers"]) == plain(recover(hits, logger, sizes, batch)), "wrong log")
        for offer, bits, model in zip(run["offers"], hits[1:], visits, strict=True):
            paid, q, depths, failed = offer
            if failed is None:
                fixed += paid
                continue
            fixed += paid - sum(depths)
            known = [None] * len(sizes)
            for t, depth in enumerate(depths):
                if depth or not q[t]:
                    known[t] = (depth, t == failed)
            for t in winner:
                if known[t] is None:
                    mandatory += model.visits[t]
                    cells += 1
                    known[t] = (model.visits[t], bool(model.failures & (1 << t)))
                if known[t][1]:
                    break
            rows.append((bits, q, known))
    require((cells, mandatory) == necessary(log, full._runs, winner), "mandatory floor drift")

    per_task = []
    for task in range(len(sizes)):
        rivals = {}
        for source, base in (("winner", winner), ("logger", logger)):
            for order in _insertions(base, task):
                if order != winner:
                    rivals.setdefault(order, []).append(source)
        prices = []
        for order, sources in sorted(rivals.items()):
            target = total + int(order < winner)
            result = _rival(
                rows, fixed, sizes, batch, offsets, task, order, target, full.price(order)
            )
            prices.append(dict(source="+".join(sources), **result))
        if not prices:
            per_task.append(dict(task=task, order=None, additional=0, max_ceil=0))
            continue
        best = max(prices, key=lambda r: (r["additional"], Fraction(r["fractional"])))
        per_task.append(dict(task=task, max_ceil=max(p["ceil"] for p in prices), **best))
    additional = sum(row["additional"] for row in per_task)
    return dict(
        order=list(winner),
        total=total,
        mandatory_cells=cells,
        mandatory=mandatory,
        additional=additional,
        floor=mandatory + additional,
        ceil_floor=mandatory + sum(row["max_ceil"] for row in per_task),
        per_task=per_task,
    )


def verify(root=v.ROOT, *, folder=None):
    """Check the floor against the learning receipts. Replay those with learn_certificate.py."""
    root = Path(root)
    folder = Path(folder) if folder is not None else root / "learning"
    report = {"large": {}, "small": {}}
    for panel in ("fit", "test"):
        data = history(root, panel)
        for logger, order in (("large", ORDER[::-1]), ("small", ORDER)):
            name = f"{logger}-{panel}.json"
            log = read(root / "censored" / (name + ".gz"))
            meta = {k: x for k, x in log.items() if k != "runs"}
            expected = dict(panel=panel, sizes=SIZES, batch=64, order=order)
            require(plain(meta) == plain(expected), "logging configuration")
            for run, (key, _, _, steps, _, _) in zip(log["runs"], data, strict=True):
                require(run["name"] == key and run["models"] == list(map(str, steps)), "identity")
            result = bound(log, [entry[4] for entry in data])
            learned = _read(folder / name)
            require(
                learned["panel"] == panel
                and learned["logger"] == logger
                and plain(learned["order"]) == plain(result["order"])
                and type(learned["total"]) is int
                and learned["total"] == result["total"]
                and type(learned["extra"]) is int
                and sum(r[3] for r in learned["rounds"]) == learned["extra"] >= result["floor"],
                "incompatible learned certificate",
            )
            report[logger][panel] = dict(extra=learned["extra"], **result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = verify(args.root, folder=args.folder)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("Extra prefix answers to certify the winning order and its exact bill")
        for logger, panels in report.items():
            for panel, r in panels.items():
                print(
                    f"{logger:5} {panel:4}  {r['mandatory']:,} mandatory + "
                    f"{r['additional']:,} for rivals = {r['floor']:,} lower bound, "
                    f"{r['extra']:,} acquired"
                )
