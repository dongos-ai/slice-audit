"""Minimum offline prefix depths for one task with the first blocker disclosed.

This forward pass retains an explicit proof. It uses only the most confirmed
hits and most possible hits across all previous promotions. At every step it
considers every admissible *final* prefix depth for the new model. No prefix
order is selected after looking at correctness.
"""

from bisect import bisect_left
from itertools import accumulate

EVENTS = {"initial", "ship", "clear", "fail", "skip"}


def trace(rows, events):
    if not rows or len(events) != len(rows) or events[0] != "initial" or "initial" in events[1:]:
        raise ValueError("expected one initial record, then one event per offer")
    if any(e not in EVENTS for e in events):
        raise ValueError("unknown task event")
    n = len(rows[0])
    if not n or any(len(r) != n or r.count(0) + r.count(1) != n for r in rows):
        raise ValueError("nonempty equal length 0/1 response vectors required")
    return n


def suffix(n, events, rows, tol):
    """Upper bound on the possible prior record before each suffix.

    A future passing model would fail against a record larger than its true
    count plus the tolerance, even if the entire future model were revealed.
    Likewise, prior lower bounds can be forgotten after the last rejection.
    """
    cap = n
    see_failure = see_pass = False
    conditions = []
    for row, event in zip(reversed(rows), reversed(events), strict=True):
        conditions.append((cap, see_failure, see_pass))
        if event in ("ship", "clear"):
            cap = min(cap, row.count(1) + tol)
            see_pass = True
        if event == "fail":
            see_failure = True
    return conditions[::-1]


def skyline(pool):
    """Discard a state only if a cheaper one has both score bounds tighter.

    Sort lower bounds in decreasing order. A prefix minimum on upper bounds
    now suffices to test all three inequalities. Equal costs can dominate.
    """
    if len(pool) < 3:
        return pool
    at = {x: i for i, x in enumerate(sorted({h for _, h in pool}), 1)}
    infinity = 1 + max(v[0] for v in pool.values())
    tree = [infinity] * (len(at) + 1)
    kept = {}
    for a, b in sorted(pool, key=lambda pair: (-pair[0], pair[1])):
        cost, node = pool[a, b]
        j = at[b]
        while j and tree[j] > cost:
            j -= j & -j
        if j:
            continue
        kept[a, b] = (cost, node)
        j = at[b]
        while j < len(tree):
            if tree[j] > cost:
                tree[j] = cost
            j += j & -j
    return kept


def solve(rows, events, batch):
    """Return total and one optimal depth per model, including the initial."""
    n = trace(rows, events)
    if type(batch) is not int or batch < 1:
        raise ValueError("positive integer batch required")
    tol = 3 * n // 100
    depths = [*range(0, n, batch), n]
    states = {(0, 0): (0, None)}
    total = n * len(rows) + 1
    for bits, event, (cap, need_low, need_high) in zip(
        rows, events, suffix(n, events, rows, tol), strict=True
    ):
        hits = list(accumulate(bits, initial=0))
        right = [hits[d] for d in depths]
        wrong = [d - v for d, v in zip(depths, right, strict=True)]
        pool = {}
        promoting = event in ("ship", "initial")
        # A prefix with too few misses cannot satisfy the suffix upper bound.
        lower = bisect_left(wrong, n - cap) if promoting else 0
        for (low, high), (paid, prev) in states.items():
            if event == "fail":
                start = bisect_left(wrong, n + tol + 1 - low)
            elif event == "skip":
                start = 0
            else:
                start = max(lower, bisect_left(right, high - tol))
            # Rejected models never serve as a later reference. For a fixed
            # incoming state their first feasible prefix always suffices.
            end = len(depths) if promoting and (need_low or need_high) else min(start + 1, len(depths))
            for j in range(start, end):
                a = max(low, right[j]) if promoting else low
                b = max(high, n - wrong[j]) if promoting else high
                if b > cap:
                    continue
                key = (a if need_low else 0, b if need_high else 0)
                price = paid + depths[j]
                if price < pool.get(key, (total, None))[0]:
                    pool[key] = price, (depths[j], prev)
        if not pool:
            raise ValueError("the claimed events disagree with the census")
        states = skyline(pool)
    cost, node = states[0, 0]
    result = []
    while node is not None:
        d, node = node
        result.append(d)
    return cost, result[::-1]
