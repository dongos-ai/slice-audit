"""Sharp two-order bill differences under one completion of a Record log.

The logger saw the first failure and all preceding passes. A reordered
review can stop there or at an earlier hidden task with a positive hurdle.
Two proposed stops are jointly possible exactly when neither order requires
the other's blocker to pass. Every other jointly visited task has the same
status and costs the same on both paths. Its signed contribution is zero.

An exclusive hidden task can attain either extreme for its required status.
Put all necessary hits (or misses) first for the earliest decisive batch.
For the latest, make the last required hit (or miss) arrive on the last
item. The remaining tasks can be filled independently. Every rejection
keeps its logged failure somewhere, so thresholds and future offers stay
fixed. Thus both endpoints add across fresh challengers. Intermediate
integers need not be attainable, and changing the two orders may require
a different completion.
"""

from functools import cache


def _paths(order, blocker, unknown):
    passed = set()
    for task in order:
        if task == blocker or task in unknown:
            yield frozenset(passed), task
        if task == blocker:
            return
        passed.add(task)


def _exclusive(left, right, blocker, unknown):
    """Keep only the terms that survive cancellation under compatible stops."""
    for lp, lf in _paths(left, blocker, unknown):
        for rp, rf in _paths(right, blocker, unknown):
            if lf in rp or rf in lp:
                continue
            plus = (lp | {lf}) - (rp | {rf})
            minus = (rp | {rf}) - (lp | {lf})
            yield tuple((t, t == lf) for t in plus), tuple((t, t == rf) for t in minus)


def interval(sizes, logged, rows, left, right, batch=64):
    """Return min and max of paid(left) minus paid(right) over a shared log.

    Supply previously verified (paid, hurdles_after, depths, first_failure)
    rows from one logging permutation. Approvals and initialization cancel.
    """
    sizes = tuple(sizes)
    n = len(sizes)
    if not 1 <= n <= 8 or any(type(x) is not int or x <= 0 for x in sizes):
        raise ValueError("expected one to eight positive task sizes")
    if type(batch) is not int or not 1 <= batch <= 64:
        raise ValueError("expected a batch size in 1..64")
    logged, left, right = tuple(logged), tuple(left), tuple(right)
    for order in (logged, left, right):
        if any(type(t) is not int for t in order) or sorted(order) != list(range(n)):
            raise ValueError("expected a task permutation")

    @cache
    def plans(blocker, unknown):
        return tuple(_exclusive(left, right, blocker, unknown))

    def rounded(t, count):
        return min(sizes[t], ((count + batch - 1) // batch) * batch)

    low = high = 0
    for _, q, depths, blocker in rows:
        if blocker is None:
            continue
        if type(blocker) is not int or blocker not in logged or len(q) != n or len(depths) != n:
            raise ValueError("invalid rejection")
        unknown = frozenset(t for t in logged[logged.index(blocker) + 1 :] if q[t])
        # Columns are earliest pass, earliest failure, and latest for either.
        costs = [(d, d, d) for d in depths]
        for t in unknown:
            costs[t] = (rounded(t, q[t]), rounded(t, sizes[t] - q[t] + 1), sizes[t])
        lows, highs = [], []
        for plus, minus in plans(blocker, unknown):
            a = b = 0
            for t, failed in plus:
                a += costs[t][failed]
                b += costs[t][2]
            for t, failed in minus:
                a -= costs[t][2]
                b -= costs[t][failed]
            lows.append(a)
            highs.append(b)
        low += min(lows)
        high += max(highs)
    return low, high
