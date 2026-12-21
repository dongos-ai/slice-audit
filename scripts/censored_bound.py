"""Exact cost envelopes for permuting tasks after first-failure logging.

An approved offer has the same bill in every order. A rejected challenger
still fails its known task, so neither case changes future thresholds.
Every unvisited positive-threshold cell can pass on its very last answer.
That single completion jointly attains the upper price of *every* order.
It lets us sum bills by ordered task pairs before enumerating permutations.

The lower endpoint is specific to an order. At each rejection, compare
stopping on each eligible unknown task with reaching the logged failure.
Every earlier unknown task can pass at its earliest batch. Fresh challengers
make these choices independent across rows in the sense of feasibility.
There is no distributional assumption about the missing answers.
"""

from collections.abc import Mapping, Set
from itertools import permutations


def _sequence(values):
    if isinstance(values, (str, Mapping, Set)):
        raise ValueError("expected an ordered sequence")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("expected a sequence") from exc


def _permutation(order, n):
    order = _sequence(order)
    if any(type(t) is not int for t in order) or sorted(order) != list(range(n)):
        raise ValueError("expected a task permutation")
    return order


def _lower(rejections, order, fixed):
    """Try each possible first failure exactly once on each rejected offer."""
    changes = 0
    for failed, through, stop in rejections:
        partial = 0
        early = None
        for t in order:
            if t == failed:
                partial += through[t]
                break
            if stop[t]:
                cost = partial + stop[t]
                early = cost if early is None else min(early, cost)
            partial += through[t]
        if early is not None:
            changes += 1
            partial = min(partial, early)
        fixed += partial
    return fixed, changes


def verify_prices(sizes, logging_order, rows, orders, batch=64):
    """Price verified Record logs for up to eight tasks, using only integers.

    Rows are (paid, thresholds_after, challenger_depths, failed_task_or_None)
    from any number of trajectories logged with one order. Arrays use task
    indices. Each initial bill is already included in the first offer.
    Named orders receive [lower, upper, possible_first_failure_changes].
    """
    sizes = _sequence(sizes)
    n = len(sizes)
    if not 1 <= n <= 8 or any(type(x) is not int or x < 1 for x in sizes):
        raise ValueError("expected one to eight positive task sizes")
    if type(batch) is not int or not 1 <= batch <= 64:
        raise ValueError("expected a batch in 1..64")
    logging_order = _permutation(logging_order, n)
    if not isinstance(orders, Mapping) or any(type(key) is not str for key in orders):
        raise ValueError("expected named task orders")
    named = {name: _permutation(order, n) for name, order in orders.items()}

    # When f is the logged failure, the worst bill on t is incurred exactly
    # when t precedes f, or t == f. Mark every t that could itself fail.
    visits = [[0] * n for _ in sizes]
    forbidden = [0] * n
    rejections = []
    constant = 0

    def rounded(t, count):
        return min(sizes[t], ((count + batch - 1) // batch) * batch)

    for entry in _sequence(rows):
        paid, thresholds, depths, failed = _sequence(entry)
        q, depths = _sequence(thresholds), _sequence(depths)
        if len(q) != n or len(depths) != n:
            raise ValueError("wrong number of tasks")
        for size, hurdle, depth in zip(sizes, q, depths, strict=True):
            if type(hurdle) is not int or not 0 <= hurdle <= size:
                raise ValueError("invalid threshold")
            if type(depth) is not int or not 0 <= depth <= size or (depth < size and depth % batch):
                raise ValueError("invalid batch depth")
        if type(paid) is not int or paid < sum(depths):
            raise ValueError("invalid offer bill")
        if failed is None:
            constant += paid
            continue
        if type(failed) is not int or not 0 <= failed < n:
            raise ValueError("invalid failure index")
        constant += paid - sum(depths)
        through, stop = list(depths), [0] * n
        hidden = False
        for t in logging_order:
            if hidden:
                if depths[t]:
                    raise ValueError("paid depth after logged failure")
                if q[t]:
                    forbidden[failed] |= 1 << t
                    visits[failed][t] += sizes[t]
                    through[t] = rounded(t, q[t])
                    stop[t] = rounded(t, sizes[t] - q[t] + 1)
            else:
                if t == failed:
                    if not q[t] or depths[t] < sizes[t] - q[t] + 1:
                        raise ValueError("insufficient evidence for logged failure")
                    hidden = True
                elif depths[t] < q[t] or (q[t] == 0 and depths[t]):
                    raise ValueError("inconsistent depth on known pass")
                visits[failed][t] += depths[t]
        rejections.append((failed, through, stop))

    # Table lookups only accelerate summation. Every order is still visited.
    subtotal = [
        [costs[f] + sum(costs[j] for j in range(n) if mask & (1 << j)) for mask in range(1 << n)]
        for f, costs in enumerate(visits)
    ]

    def upper(order):
        total, seen, preserves = constant, 0, True
        for t in order:
            total += subtotal[t][seen]
            if forbidden[t] & seen:
                preserves = False
            seen |= 1 << t
        return total, preserves

    best = kept = None
    tied = preserving = 0
    for order in permutations(range(n)):
        cost, safe = upper(order)
        if best is None or cost < best:
            best, robust, tied = cost, list(order), 1
        elif cost == best:
            tied += 1
        if safe:
            preserving += 1
            if kept is None or cost < kept:
                kept, preserve = cost, list(order)

    prices = {}
    for name, order in named.items():
        low, changes = _lower(rejections, order, constant)
        high, safe = upper(order)
        if low > high or safe != (changes == 0):
            raise ArithmeticError("inconsistent cost or change bounds")
        prices[name] = [low, high, changes]
    return dict(
        robust=robust,
        preserve=preserve,
        best=best,
        kept=kept,
        tied=tied,
        preserving=preserving,
        prices=prices,
    )
