"""Fit one fixed task permutation from complete historical Record trajectories."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate, pairwise

import numpy as np

from .coverage import _sequence
from .difference import _integer


MAX_TASKS = 16  # At most 65,536 subsets in the exact search.


@dataclass(frozen=True, slots=True)
class OrderPlan:
    """Training totals in paid answers, pooled across all supplied trajectories."""

    order: tuple[int, ...]
    greedy: tuple[int, ...]
    total: int
    greedy_total: int
    base: int
    trajectories: int
    offers: int


def _cell(bits, hurdle, batch):
    """Return failure, vote depth, approval depth and next clipped hurdle."""
    n = len(bits)
    drop = 3 * n // 100

    def depth(positions, needed):
        if not needed:
            return 0
        return min(n, (1 + int(positions[needed - 1]) // batch) * batch)

    hits = np.flatnonzero(bits)
    count = len(hits)
    if count < hurdle:
        # Even a perfect suffix cannot clear after this many misses.
        stop = depth(np.flatnonzero(~bits), n - hurdle + 1)
        return True, stop, 0, hurdle
    stop = depth(hits, hurdle)
    ceiling = hurdle + drop
    # A new record needs the exact score. Otherwise we can retire the model
    # once even its best completion would leave the next hurdle unchanged.
    finish = n if count > ceiling else depth(np.flatnonzero(~bits), n - ceiling)
    return False, stop, max(stop, finish), max(hurdle, count - drop)


def _orders(failures, grouped):
    """Price all remaining-task sets and recover the first minimizing order."""
    tasks = range(len(failures))
    if not grouped:
        return tuple(tasks), tuple(tasks), 0, 0
    end = 1 << len(tasks)
    prices = [[0] * len(tasks) for _ in range(end)]
    for mask, row in grouped.items():
        prices[mask] = row.copy()
    # A rejection still needs attention with tasks R left iff all its
    # failing tasks are in R. Sum the bills of every such subset of R.
    for t in tasks:
        bit = 1 << t
        for mask in range(end):
            if mask & bit:
                dst, src = prices[mask], prices[mask ^ bit]
                for i in tasks:
                    dst[i] += src[i]

    total = [0] * end
    first = [0] * end
    for mask in range(1, end):
        # Each child already chooses its least lexicographic optimum.
        total[mask], first[mask] = min(
            (prices[mask][i] + total[mask ^ (1 << i)], i)
            for i in tasks if mask & (1 << i)
        )
    order = []
    remaining = end - 1
    while remaining:
        i = first[remaining]
        order.append(i)
        remaining ^= 1 << i

    # Use every rejection for each denominator, even when the task passed.
    # Zero-cost tasks cannot fail. Never re-fit the ratio during the scan.
    costs = prices[-1]
    ratios = [Fraction(failures[i], costs[i]) if costs[i] else Fraction(0) for i in tasks]
    greedy = tuple(sorted(tasks, key=lambda i: (-ratios[i], i)))
    remaining = end - 1
    bill = 0
    for i in greedy:
        bill += prices[remaining][i]
        remaining ^= 1 << i
    return tuple(order), greedy, total[-1], bill


def fit_order(sizes, trajectories, *, batch=64):
    """Minimize pooled Record purchases on a fixed training panel.

    Supply 1 to 16 positive task sizes, batch 1 to 64, and a nonempty
    iterable of complete Boolean NumPy matrices. Each matrix has shape
    (models, sum(sizes)) in introduction and task-local item order. True
    means correct. Row zero is initially accepted. At least one offer must
    follow in each trajectory. Peaks reset between matrices.

    The objective gives each model-item pair unit price. Base includes
    initialization and every promotion's full Record cleanup. The greedy
    comparison sorts once by failures per answer over rejected offers.
    Equal costs between optimal orders and equal greedy ratios use increasing
    task indices. A zero-cost task gets ratio zero.

    Train on historical data only. Freeze plan.order before evaluating new
    offers with audit_peaks(..., policy="record", task_order=plan.order)
    using the same sizes, item order and batch. A new order may change the
    reported first failure. No out-of-sample saving is guaranteed.
    """
    sizes = tuple(_integer(n, 1, "invalid task size") for n in _sequence(sizes, "sizes"))
    batch = _integer(batch, 1, "invalid batch")
    if not 1 <= len(sizes) <= MAX_TASKS or sum(sizes) > np.iinfo(np.int64).max or batch > 64:
        raise ValueError("expected 1 to 16 tasks, int64 item IDs and a batch of at most 64")
    try:
        stream = iter(trajectories)
    except TypeError as exc:
        raise ValueError("expected an iterable of training matrices") from exc
    spans = tuple(pairwise(accumulate(sizes, initial=0)))
    failures = [0] * len(sizes)
    grouped = {}
    base = runs = offers = 0
    for matrix in stream:
        if (
            not isinstance(matrix, np.ndarray)
            or matrix.ndim != 2
            or matrix.shape[0] < 2
            or matrix.shape[1] != sum(sizes)
            or matrix.dtype.kind != "b"
            or np.ma.is_masked(matrix)
        ):
            raise ValueError("expected a complete Boolean training matrix with at least two models")
        runs += 1
        offers += len(matrix) - 1
        hurdles = [0] * len(sizes)
        for row in np.asarray(matrix):
            cells = [
                _cell(row[a:b], hurdles[i], batch) for i, (a, b) in enumerate(spans)
            ]
            mask = sum(1 << i for i, cell in enumerate(cells) if cell[0])
            if not mask:
                base += sum(cell[2] for cell in cells)
                hurdles = [cell[3] for cell in cells]
                continue
            costs = grouped.setdefault(mask, [0] * len(sizes))
            for i, (failed, stop, _, _) in enumerate(cells):
                failures[i] += int(failed)
                costs[i] += stop
    if not runs:
        raise ValueError("expected at least one training trajectory")
    order, greedy, optimum, control = _orders(failures, grouped)
    return OrderPlan(order, greedy, base + optimum, base + control, base, runs, offers)
