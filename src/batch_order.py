"""Learn a fixed Record order, reconsidering the leader after each paid batch."""

from dataclasses import dataclass
from functools import partial
from heapq import heapify, heappop, heappush
from itertools import accumulate, permutations

import numpy as np

from .censored_order import _permutation, _round, _vector
from .difference import _integer
from .learn_order import _read
from .peak import _Prefix


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Historical optimum, additional answers bought and number of paid batches."""

    order: tuple[int, ...]
    total: int
    extra: int
    rounds: int


@dataclass(frozen=True, slots=True)
class _Choice:
    row: int
    task: int
    gap: int
    remaining: int

    def __lt__(self, other):
        # A min-heap with the largest exact ratio first. Use Python integers.
        left = self.gap * other.remaining
        right = other.gap * self.remaining
        if left != right:
            return left > right
        if self.gap != other.gap:
            return self.gap > other.gap
        return self.row < other.row


def _candidate(index, row, order, sizes, pending):
    """Find the first unknown reached and the full price range of this row."""
    if not row.hidden:
        return None
    first = None
    low = high = 0
    for t in reversed(order):
        bit = 1 << t
        depth = int(row.depth[t])
        if row.failed & bit:
            first = None
            low = high = depth
        elif row.hidden & bit:
            first = t
            low = min(int(row.stop[t]), depth + low)
            high += sizes[t]  # Any unresolved prefix can still pass on its last item.
        else:
            low += depth
            high += depth
    if first is None:
        return None
    cell = pending.get((index, first))
    remaining = sizes[first] - (cell.depth if cell is not None else 0)
    return _Choice(index, first, high - low, remaining)


def _extend(row, t, cell, score, offset, batch, suite):
    """Buy one whole batch. Return the new pass cost and suffix cost cap."""
    cell.advance(offset, batch, partial(score, row.run))
    q = row.hurdles[t]
    if cell.low < q <= cell.high:
        # To pass as early as possible, buy hits after the observed misses.
        # To fail as early as possible, buy misses after the observed hits.
        misses = cell.depth - cell.low
        passing = _round(cell.size, q + misses, batch)
        failing = _round(cell.size, cell.size - q + 1 + cell.low, batch)
        return passing, failing
    row.hidden &= ~(1 << t)
    if cell.low < q:
        row.failed |= 1 << t
        return cell.depth, cell.depth
    return cell.depth, suite


def learn_batches(
    sizes, logging_order, histories, score, *, batch=64, priority="width", reconsider="batch"
):
    """Certify the lexicographically first cheapest historical Record order.

    As in learn_order, provide one to eight tasks and complete histories of
    (RecordOffer, post-offer thresholds) pairs under a common logging order,
    suite and batch size. Use fixed proposals and trusted logs. The callback
    score(run_index, challenger, ids) returns fixed Boolean NumPy answers
    in request order. Runs start at zero. Account for failed calls separately.

    Each round takes the order with the smallest possible pooled bill.
    On each rejection, consider only its first unresolved task before a
    known failure. Prefer the widest row price interval per unread answer
    on that task, then the wider interval, then the earlier row. Extend
    just one prefix by one batch, retaining it across changes of leader.

    When the leader encounters no uncertainty its lower bound is attained.
    Earlier orders have strictly higher bounds. The acquisition priority is
    a heuristic. Only the historical order and its bill are optimized.

    Two controls isolate the effects of prioritization and review frequency.
    priority="chronological" visits the earliest eligible rejection first.
    reconsider="vote" finishes the selected task before re-ranking.
    """
    sizes = _vector(sizes, "sizes")
    if type(priority) is not str or priority not in ("width", "chronological"):
        raise ValueError("unknown purchase priority")
    if type(reconsider) is not str or reconsider not in ("batch", "vote"):
        raise ValueError("unknown reconsideration interval")
    if not 1 <= len(sizes) <= 8 or min(sizes) < 1 or sum(sizes) >= 2**63:
        raise ValueError("expected 1 to 8 positive task sizes and int64 item IDs")
    logging = _permutation(logging_order, len(sizes))
    batch = _integer(batch, 1, "invalid batch")
    if batch > 64 or not callable(score):
        raise ValueError("expected batch 1 to 64 and a callable scorer")
    fixed, rows = _read(sizes, logging, histories, batch)
    offsets = tuple(accumulate(sizes, initial=0))
    columns = np.array(list(permutations(range(len(sizes)))), dtype=np.intp).T.copy()
    lower = np.full(columns.shape[1], fixed, dtype=np.int64)
    for row in rows:
        lower += row.lower(columns)

    pending = {}

    def candidate(i, row, order):
        item = _candidate(i, row, order, sizes, pending)
        if priority == "chronological" and item is not None:
            return _Choice(i, item.task, 0, 1)
        return item

    extra = rounds = 0
    leader = cached = None
    while True:
        best = int(lower.argmin())
        if best != leader:
            leader = best
            order = tuple(map(int, columns[:, leader]))
            queue = []
            for i, row in enumerate(rows):
                item = candidate(i, row, order)
                if item is not None:
                    queue.append(item)
            heapify(queue)
        if not queue:
            return BatchResult(order, int(lower[leader]), extra, rounds)

        pick = heappop(queue)
        i, t = pick.row, pick.task
        row = rows[i]
        if (i, t) not in pending:
            pending[i, t] = _Prefix(row.model, sizes[t])
        cell = pending[i, t]
        before = cell.depth
        while True:
            depth, stop = _extend(row, t, cell, score, offsets[t], batch, offsets[-1])
            rounds += 1
            if reconsider == "batch" or not row.hidden & (1 << t):
                break
        extra += cell.depth - before
        if not row.hidden & (1 << t):
            del pending[i, t]

        # Keep one cached row vector for consecutive purchases. No
        # rows-by-permutations matrix is needed, even across many histories.
        if depth != row.depth[t] or stop != row.stop[t]:
            if cached != i:
                previous = row.lower(columns)
            lower -= previous
            row.depth[t], row.stop[t] = depth, stop
            previous = row.lower(columns)
            lower += previous
            cached = i
        item = candidate(i, row, order)
        if item is not None:
            heappush(queue, item)
