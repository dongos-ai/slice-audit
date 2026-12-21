"""Recover a cheapest historical Record order by selectively scoring skipped tasks."""

from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate, permutations

import numpy as np

from .censored_order import CensoredOrder, _permutation, _round, _vector
from .difference import _integer, _sequence
from .peak import _Prefix
from .record_session import RecordOffer


@dataclass(frozen=True, slots=True)
class LearnResult:
    """Historical bill, extra model answers, and the search ledger.

    Each round is (leading order, lower bound before scoring, actual bill,
    new answers bought). The last round can require no new answers.
    """

    order: tuple[int, ...]
    total: int
    extra: int
    rounds: tuple[tuple[tuple[int, ...], int, int, int], ...]


@dataclass(slots=True, eq=False)
class _Rejection:
    run: int
    model: str
    hurdles: tuple[int, ...]
    hidden: int
    failed: int
    depth: np.ndarray
    stop: np.ndarray

    def lower(self, columns):
        """Minimum suffix cost, simultaneously for all permutations.

        For a hidden task choose between failing now and passing into the
        suffix. A known failure caps cost at its own depth. A known pass
        has a nonbinding cap equal to the size of the entire suite.
        """
        cost = np.zeros(columns.shape[1], dtype=np.int64)
        for tasks in columns[::-1]:
            cost += self.depth[tasks]
            np.minimum(cost, self.stop[tasks], out=cost)
        return cost


def _read(sizes, logging, histories, batch):
    """Validate all trajectories before a purchase. Freeze any mutable vectors."""
    suite = sum(sizes)
    fixed = ceiling = 0
    rows = []
    histories = _sequence(histories, "histories")
    if not histories:
        raise ValueError("expected at least one history")
    for run, entries in enumerate(histories):
        check = CensoredOrder(sizes, logging, batch=batch)
        entries = _sequence(entries, "history")
        if not entries:
            raise ValueError("expected at least one offer per history")
        for i, entry in enumerate(entries):
            pair = _sequence(entry, "offer and thresholds")
            if len(pair) != 2 or not isinstance(pair[0], RecordOffer):
                raise ValueError("expected a RecordOffer and its post-offer thresholds")
            offer, q = pair[0], _vector(pair[1], "thresholds")
            depths = _vector(offer.depths, "depths")
            paid = _integer(offer.paid, 1, "invalid payment")
            f = offer.failed_task
            if f is not None:
                f = _integer(f, 0, "invalid failure index")
            check.add(replace(offer, paid=paid, failed_task=f, depths=depths), q)
            initial = paid - sum(depths)
            if (initial > 0) != (i == 0):
                raise ValueError("only the first offer may include initialization")
            ceiling += paid
            if f is None:
                fixed += paid
                continue

            fixed += initial
            depth = np.array(depths, dtype=np.int64)
            stop = np.full(len(sizes), suite, dtype=np.int64)
            stop[f] = depth[f]
            hidden = 0
            for t in logging[logging.index(f) + 1 :]:
                if q[t]:
                    hidden |= 1 << t
                    depth[t] = _round(sizes[t], q[t], batch)
                    stop[t] = _round(sizes[t], sizes[t] - q[t] + 1, batch)
                    ceiling += sizes[t]
            rows.append(_Rejection(run, offer.challenger, q, hidden, 1 << f, depth, stop))
    if ceiling >= 2**63:
        raise ValueError("pooled answer bound exceeds int64")
    return fixed, rows


def learn_order(sizes, logging_order, histories, score, *, batch=64):
    """Find the lexicographically first cheapest fixed order for these Record logs.

    Supply 1 to 8 tasks and complete histories, each a nonempty sequence of
    (RecordOffer, session.thresholds immediately after the offer) pairs.
    Initialization belongs on the first bill of each history. Use one logging
    permutation, task-local item order and whole-batch size across histories.
    The caller vouches for the logs, model identities and fixed proposals.

    score(run_index, challenger, ids) must return a Boolean NumPy vector of
    fixed correctness in global ID order as requested. Run indices start at
    zero. Only skipped cells are queried, each from item zero until decisive.
    The caller accounts for failed requests if scoring raises.

    The first order minimizing the lower bound wins once its actual bill
    meets that bound. Earlier orders have strictly higher lower bounds.
    Otherwise at least one hidden task was resolved permanently. The method
    minimizes the historical bill, with no optimality claim for acquisition
    expense or guarantee on future proposals.
    """
    sizes = _vector(sizes, "sizes")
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

    rounds = []
    extra = 0
    while True:
        leader = int(lower.argmin())
        order = tuple(map(int, columns[:, leader]))
        before = int(lower[leader])
        bill, bought = fixed, 0
        for row in rows:
            changed = False
            for t in order:
                bit = 1 << t
                if row.hidden & bit:
                    if not changed:
                        lower -= row.lower(columns)
                        changed = True
                    cell = _Prefix(row.model, sizes[t])
                    q = row.hurdles[t]
                    ask = partial(score, row.run)
                    while cell.low < q <= cell.high:
                        cell.advance(offsets[t], batch, ask)
                    bought += cell.depth
                    row.depth[t] = cell.depth
                    row.hidden ^= bit
                    if cell.low < q:
                        row.failed |= bit
                        row.stop[t] = cell.depth
                    else:
                        row.stop[t] = offsets[-1]
                bill += int(row.depth[t])
                if row.failed & bit:
                    break
            if changed:
                # Keep only a pooled vector. No offers-by-permutations matrix.
                lower += row.lower(columns)
        if bill != int(lower[leader]) or bill < before:
            raise ArithmeticError("inconsistent order bounds")
        extra += bought
        rounds.append((order, before, bill, bought))
        if bill == before:
            return LearnResult(order, bill, extra, tuple(rounds))
        if not bought:
            raise ArithmeticError("unresolved order without a purchase")
