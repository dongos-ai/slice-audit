"""Minimum additional Record answers needed to price every fixed task order."""

from dataclasses import dataclass
from itertools import accumulate

from .censored_order import _initial_charge, _permutation, _round, _vector
from .difference import _integer
from .peak import _Prefix
from .record_session import RecordOffer, _name
from .task_order import MAX_TASKS


@dataclass(frozen=True, slots=True)
class Acquisition:
    """Extra purchases and a compact representation of one offer's original costs.

    cells counts skipped tasks with a positive hurdle. best, worst and actual
    count additional answers. fixed covers initialization and approvals.
    depths gives variable costs if visited, zero for all tasks on approval.
    Bit t of failed marks a failing task. Unknown fields are None in a dry run.
    """

    cells: int
    best: int
    worst: int
    actual: int | None
    fixed: int
    depths: tuple[int, ...] | None
    failed: int | None

    def price(self, order):
        """Return the original Record bill in this order, excluding acquisition."""
        if self.depths is None or self.failed is None:
            raise ValueError("score the skipped tasks before pricing all orders")
        paid = self.fixed
        for t in _permutation(order, len(self.depths)):
            paid += self.depths[t]
            if self.failed & (1 << t):
                break
        return paid


def _check(sizes, order, batch, offer, q):
    """Check one row. Identity and threshold continuity require a trusted history."""
    if not isinstance(offer, RecordOffer):
        raise ValueError("expected a RecordOffer")
    name, incumbent = _name(offer.challenger), _name(offer.next_incumbent)
    if type(offer.decision) is not str or offer.decision not in ("ship", "block"):
        raise ValueError("invalid verdict")
    ship = offer.decision == "ship"
    if ship != (name == incumbent) or ship != (offer.failed_task is None):
        raise ValueError("inconsistent verdict, first failure or promotion")
    depths = _vector(offer.depths, "depths")
    if len(q) != len(sizes) or len(depths) != len(sizes):
        raise ValueError("expected one depth and threshold per task")
    paid = _integer(offer.paid, 1, "invalid payment")
    initial = paid - sum(depths)
    for n, d, h in zip(sizes, depths, q, strict=True):
        limit = n - 3 * n // 100
        if h > limit or d > n or (d < n and d % batch) or (ship and d < limit):
            raise ValueError("invalid hurdle, batch boundary or promotion cleanup")
    if initial:
        clipped = [h == 0 or (ship and d == n) for n, d, h in zip(sizes, depths, q, strict=True)]
        _initial_charge(sizes, batch, initial, clipped)
    if ship:
        return paid, (0,) * len(sizes), 0, ()

    f = _integer(offer.failed_task, 0, "invalid first failure")
    if f >= len(sizes) or depths[f] < sizes[f] - q[f] + 1:
        raise ValueError("insufficient evidence for failure")
    index = order.index(f)
    for t in order[:index]:
        if depths[t] < q[t] or (q[t] == 0 and depths[t]):
            raise ValueError("invalid depth before failure")
    skipped = order[index + 1 :]
    if any(depths[t] for t in skipped):
        raise ValueError("paid depth after failure")
    return initial, depths, 1 << f, tuple(t for t in skipped if q[t])


def acquire(sizes, logging_order, offer, thresholds, score=None, *, batch=64):
    """Price or buy the least extra evidence for all fixed-order Record bills.

    Pass a RecordOffer and session.thresholds immediately AFTER that offer,
    including on the first one. A rejection leaves the hurdles unchanged.
    Approvals include cleanup and never require more work. Supply the same
    suite, item order, logging permutation and whole-batch size as the log.
    The caller vouches for the history and keeps proposals and answers fixed.

    With no score, report sharp extra-answer bounds without buying anything.
    With score(model, ids), request only skipped, positive-hurdle cells, in
    contiguous Record batches. Return fixed Boolean correctness in ID order.
    As with RecordSession, the caller accounts for any failed requests.
    Sum actual across rows for acquisition and price(order) for replay.

    This optimum assumes no constraints or free information linking unseen
    bits. Even to recover pooled totals, an unresolved prefix can be extended
    to q-1 hits and n-q misses, then either final bit. Both depths are n.
    Put that task first, followed by its logged failure. The two bills differ
    by the positive depth of that failure, with all other rows unchanged.
    Learning one chosen price or only the cheapest order could require less.
    """
    sizes = _vector(sizes, "sizes")
    batch = _integer(batch, 1, "invalid batch")
    if not 1 <= len(sizes) <= MAX_TASKS or min(sizes) < 1 or sum(sizes) >= 2**63 or batch > 64:
        raise ValueError("expected 1 to 16 positive sizes, int64 IDs and batch 1 to 64")
    order = _permutation(logging_order, len(sizes))
    q = _vector(thresholds, "thresholds")
    fixed, known, failed, tasks = _check(sizes, order, batch, offer, q)
    if score is not None and not callable(score):
        raise ValueError("expected a callable scorer")
    best = sum(_round(sizes[t], min(q[t], sizes[t] - q[t] + 1), batch) for t in tasks)
    worst = sum(sizes[t] for t in tasks)
    if tasks and score is None:
        return Acquisition(len(tasks), best, worst, None, fixed, None, None)

    offsets = tuple(accumulate(sizes, initial=0))
    depths = list(known)
    actual = 0
    for t in tasks:
        cell = _Prefix(offer.challenger, sizes[t])
        while cell.low < q[t] <= cell.high:
            cell.advance(offsets[t], batch, score)
        depths[t] = cell.depth
        actual += cell.depth
        if cell.low < q[t]:
            failed |= 1 << t
    return Acquisition(len(tasks), best, worst, actual, fixed, tuple(depths), failed)
