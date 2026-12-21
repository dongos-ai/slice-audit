"""Fit a fixed task order from Record logs that stop at the first failure.

No answers, randomization or model calls are required. The bounds concern
the supplied offers under alternative task orders, with unit answer costs.
"""

from dataclasses import dataclass

from .difference import _integer, _sequence
from .record_session import RecordOffer, _name
from .task_order import MAX_TASKS


def _vector(values, label):
    return tuple(_integer(x, 0, label) for x in _sequence(values, label))


def _permutation(order, width):
    order = _vector(order, "task order")
    if sorted(order) != list(range(width)):
        raise ValueError("expected a task permutation")
    return order


def _round(n, required, batch):
    return min(n, ((required + batch - 1) // batch) * batch)


def _initial_charge(sizes, batch, charge, can_clip):
    """Can the initial model have cost exactly this much?

    An initial threshold above zero requires all n answers. Otherwise
    Record can save 0, or n modulo batch plus a multiple of batch, up to
    the allowance. Pool these progressions by their smallest possible sum.
    There are at most 1 + tasks * (batch - 1) distinct starting points.
    """
    omitted = sum(sizes) - charge
    if omitted == 0:
        return
    if not 0 < omitted <= sum(3 * n // 100 for n in sizes):
        raise ValueError("invalid initialization charge")
    ends = {0: 0}
    for n, allowed in zip(sizes, can_clip, strict=True):
        maximum = n - _round(n, n - 3 * n // 100, batch)
        if allowed and maximum:
            for low, high in tuple(ends.items()):
                start = low + n % batch
                ends[start] = max(ends.get(start, 0), high + maximum)
    if not any(lo <= omitted <= hi and (omitted - lo) % batch == 0 for lo, hi in ends.items()):
        raise ValueError("initialization charge inconsistent with thresholds and batch")


@dataclass(frozen=True, slots=True)
class _Block:
    failed: int
    depth: tuple[int, ...]  # Observed depth, or cheapest pass on a hidden task.
    hidden_fail: tuple[int, ...]  # Cheapest hidden failure, zero if impossible.


class CensoredOrder:
    """Pool complete Record histories with one suite, task order and batch.

    Add each RecordOffer and the session's thresholds immediately after it,
    including the first offer of each trajectory. The initialization charge
    identifies a new history. Names can repeat across histories. As in Record,
    callers must supply distinct model identities within each one, including
    the initial model whose name can be absent after a first promotion.

    The log is trusted. The checks reject inconsistent structure but cannot
    authenticate answers or establish which logging order was used. Keep the
    sequence of challengers fixed. A chooser reacting to a different reported
    blocker could instead create a different history.
    """

    def __init__(self, sizes, logging_order, *, batch=64):
        sizes = _vector(sizes, "task sizes")
        batch = _integer(batch, 1, "invalid batch")
        if not 1 <= len(sizes) <= MAX_TASKS or min(sizes) < 1 or sum(sizes) >= 2**63 or batch > 64:
            raise ValueError("expected 1 to 16 positive sizes, int64 IDs and batch 1 to 64")
        self._sizes = sizes
        self._order = _permutation(logging_order, len(sizes))
        self._batch = batch
        self._base = 0
        self._blocks = []
        self._upper = [[0] * len(sizes) for _ in sizes]
        self._before = [0] * len(sizes)
        self._incumbent = None
        self._thresholds = None
        self._names = set()

    def _block(self, failed, depths, hurdles):
        if failed >= len(self._sizes):
            raise ValueError("invalid first failed task")
        depth = list(depths)
        hidden_fail = [0] * len(depth)
        reached = True
        for t in self._order:
            n, q = self._sizes[t], hurdles[t]
            if t == failed:
                if depth[t] < n - q + 1:
                    raise ValueError("not enough answers to establish failure")
                reached = False
            elif reached:
                if depth[t] < q or (q == 0 and depth[t]):
                    raise ValueError("invalid depth before first failure")
            elif depth[t]:
                raise ValueError("nonzero depth after first failure")
            elif q:
                depth[t] = _round(n, q, self._batch)
                hidden_fail[t] = _round(n, n - q + 1, self._batch)
        return _Block(failed, tuple(depth), tuple(hidden_fail))

    def add(self, offer, thresholds):
        """Append a completed Record offer and its post-offer clipped thresholds."""
        if not isinstance(offer, RecordOffer):
            raise ValueError("expected a RecordOffer")
        name, next_name = _name(offer.challenger), _name(offer.next_incumbent)
        paid = _integer(offer.paid, 1, "invalid payment")
        if type(offer.decision) is not str or offer.decision not in ("ship", "block"):
            raise ValueError("invalid verdict")
        ship = offer.decision == "ship"
        if ship != (name == next_name) or ship != (offer.failed_task is None):
            raise ValueError("inconsistent verdict, first failure or promotion")
        depths = _vector(offer.depths, "depths")
        hurdles = _vector(thresholds, "thresholds")
        if len(depths) != len(self._sizes) or len(hurdles) != len(depths):
            raise ValueError("expected one depth and threshold per task")
        initial = paid - sum(depths)
        if initial < 0 or (not initial and self._thresholds is None):
            raise ValueError("missing initialization or inconsistent payment")
        if not initial:
            if name in self._names or (not ship and next_name != self._incumbent):
                raise ValueError("repeated challenger or changed incumbent on rejection")
            if not ship and self._thresholds != hurdles:
                raise ValueError("a rejection cannot change thresholds")

        can_clip = []
        for i, (n, d, q) in enumerate(zip(self._sizes, depths, hurdles, strict=True)):
            limit = n - 3 * n // 100
            if q > limit or d > n or (d != n and d % self._batch):
                raise ValueError("invalid threshold or batch boundary")
            if ship:
                # A promotion must fix both the pass and the next threshold.
                # A strict threshold increase requires a full task.
                if d < limit:
                    raise ValueError("incomplete promotion cleanup")
                if not initial:
                    prior = self._thresholds[i]
                    if q < prior or (q > prior and d < n):
                        raise ValueError("impossible promoted threshold")
            can_clip.append(q == 0 or (ship and d == n))
        if initial:
            _initial_charge(self._sizes, self._batch, initial, can_clip)

        if ship:
            self._base += paid
        else:
            failed = _integer(offer.failed_task, 0, "invalid first failed task")
            row = self._block(failed, depths, hurdles)
            self._base += initial
            self._blocks.append(row)
            for t, hidden in enumerate(row.hidden_fail):
                # All hidden tasks can pass at their last item simultaneously.
                self._upper[failed][t] += self._sizes[t] if hidden else depths[t]
                if hidden:
                    self._before[t] |= 1 << failed
        if initial:
            self._names = {next_name}
        self._names.add(name)
        self._incumbent = next_name
        self._thresholds = hurdles

    def price(self, order):
        """Return sharp lower and upper answer bills and possible blocker changes.

        The third entry counts rejected offers whose first failure could
        change. This maximum need not occur on the most expensive completion.
        Unobserved tasks can have any fixed answers independently per offer.
        """
        order = _permutation(order, len(self._sizes))
        if self._thresholds is None:
            raise ValueError("add a RecordOffer first")
        lower = upper = self._base
        changes = 0
        for row in self._blocks:
            prefix = 0
            earliest = None
            for t in order:
                fail = row.hidden_fail[t]
                if fail:
                    stop = prefix + fail
                    earliest = stop if earliest is None else min(earliest, stop)
                prefix += row.depth[t]
                upper += self._sizes[t] if fail else row.depth[t]
                if t == row.failed:
                    break
            lower += prefix if earliest is None else min(prefix, earliest)
            changes += int(earliest is not None)
        return lower, upper, changes

    def fit(self, *, preserve=False):
        """Return the lexicographically first minimum worst-cost fixed order.

        With preserve=True, keep the logged first failure on every possible
        completion. Search time is O(k² 2^k) for k tasks. Neither fitting nor
        the bounds make a prediction about future offers.
        """
        if type(preserve) is not bool:
            raise ValueError("preserve must be Boolean")
        if self._thresholds is None:
            raise ValueError("add a RecordOffer first")
        tasks = range(len(self._sizes))
        if not self._blocks:
            return tuple(tasks)
        end = 1 << len(tasks)
        total, first = [0] * end, [0] * end
        for mask in range(1, end):
            remaining = [i for i in tasks if mask & (1 << i)]
            # With all hidden tasks passing, precisely the rejections whose
            # logged blocker remains in this set still pay for the next task.
            # The precedence constraints follow the logging order, hence no
            # subset can be stuck. Equal prices prefer the smaller task.
            total[mask], first[mask] = min(
                (total[mask ^ (1 << i)] + sum(self._upper[f][i] for f in remaining), i)
                for i in remaining
                if not preserve or not (mask & self._before[i])
            )
        order = []
        mask = end - 1
        while mask:
            task = first[mask]
            order.append(task)
            mask ^= 1 << task
        return tuple(order)
