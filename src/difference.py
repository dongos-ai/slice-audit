"""Audit net task losses when both the reference and candidate must be queried.

Every paid question returns two correctness bits. The signed difference is
reference_correct - candidate_correct. All tests and thresholds use integers.
"""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from operator import index
from secrets import randbelow

import numpy as np


SCALE = 1 << 40


@dataclass(frozen=True)
class PairResult:
    """A call counts a paired question. Each call scores two model outputs."""

    outcome: str
    group: int
    rounds: int
    depths: tuple[int, ...]
    calls: int
    reason: str


def bet_fraction(n, t, m, h, boundary):
    """Return the batch's predictable stake in units of 1/256.

    m is the signed sum and h counts nonzero differences among the first t
    draws. Both precede the batch. Clear and block use opposite signs.
    """
    n, t, m, h, boundary = map(index, (n, t, m, h, boundary))
    if not abs(m) <= h <= t < n:
        raise ValueError("invalid pre-batch counts")
    remaining = n - t
    need = boundary - m
    total = t + 32
    # Write u - v as delta / (remaining * total). Clear both denominators
    # before dividing so that ties at exact multiples of 1/256 stay exact.
    delta = need * total - m * remaining
    numerator = 256 * delta * (remaining - need) * total
    if numerator <= 0:
        return 0
    variance = (h + 4) * total - m * m
    denominator = variance * remaining * remaining + delta * delta
    return min(230, numerator // denominator)


def wealth_after(wealth, remaining, need, fraction, values, sign):
    """Apply the same stake to successive raw differences in one batch.

    At entry remaining is N-t and need is B-m for the signed history. The
    formula below uses gap = remaining - need and shortfall = 1 - sign*D.
    Then need - remaining*sign*D = remaining*shortfall - gap. Python's //
    rounds down even when the change in wealth is negative.
    """
    wealth, remaining, need, fraction, sign = map(index, (wealth, remaining, need, fraction, sign))
    if wealth < 0 or remaining < 0 or not 0 <= fraction <= 230 or sign not in (-1, 1):
        raise ValueError("invalid wealth state")
    if not fraction or not wealth:
        return wealth
    gap = remaining - need
    for value in values:
        # These no-bet regions cannot return to the betting region. At L=R
        # the next observation either preserves equality or refutes the null.
        if gap <= 0 or gap > 2 * remaining:
            break
        shortfall = 1 - sign * index(value)
        if not 0 <= shortfall <= 2:
            raise ValueError("expected a difference of -1, 0 or 1")
        wealth += wealth * fraction * (remaining * shortfall - gap) // (256 * gap)
        gap -= shortfall
        remaining -= 1
    return wealth


@dataclass(slots=True)
class _Task:
    order: np.ndarray
    k: int
    depth: int = 0
    loss: int = 0
    changes: int = 0
    clear: int = SCALE
    block: int = SCALE

    def stakes(self):
        n = len(self.order)
        return (
            bet_fraction(n, self.depth, self.loss, self.changes, self.k),
            bet_fraction(n, self.depth, -self.loss, self.changes, 1 - self.k),
        )

    def consume(self, values, stakes, clear_limit, block_limit):
        """Commit a paid batch. Test for crossing only at its end."""
        remaining = len(self.order) - self.depth
        old_loss = self.loss
        self.depth += len(values)
        self.loss += sum(values)
        self.changes += len(values) - values.count(0)
        unseen = remaining - len(values)
        # A deterministic decision retires this task regardless of the stakes.
        if self.loss - unseen >= self.k:
            return "block", "count"
        if self.loss + unseen < self.k:
            return "ship", "count"

        self.clear = wealth_after(self.clear, remaining, self.k - old_loss, stakes[0], values, 1)
        self.block = wealth_after(
            self.block, remaining, 1 - self.k + old_loss, stakes[1], values, -1
        )
        if self.block >= block_limit:
            return "block", "wealth"
        if self.clear >= clear_limit:
            return "ship", "wealth"
        return None, None


def _integer(value, minimum, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(label)
    try:
        number = index(value)
    except TypeError as exc:
        raise ValueError(label) from exc
    if number < minimum:
        raise ValueError(label)
    return number


def _sequence(values, name):
    """Freeze ordered configuration before any draws or callbacks."""
    if isinstance(values, (Mapping, Set, str)) or np.ma.is_masked(values):
        raise ValueError(f"expected an ordered, complete sequence of {name}")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError(f"expected a sequence of {name}") from exc


def _check_request(ids, width):
    # Read-only bytes protect contents but NumPy still allows changes to
    # array metadata. Check the original width, even if the reply seems aligned.
    if ids.dtype != np.int64 or ids.shape != (width,) or ids.strides != (ids.itemsize,):
        raise ValueError("the scorer changed the request")


def _private_orders(sizes):
    """One Fisher-Yates permutation per task from independent bounded draws.

    Each swap has exactly j+1 equiprobable partners under the ideal random
    bit model. Only the auditor receives these arrays. The callback sees
    the IDs it must score.
    """
    out = []
    offset = 0
    for size in sizes:
        order = list(range(offset, offset + size))
        for j in range(size - 1, 0, -1):
            k = randbelow(j + 1)
            order[j], order[k] = order[k], order[j]
        out.append(np.array(order, dtype=np.int64))
        offset += size
    return tuple(out)


def audit_pair(sizes, ask, seed=None, *, den, batch=64, pct=3):
    """Compare two fixed models with one uniform order per task.

    ask(ids) returns a Boolean array of shape (2, len(ids)). True means
    correct, with the reference in row 0 and the candidate in row 1. IDs
    index the tasks concatenated in input order. Failures propagate without
    retries. Leave seed unset for private uniform permutations. An explicit
    seed selects the deterministic NumPy stream for archive replay only.

    A task blocks when its net loss exceeds floor(pct*N/100). The per-audit
    error budget is 1/den in each direction. All active tasks pay for their
    entire batch, even when another task blocks in the same round.
    """
    return _paired(sizes, ask, seed, None, den=den, batch=batch, pct=pct)


def _paired(sizes, ask, seed, orders, *, den, batch=64, pct=3):
    """Internal handoff for a trusted auditor reusing private orders."""
    if seed is not None:
        seed = _integer(seed, 0, "seed")
    den = _integer(den, 2, "denominator")
    batch = _integer(batch, 1, "batch")
    pct = _integer(pct, 0, "percentage")
    if pct >= 100 or not callable(ask):
        raise ValueError("expected a percentage below 100 and a scoring callback")
    sizes = tuple(_integer(n, 1, "task size") for n in _sequence(sizes, "task sizes"))
    if not sizes or sum(sizes) > np.iinfo(np.int64).max:
        raise ValueError("require a nonempty panel with int64 indices")

    if seed is None:
        if orders is None:
            orders = _private_orders(sizes)
        tasks = [_Task(order, pct * n // 100 + 1) for n, order in zip(sizes, orders, strict=True)]
    else:
        tasks = []
        offset = 0
        for g, n in enumerate(sizes):
            order = np.random.default_rng([seed, g]).permutation(n).astype(np.int64, copy=False)
            order += offset
            offset += n
            tasks.append(_Task(order, pct * n // 100 + 1))

    clear_limit = den * SCALE
    block_limit = len(tasks) * clear_limit
    active = list(range(len(tasks)))
    all_count = True
    rounds = 0

    def result(outcome, group, reason):
        depths = tuple(task.depth for task in tasks)
        return PairResult(outcome, group, rounds, depths, sum(depths), reason)

    while active:
        rounds += 1
        orders, stakes = [], []
        for g in active:
            task = tasks[g]
            orders.append(task.order[task.depth : task.depth + batch])
            stakes.append(task.stakes())
        # A bytes-backed snapshot cannot be made writeable by the callback.
        ids = np.frombuffer(np.concatenate(orders).tobytes(), dtype=np.int64)
        width = len(ids)
        reply = ask(ids)
        _check_request(ids, width)
        if (
            not isinstance(reply, np.ndarray)
            or reply.dtype.kind != "b"
            or reply.shape != (2, width)
            or np.ma.is_masked(reply)
        ):
            raise ValueError("expected two complete Boolean correctness rows")
        hits = np.asarray(reply)
        differences = np.subtract(hits[0], hits[1], dtype=np.int8).tolist()
        pending, blocker = [], None
        start = 0
        for g, order, fractions in zip(active, orders, stakes, strict=True):
            end = start + len(order)
            outcome, reason = tasks[g].consume(
                differences[start:end], fractions, clear_limit, block_limit
            )
            start = end
            if outcome is None:
                pending.append(g)
            elif outcome == "block":
                if blocker is None:
                    blocker = (g, reason)
            elif reason == "wealth":
                all_count = False
        if blocker is not None:
            return result("block", *blocker)
        active = pending
    return result("ship", -1, "count" if all_count else "wealth")
