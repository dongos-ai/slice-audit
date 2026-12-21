"""Deterministic release decisions against every previously accepted checkpoint."""

from dataclasses import dataclass
from itertools import accumulate

import numpy as np

from .difference import _check_request, _integer, _sequence


@dataclass(frozen=True, slots=True)
class PeakOffer:
    challenger: str
    decision: str
    next_incumbent: str
    failed_task: int | None
    paid: int
    depths: tuple[tuple[int, ...], ...]


@dataclass(slots=True)
class _Prefix:
    """A prefix is fully summarized by its successes and unqueried count."""

    model: str
    size: int
    low: int = 0
    depth: int = 0

    @property
    def high(self):
        return self.low + self.size - self.depth

    def advance(self, offset, batch, score):
        width = min(batch, self.size - self.depth)
        if width <= 0:
            raise ArithmeticError("cannot refine a complete prefix")
        start = offset + self.depth
        requested = np.arange(start, start + width, dtype=np.int64)
        ids = np.frombuffer(requested.tobytes(), dtype=np.int64)
        bits = score(self.model, ids)
        _check_request(ids, width)
        if (
            not isinstance(bits, np.ndarray)
            or bits.dtype.kind != "b"
            or bits.shape != (width,)
            or np.ma.is_masked(bits)
        ):
            raise ValueError("expected complete Boolean answers from the scorer")
        self.low += int(np.count_nonzero(np.asarray(bits)))
        self.depth += width

    def finish(self, offset, batch, score):
        while self.depth < self.size:
            self.advance(offset, batch, score)


def _clear(candidate, accepted, policy, offset, batch, score):
    """Decide one task. Only the lazy policy can have an uncertain prior peak."""
    tolerance = 3 * candidate.size // 100
    if policy in ("complete", "eager"):
        threshold = max(row.low for row in accepted) - tolerance
        while candidate.depth < candidate.size:
            if policy == "eager" and candidate.high < threshold:
                return False
            candidate.advance(offset, batch, score)
        return candidate.low >= threshold

    while True:
        lower = max(row.low for row in accepted) - tolerance
        upper = max(row.high for row in accepted) - tolerance
        if candidate.low >= upper:
            return True
        if candidate.high < lower:
            return False
        if candidate.low < lower and candidate.high >= upper:
            # No feasible value of the peak permits a decision at this prefix.
            candidate.advance(offset, batch, score)
        else:
            # If lower == upper an unresolved candidate always took the branch
            # above. Otherwise a maximizing upper endpoint must be unfinished.
            # Accepted rows retain model order, so the first maximizer wins.
            leader = next(
                (row for row in accepted if row.high == upper + tolerance and row.depth < row.size),
                None,
            )
            if leader is None:
                raise ArithmeticError("unresolved task lacks a refinable peak")
            leader.advance(offset, batch, score)


def _establish(cell, threshold, offset, batch, score):
    """Determine the new clipped pass threshold before retiring this model."""
    drop = 3 * cell.size // 100
    # threshold + drop is the larger of the prior record and the tolerance.
    # Below that ceiling, even an all-correct suffix cannot raise the hurdle.
    # Above it, an unfinished suffix can still change the next pass threshold.
    while cell.depth < cell.size and cell.high > threshold + drop:
        cell.advance(offset, batch, score)
    return max(threshold, cell.low - drop)


def audit_peaks(
    sizes, initial, offers, choose, score, *, policy="lazy", task_order=None, batch=64
):
    """Ship iff every correct count is within floor(3*N/100) of its accepted peak.

    choose(incumbent, decisions) returns a new distinct model name. The current
    incumbent is the latest promotion. The peak is task-specific and covers
    *all* accepted models, starting with initial. score(name, ids) returns fixed
    Boolean correctness in the order of the supplied global int64 item IDs.
    Each call reads a new contiguous prefix segment on one task. Scoring
    failures abort. A lazy scorer must keep older accepted models available.

    Visit tasks by increasing size then index unless given a permutation.
    Complete scores every model fully. Eager can stop at the first failure.
    Commit can pause cleared tasks, finishing them only upon promotion. Lazy
    can defer even accepted prefixes, refining their count bounds on demand.
    Record never returns to an older model. On each promotion it establishes
    the exact next minimum passing count, clipped at zero, on every task.
    Terminal does the same except on the last scheduled offer, where it
    stops at the verdict. That last receipt need not support a continuation.
    Decisions are exact for any completion of the unscored answers.

    Each record charges newly scored model-item pairs, including any initial
    work on the first offer. Depths are cumulative, in model introduction
    order (initial first, rejected models included) and original task order.
    """
    sizes = tuple(_integer(n, 1, "invalid task size") for n in _sequence(sizes, "sizes"))
    offers = _integer(offers, 1, "invalid offer count")
    batch = _integer(batch, 1, "invalid batch")
    if not sizes or sum(sizes) > np.iinfo(np.int64).max or batch > 64:
        raise ValueError("invalid suite or batch larger than 64")
    if not isinstance(initial, str) or not initial.strip():
        raise ValueError("invalid initial model identity")
    if not callable(choose) or not callable(score):
        raise ValueError("expected choice and scoring callbacks")
    if not isinstance(policy, str) or policy not in (
        "complete", "eager", "commit", "lazy", "record", "terminal"
    ):
        raise ValueError("unknown peak policy")
    tasks = range(len(sizes))
    if task_order is None:
        order = tuple(sorted(tasks, key=sizes.__getitem__))
    else:
        order = tuple(
            _integer(i, 0, "invalid task index") for i in _sequence(task_order, "task order")
        )
        if sorted(order) != list(tasks):
            raise ValueError("expected a task permutation")
    offsets = tuple(accumulate(sizes, initial=0))
    thresholds = [0] * len(sizes) if policy in ("record", "terminal") else None

    def finish(model):
        for g in order:
            if thresholds is None:
                model[g].finish(offsets[g], batch, score)
            else:
                thresholds[g] = _establish(model[g], thresholds[g], offsets[g], batch, score)

    models = [tuple(_Prefix(initial, n) for n in sizes)]
    accepted = [models[0]]
    names = {initial}
    incumbent = initial
    history = []
    total = 0
    for i in range(offers):
        key = choose(incumbent, tuple(row.decision for row in history))
        if not isinstance(key, str) or not key.strip() or key in names:
            raise ValueError("each offer requires a new, distinct model identity")
        names.add(key)
        if i == 0 and policy != "lazy":
            finish(models[0])
        candidate = tuple(_Prefix(key, n) for n in sizes)
        models.append(candidate)
        failed = None
        for g in order:
            if thresholds is None:
                prior = [model[g] for model in accepted]
                passed = _clear(candidate[g], prior, policy, offsets[g], batch, score)
            else:
                cell = candidate[g]
                while cell.low < thresholds[g] <= cell.high:
                    cell.advance(offsets[g], batch, score)
                passed = cell.low >= thresholds[g]
            if not passed:
                if failed is None:
                    failed = g
                if policy != "complete":
                    break
        if failed is None:
            if policy in ("commit", "record") or (policy == "terminal" and i + 1 < offers):
                finish(candidate)
            accepted.append(candidate)
            incumbent = key
        depths = tuple(tuple(cell.depth for cell in model) for model in models)
        paid = sum(map(sum, depths))
        decision = "ship" if failed is None else "block"
        history.append(PeakOffer(key, decision, incumbent, failed, paid - total, depths))
        total = paid
    return tuple(history)
