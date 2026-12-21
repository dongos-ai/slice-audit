"""Resume the deterministic Record policy at completed offer boundaries.

State contains the exact clipped task thresholds and every used model name.
Only load bounded, trusted snapshots. Their checksum detects accidental changes.
It cannot authenticate the scorer, the supplied identities or the latest write.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
import json
from threading import Lock

import numpy as np

from .difference import _integer, _sequence
from .peak import _establish, _Prefix


@dataclass(frozen=True, slots=True)
class RecordOffer:
    """The first bill includes initialization. Depths cover the challenger only."""

    challenger: str
    decision: str
    next_incumbent: str
    failed_task: int | None
    paid: int
    depths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Point:
    incumbent: str
    thresholds: tuple[int, ...] | None
    paid: int
    offers: int


def _name(value):
    if type(value) is not str or not value.strip():
        raise ValueError("expected a nonempty suite or model identity")
    value.encode("utf-8")  # Reject unpaired surrogates before JSON round trips.
    return value


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _restore(state, suite):
    """Validate structural invariants without replaying past model answers."""
    if not isinstance(state, dict) or state.get("suite") != _name(suite):
        raise ValueError("missing or mismatched Record suite")
    models = state["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("missing initial identity")
    seen = dict.fromkeys(_name(model) for model in models)
    incumbent = _name(state["incumbent"])
    if len(seen) != len(models) or incumbent not in seen:
        raise ValueError("invalid Record history")
    session = RecordSession(
        state["sizes"], models[0], suite=suite, task_order=state["task_order"], batch=state["batch"]
    )
    sizes, batch = session.sizes, session.batch
    offers = len(models) - 1
    paid = _integer(state["paid"], 0, "invalid paid count")
    thresholds = state["thresholds"]
    if offers == 0:
        if thresholds is not None or paid:
            raise ValueError("unused session cannot have thresholds or payments")
    else:
        if not isinstance(thresholds, list) or len(thresholds) != len(sizes):
            raise ValueError("expected one Record threshold per task")
        thresholds = tuple(_integer(x, 0, "invalid threshold") for x in thresholds)
        limits = tuple(n - 3 * n // 100 for n in sizes)
        if any(t > cap for t, cap in zip(thresholds, limits, strict=True)):
            raise ValueError("impossible Record threshold")
        # Initialization must reach at least N - tolerance on each task.
        # With zero final thresholds every offer also had to do that cleanup.
        initial = sum(
            min(n, ((cap + batch - 1) // batch) * batch)
            for n, cap in zip(sizes, limits, strict=True)
        )
        minimum = initial + offers * min(batch, min(sizes))
        if not any(thresholds):
            if incumbent != models[-1]:
                raise ValueError("a zero threshold cannot reject")
            minimum = (offers + 1) * initial
        if not minimum <= paid <= (offers + 1) * sum(sizes):
            raise ValueError("impossible Record payment")
    session._models = seen
    session._point = _Point(incumbent, thresholds, paid, offers)
    return session


class RecordSession:
    """Audit one challenger at a time, retaining no old models or predictions.

    Bind suite to the exact ordered questions, labels and scoring procedure.
    score(model, ids) returns a fixed Boolean correctness vector in request order.
    The initial model is scored on the first offer. Errors propagate and leave
    committed state unchanged. The caller accounts for all failed requests.
    Persist each successful transition before acting on its verdict.
    """

    def __init__(self, sizes, initial, *, suite, task_order=None, batch=64):
        self._suite = _name(suite)
        self._sizes = tuple(_integer(n, 1, "invalid task size") for n in _sequence(sizes, "sizes"))
        self._batch = _integer(batch, 1, "invalid batch")
        if not self.sizes or sum(self.sizes) > np.iinfo(np.int64).max or self.batch > 64:
            raise ValueError("invalid suite or batch larger than 64")
        tasks = range(len(self.sizes))
        if task_order is None:
            task_order = sorted(tasks, key=self.sizes.__getitem__)
        self._order = tuple(
            _integer(g, 0, "invalid task index") for g in _sequence(task_order, "task order")
        )
        if sorted(self._order) != list(tasks):
            raise ValueError("expected a task permutation")
        self._offsets = tuple(accumulate(self.sizes, initial=0))
        self._models = {_name(initial): None}
        self._point = _Point(initial, None, 0, 0)
        self._lock = Lock()

    @property
    def suite(self):
        return self._suite

    @property
    def sizes(self):
        return self._sizes

    @property
    def task_order(self):
        return self._order

    @property
    def batch(self):
        return self._batch

    @property
    def incumbent(self):
        return self._point.incumbent

    @property
    def thresholds(self):
        """Minimum passing counts in suite order, or None before the first offer."""
        return self._point.thresholds

    @property
    def paid(self):
        """Number of answers in committed offers, including initialization."""
        return self._point.paid

    @property
    def offers(self):
        return self._point.offers

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("another Record operation is in progress")
        try:
            yield
        finally:
            self._lock.release()

    def offer(self, challenger, score):
        """Commit one verdict only after all required threshold updates succeed."""
        with self._exclusive():
            if _name(challenger) in self._models or not callable(score):
                raise ValueError("expected a new model and a callable scorer")
            result, point = self._evaluate(challenger, score)
            self._models[challenger] = None
            self._point = point
            return result

    def _evaluate(self, challenger, score):
        def establish(cells, hurdles):
            updated = list(hurdles)
            for g in self.task_order:
                updated[g] = _establish(cells[g], hurdles[g], self._offsets[g], self.batch, score)
            return tuple(updated)

        thresholds = self.thresholds
        paid = 0
        if thresholds is None:
            initial = [_Prefix(self.incumbent, n) for n in self.sizes]
            thresholds = establish(initial, (0,) * len(self.sizes))
            paid = sum(cell.depth for cell in initial)
        candidate = [_Prefix(challenger, n) for n in self.sizes]
        failed = None
        incumbent = self.incumbent
        for g in self.task_order:
            cell = candidate[g]
            while cell.low < thresholds[g] <= cell.high:
                cell.advance(self._offsets[g], self.batch, score)
            if cell.low < thresholds[g]:
                failed = g
                break
        else:
            thresholds = establish(candidate, thresholds)
            incumbent = challenger
        depths = tuple(cell.depth for cell in candidate)
        paid += sum(depths)
        verdict = "ship" if failed is None else "block"
        row = RecordOffer(challenger, verdict, incumbent, failed, paid, depths)
        return row, _Point(incumbent, thresholds, self.paid + paid, self.offers + 1)

    def to_bytes(self):
        """Return canonical JSON for this committed boundary. No storage I/O."""
        with self._exclusive():
            state = {
                "schema": "sliceaudit.record/1",
                "suite": self.suite,
                "sizes": self.sizes,
                "task_order": self.task_order,
                "batch": self.batch,
                "models": list(self._models),
                "incumbent": self.incumbent,
                "thresholds": self.thresholds,
                "paid": self.paid,
            }
            return _encode({"state": state, "sha256": sha256(_encode(state)).hexdigest()})

    @classmethod
    def from_bytes(cls, data, *, suite):
        """Restore a trusted completed write for the expected suite, without scoring."""
        if type(data) is not bytes:
            raise ValueError("expected Record snapshot bytes")
        try:
            session = _restore(json.loads(data.decode("ascii"))["state"], suite)
            # Re-encoding also rejects unknown schemas, duplicate fields, wrong
            # types and noncanonical JSON, even with a recomputed checksum.
            if session.to_bytes() != data:
                raise ValueError("invalid Record snapshot or checksum")
            return session
        except (KeyError, TypeError, RecursionError) as exc:
            raise ValueError("invalid Record snapshot") from exc
