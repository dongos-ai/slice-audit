"""A bounded, auditable adapter for a fixed candidate inference service.

No release action is performed here. Deadlines, invalid replies and exhausted
work budgets yield an unresolved result. A transcript can be replayed without
making a second model call. Pin the reference and model outside this library.
"""

from dataclasses import dataclass, field
from operator import index
import time
from typing import Callable, Mapping

import numpy as np
from .difference import _private_orders
from .race import audit_steps
from .releases import target_sets

UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class Reply:
    decision: str
    reason: str
    requested: int
    completed: int
    task: str | None
    seed: int | None
    transcript: tuple
    priorities: bytes = field(default=b"", repr=False)


def count(value, label, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(label)
    value = index(value)
    if value < minimum:
        raise ValueError(label)
    return value


class AuditPlan:
    """Specify ordered task sizes, reference bits, repeated-attempt budget and policy."""

    def __init__(
        self,
        tasks: Mapping[str, int],
        reference,
        *,
        pct=3,
        attempts=1,
        method="routed",
        batch=64,
    ):
        self.tasks = tuple(tasks)
        if not self.tasks or any(not isinstance(t, str) or not t.strip() for t in self.tasks):
            raise ValueError("unique, nonempty task names required")
        self.sizes = tuple(count(n, "task size", 1) for n in tasks.values())
        self.pct = count(pct, "percentage")
        self.batch = count(batch, "batch", 1)
        self.attempts = count(attempts, "attempts", 1)
        self.rule = target_sets(self.sizes, reference, self.pct)
        self.reference = self.rule.reference
        self.labels = [
            self.tasks[int(np.searchsorted(np.cumsum(self.sizes), s[0], side="right"))]
            for s in self.rule.groups
        ]
        self.kwargs = self.rule.args(method, self.batch)
        # A simple union bound across at most attempts audits. The caller owns
        # the external attempt counter and must count aborted attempts as well.
        self.kwargs["den"] = 40 * self.attempts

    def run(
        self,
        ask: Callable,
        *,
        max_items=None,
        seed=None,
        deadline=None,
        clock=time.monotonic,
    ):
        """ask(tuple_of_ids) must return an id -> bool(error) mapping.

        Deadline is absolute on the supplied monotonic clock. To interrupt a
        blocking network call, set the transport timeout too. All submitted work
        counts, even on an unresolved attempt. No automatic retries.
        When seed is absent, the private reply holds the random priorities
        needed for replay. Keep the reply with the auditor.
        """
        if seed is None:
            data = _private_orders((len(self.reference),))[0].astype("<i8", copy=False).tobytes()
        else:
            seed = count(seed, "seed")
            data = b""
        return self._run(ask, seed, data, max_items, deadline, clock)

    def _run(self, ask, seed, data, max_items, deadline, clock):
        if type(data) is not bytes or len(data) != (len(self.reference) * 8 if seed is None else 0):
            raise ValueError("inconsistent private permutation")
        priorities = np.frombuffer(data, dtype="<i8") if seed is None else None
        maximum = len(self.reference) if max_items is None else count(max_items, "max_items")
        if deadline is not None and not np.isfinite(deadline):
            raise ValueError("invalid deadline")
        transcript = []
        requested = completed = 0

        def end(outcome, reason, task=None):
            history = tuple(transcript)
            # The final likelihood calculation can itself cross the deadline.
            if outcome != UNRESOLVED and deadline is not None and clock() >= deadline:
                return Reply(
                    UNRESOLVED,
                    "deadline",
                    requested,
                    completed,
                    None,
                    seed,
                    history,
                    data,
                )
            return Reply(outcome, reason, requested, completed, task, seed, history, data)

        if not self.rule.groups:
            return end("ship", "vacuous")
        engine = audit_steps(
            self.rule.groups,
            np.zeros(len(self.reference)),
            seed,
            _priorities=priorities,
            **self.kwargs,
        )
        ids = next(engine)
        while True:
            batch = tuple(map(int, ids))
            if requested + len(batch) > maximum:
                return end(UNRESOLVED, "budget")
            if deadline is not None and clock() >= deadline:
                return end(UNRESOLVED, "deadline")
            requested += len(batch)
            try:
                answer = ask(batch)
                if (
                    not isinstance(answer, Mapping)
                    or any(
                        isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
                        for x in answer
                    )
                    or set(answer) != set(batch)
                ):
                    return end(UNRESOLVED, "identities")
                bits = tuple(answer[j] for j in batch)
                if not all(isinstance(v, (bool, np.bool_)) for v in bits):
                    return end(UNRESOLVED, "non_boolean")
            except (TimeoutError, ConnectionError, OSError):
                return end(UNRESOLVED, "transport")
            completed += len(batch)
            transcript.append((batch, tuple(map(bool, bits))))
            if deadline is not None and clock() >= deadline:
                return end(UNRESOLVED, "deadline")
            try:
                ids = engine.send(np.asarray(bits, dtype=bool))
            except StopIteration as stop:
                result = stop.value
                if result.calls != completed:
                    raise ArithmeticError("inconsistent call charge")
                label = self.labels[result.group] if result.group >= 0 else None
                return end(result.outcome, result.reason, label)

    def replay(self, reply):
        """Recheck ordering, charges and decision on a completed transcript.

        This verifies internal consistency. It cannot authenticate either model.
        """
        if reply.decision == UNRESOLVED:
            raise ValueError("a partial attempt is not a completed decision")
        it = iter(reply.transcript)

        def stored(batch):
            record = next(it, None)
            if record is None or record[0] != batch or len(record[1]) != len(batch):
                raise ValueError("different requests or truncated transcript")
            return dict(zip(*record, strict=True))

        restored = self._run(stored, reply.seed, reply.priorities, None, None, time.monotonic)
        if next(it, None) is not None or restored != reply:
            raise ValueError("replay differs from recorded decision")
        return restored
