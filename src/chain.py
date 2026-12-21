"""Audit a fixed sequence of models from an empty cache.

A checkpoint's scores can be used on its two incident comparisons only.
The cache never chooses the next question. Use fresh orders for adaptive
updates. Only use shared orders for a trajectory fixed before any scoring.
"""

from dataclasses import dataclass
from hashlib import sha256
from operator import index

import numpy as np
from .difference import (
    _check_request,
    _integer,
    _paired,
    _private_orders,
    _sequence,
    audit_pair,
    PairResult,
)


@dataclass(frozen=True)
class Comparison:
    previous: str
    candidate: str
    seed: int | None
    audit: PairResult
    reference_misses: int
    submissions: int
    model_loads: int
    unused_reference: int = 0

    @property
    def paid(self):
        # Every candidate response is new. Only the reference may be cached.
        return self.audit.calls + self.reference_misses

    @property
    def reused(self):
        return self.audit.calls + self.unused_reference - self.reference_misses


def replay_seed(run, rep, edge=None):
    """Deterministic public seeds for research replays with frozen predictions."""
    marker = "all" if edge is None else str(edge)
    material = f"chain-1/{run}/{rep}/{marker}".encode("utf8")
    return int.from_bytes(sha256(material).digest()[:16], "big")


def audit_chain(
    sizes,
    checkpoints,
    score,
    *,
    shared=False,
    seeds=None,
    batch=64,
    pct=3,
    lookahead_batches=1,
):
    """Return decisions and actual uncached charges on a predeclared chain.

    score(checkpoint, ids) returns an aligned Boolean correctness vector.
    IDs are row indices into the concatenated suite. No whole score vector
    is required up front. Unavailable answers and transport errors abort.
    This function never releases a model or retries a failed inference.

    Supply exactly one replay seed for shared orders, one per edge otherwise.
    For new audits leave seeds unset. Each record then has seed=None.
    A transcript, including partial replies
    or identifiers, must never influence any checkpoint on a shared chain.

    With either design, lookahead_batches can exceed one. At each window
    boundary buy the next window of reference answers for active tasks.
    Only requested bits reach the auditor. Extra work is fully charged.
    """
    # Original shorthand permits either a string of one-character names or
    # the ordered keys of a built-in score dictionary. Other mappings do
    # not necessarily specify an iteration order.
    if isinstance(checkpoints, str) or type(checkpoints) is dict:
        checkpoints = tuple(checkpoints)
    keys = _sequence(checkpoints, "checkpoint names")
    if (
        len(keys) < 2
        or not all(isinstance(k, str) and k.strip() for k in keys)
        or len(set(keys)) != len(keys)
        or not callable(score)
        or type(shared) is not bool
    ):
        raise ValueError("expected distinct checkpoint names, a scorer and a Boolean design")
    sizes = _sequence(sizes, "task sizes")
    if not sizes or any(isinstance(x, (bool, np.bool_)) or index(x) < 1 for x in sizes):
        raise ValueError("invalid task sizes")
    sizes = tuple(map(index, sizes))
    n = sum(sizes)
    if n > np.iinfo(np.int64).max:
        raise ValueError("invalid task sizes")
    batch = _integer(batch, 1, "batch")
    pct = _integer(pct, 0, "percentage")
    if pct >= 100:
        raise ValueError("percentage must be below 100")
    if isinstance(lookahead_batches, (bool, np.bool_)) or index(lookahead_batches) < 1:
        raise ValueError("lookahead requires a positive window")
    lookahead_batches = int(lookahead_batches)
    edges = len(keys) - 1
    count = 1 if shared else edges
    if seeds is not None:
        seeds = tuple(_integer(s, 0, "seed") for s in _sequence(seeds, "seeds"))
        if len(seeds) != count or len(set(seeds)) != count:
            raise ValueError("supply one shared seed or distinct seeds for each fresh comparison")

    # 0 is unseen, 1 incorrect and 2 correct. Orders never depend on cache hits.
    private = None
    old = np.zeros(n, dtype=np.uint8)
    resident = None
    records = []
    ends = np.cumsum(sizes, dtype=np.int64)
    for i, (prev, nxt) in enumerate(zip(keys, keys[1:])):
        seed = None if seeds is None else seeds[0 if shared else i]
        if seed is None and (not shared or private is None):
            private = _private_orders(sizes)
        orders = None
        if lookahead_batches > 1 and private is not None:
            orders = private
        elif lookahead_batches > 1:
            orders = [
                np.random.default_rng([seed, g]).permutation(s).astype(np.int64, copy=False)
                + (ends[g] - s)
                for g, s in enumerate(sizes)
            ]
        new = np.zeros(n, dtype=np.uint8)
        loads = submissions = reference_calls = hits = 0
        # Track pre-existing answers separately from any speculative reads.
        present = old != 0 if orders is not None else None

        def fill(key, buf, ids):
            nonlocal resident, loads, submissions
            if not len(ids):
                return
            # One-model diagnostic. Only a request with work can cause a load.
            if key != resident:
                resident = key
                loads += 1
            submissions += 1
            request = np.frombuffer(ids.tobytes(), dtype=np.int64)
            bits = score(key, request)
            _check_request(request, len(ids))
            if (
                not isinstance(bits, np.ndarray)
                or bits.dtype.kind != "b"
                or bits.shape != ids.shape
                or np.ma.is_masked(bits)
            ):
                raise ValueError("expected an aligned Boolean vector of model correctness")
            buf[ids] = 1 + np.asarray(bits, dtype=np.uint8)

        turn = 0

        def query(ids):
            nonlocal reference_calls, turn, hits
            if np.any(new[ids]):
                raise ArithmeticError("duplicate candidate request")
            want = ids
            if present is not None:
                hits += int(np.count_nonzero(present[ids]))
            if orders is not None and turn % lookahead_batches == 0:
                # Every still-active task has taken exactly turn full rounds.
                # The only look-ahead signal is current task membership.
                active = np.unique(np.searchsorted(ends, ids, side="right"))
                want = np.concatenate(
                    [orders[g][turn * batch : (turn + lookahead_batches) * batch] for g in active]
                )
            turn += 1
            missing = want[old[want] == 0]
            reference_calls += len(missing)
            fill(prev, old, missing)
            fill(nxt, new, ids)
            if not old[ids].all():
                raise ArithmeticError("incomplete reference window")
            return np.stack((old[ids], new[ids])) == 2

        if private is not None:
            result = _paired(sizes, query, None, private, den=40 * edges, batch=batch, pct=pct)
        else:
            result = audit_pair(sizes, query, seed, den=40 * edges, batch=batch, pct=pct)
        if np.count_nonzero(new) != result.calls:
            raise ArithmeticError("question count and cache disagree")
        unused = reference_calls + hits - result.calls if present is not None else 0
        if unused < 0:
            raise ArithmeticError("undercharged lookahead")
        record = Comparison(prev, nxt, seed, result, reference_calls, submissions, loads, unused)
        if shared:
            overlap = sum(map(min, records[-1].audit.depths, result.depths)) if records else 0
            if record.reused != overlap:
                raise ArithmeticError("shared order did not realize the exact prefix overlap")
        records.append(record)
        old = new
    return tuple(records)
