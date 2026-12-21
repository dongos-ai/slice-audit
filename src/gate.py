"""A ranked census finds witnesses. Only a uniform random remainder infers safety."""

from dataclasses import dataclass, field

import numpy as np

from .bounds import LOOKS, SHIP, BLOCK, MORE, decision


@dataclass
class Record:
    outcome: str
    calls: int
    rounds: int
    reason: str
    group: int
    checks: list = field(default_factory=list)


def complete_array(raw, dtype=None):
    # np.asarray drops a MaskedArray's mask, exposing unobserved backing values.
    if np.ma.is_masked(raw):
        raise ValueError("incomplete audit data")
    return np.asarray(raw, dtype=dtype)


def error_bits(raw, shape):
    answer = complete_array(raw)
    if answer.dtype.kind != "b" or answer.shape != shape:
        raise ValueError("expected one boolean error per query")
    return answer


def bucketize(groups, correct):
    groups = complete_array(groups)
    correct = complete_array(correct)
    if (
        groups.ndim != 1
        or groups.shape != correct.shape
        or correct.dtype.kind != "b"
        or len(groups) == 0
    ):
        raise ValueError("one group and reference correctness bit per row required")
    sets = [np.flatnonzero(correct & (groups == g)) for g in np.unique(groups)]
    if min(map(len, sets)) < 1:
        raise ValueError("empty reference-correct group")
    return sets


def full(sets, wrong):
    wrong = complete_array(wrong)
    if wrong.ndim != 1 or wrong.dtype.kind != "b":
        raise ValueError("expected boolean candidate errors")
    return BLOCK if any(int(wrong[idx].sum()) > len(idx) // 20 for idx in sets) else SHIP


def audit(
    sets,
    risk,
    ask,
    seed,
    *,
    prefix=128,
    extra=512,
    trigger=0.30,
    focus=True,
    detail=False,
    targets=None,
):
    """ask(indices) supplies candidate error bits. Prices all calls, including the probe.

    There is no access to unseen candidate outputs. Each stratum must be a disjoint
    fixed array of reference-correct row indices. Larger risk means inspect earlier.
    """
    if prefix < 0 or extra < 0 or not 0 <= trigger <= 1 or not sets or min(map(len, sets)) < 1:
        raise ValueError("invalid probe")
    sets = [complete_array(rows) for rows in sets]
    if prefix:
        risk = complete_array(risk, dtype=float)
    if prefix and (np.ndim(risk) != 1 or not np.isfinite(risk).all()):
        raise ValueError("risk must be finite")
    groups = len(sets)
    target = [len(rows) // 20 + 1 for rows in sets] if targets is None else list(targets)
    if len(target) != groups or any(
        not isinstance(k, (int, np.integer)) or not 1 <= k <= len(s) for s, k in zip(sets, target)
    ):
        raise ValueError("invalid failure count")
    order = [idx[np.argsort(-risk[idx], kind="stable")] if prefix else idx for idx in sets]
    calls = rounds = 0
    logs = []
    n_seen = [0] * groups
    failures = [0] * groups

    def take(requests, phase):
        nonlocal calls, rounds
        todo = [(g, rows) for g, rows in requests if len(rows)]
        if not todo:
            return
        ids = np.concatenate([r for _, r in todo])
        # Keep the billed width independent of the scorer's array metadata,
        # as in witness_only and the profile runner.
        ans = error_bits(ask(ids.copy()), ids.shape)
        calls += len(ids)
        rounds += 1
        off = 0
        for g, rows in todo:
            hits = int(ans[off : off + len(rows)].sum())
            off += len(rows)
            failures[g] += hits
            n_seen[g] += len(rows)
            if detail:
                logs.append(
                    dict(
                        phase=phase,
                        round=rounds,
                        group=g,
                        added=len(rows),
                        hits=hits,
                        seen=n_seen[g],
                        failures=failures[g],
                        limit=target[g],
                    )
                )

    def finish(outcome, reason, group=-1):
        return Record(outcome, calls, rounds, reason, group, logs)

    # This phase makes no sampling inference and can be stopped adaptively.
    if prefix:
        take([(g, x[:prefix]) for g, x in enumerate(order)], "screen")
        witness = max(range(groups), key=lambda g: failures[g] / target[g])
        if failures[witness] >= target[witness]:
            return finish(BLOCK, "count", witness)
        if failures[witness] >= trigger * target[witness]:
            suspects = [witness] if focus else list(range(groups))
            for at in range(prefix, prefix + extra, 128):
                take(
                    [(g, order[g][at : min(at + 128, prefix + extra)]) for g in suspects], "pursue"
                )
                for g in suspects:
                    if failures[g] >= target[g]:
                        return finish(BLOCK, "count", g)
    # Hold the census fixed. Generate a fresh random remainder *after* selection.
    n0 = n_seen.copy()
    f0 = failures.copy()
    suffix = [np.random.default_rng([seed, g]).permutation(x[n0[g] :]) for g, x in enumerate(order)]
    active = list(range(groups))
    for look in (0, *LOOKS, max(len(x) for x in suffix)):
        take([(g, suffix[g][n_seen[g] - n0[g] : look]) for g in active], "random")
        keep = []
        for g in active:
            n = len(suffix[g])
            m = n_seen[g] - n0[g]
            x = failures[g] - f0[g]
            remaining = target[g] - f0[g]
            action = decision(n, remaining, m, x, groups)
            if detail:
                logs.append(
                    dict(
                        phase="check",
                        round=rounds,
                        group=g,
                        n=n,
                        bad=remaining,
                        m=m,
                        x=x,
                        action=action,
                    )
                )
            if action == BLOCK:
                return finish(BLOCK, "count" if x >= remaining else "upper_tail", g)
            if action == MORE:
                keep.append(g)
        active = keep
        if not active:
            return finish(SHIP, "all_clear")
    raise ArithmeticError("unresolved census")


def low_margin(logits):
    a = np.sort(logits, axis=1)
    return a[:, -2] - a[:, -1]


def witness_only(sets, risk, ask, batch=128):
    """Zero sampling error on the fixed suite. Count actual failures, never extrapolate."""
    if batch <= 0 or not sets or min(map(len, sets)) < 1:
        raise ValueError("invalid cohort or batch")
    sets = [complete_array(rows) for rows in sets]
    risk = complete_array(risk, dtype=float)
    if risk.ndim != 1 or not np.isfinite(risk).all():
        raise ValueError("risk must be finite")
    ranks = [idx[np.argsort(-risk[idx], kind="stable")] for idx in sets]
    interleaved = np.full((max(map(len, ranks)), len(sets)), -1, dtype=int)
    for g, v in enumerate(ranks):
        interleaved[: len(v), g] = v
    _, group = np.nonzero(interleaved >= 0)
    order = interleaved[interleaved >= 0]
    counts = np.zeros(len(sets), dtype=int)
    needed = np.asarray(list(map(len, sets))) // 20 + 1
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        answer = error_bits(ask(idx.copy()), idx.shape)
        counts += np.bincount(group[start : start + batch][answer], minlength=len(sets))
        found = np.flatnonzero(counts >= needed)
        if len(found):
            return Record(BLOCK, start + len(idx), start // batch + 1, "count", int(found[0]))
    return Record(SHIP, len(order), (len(order) + batch - 1) // batch, "complete", -1)
