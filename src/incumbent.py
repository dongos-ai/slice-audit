"""Audit an incumbent against new challengers while releasing binary decisions.

The decision-only argument is a statistical contract. This in-process Python
implementation does not isolate scorers, hide run times or pad responses.
"""

from dataclasses import dataclass
from operator import index

import numpy as np

from .difference import PairResult, _check_request, _paired, _private_orders, _sequence, audit_pair


@dataclass(frozen=True, slots=True)
class Offer:
    incumbent: str
    challenger: str
    audit: PairResult
    reference_misses: int
    next_incumbent: str

    @property
    def paid(self):
        return self.reference_misses + self.audit.calls

    @property
    def reused(self):
        return self.audit.calls - self.reference_misses


def _integer(value, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("expected an integer")
    x = index(value)
    if x < minimum:
        raise ValueError("integer below range")
    return x


def audit_offers(sizes, initial, offers, choose, score, *, policy="fresh", seeds=None):
    """Call choose(incumbent_name, prior_decisions) once per challenger.

    A scorer must return one fixed Boolean correctness bit per requested ID,
    regardless of batching, history or selection. The incumbent changes only
    on a ship decision. The scorer is trusted and its state must stay private.

    Fresh orders are the default. Shared orders require a decision-only
    controller. Limited orders reserve a budget for up to 2,048 possibilities
    disclosed once after the first offer. No such signal is emitted here.
    Supplied seeds are for reproducing a fixed historical experiment only.

    The return value is the auditor's full history, available only after the
    session. Never share this history with a controller reusing these orders.
    Errors abort. Count failed attempts in any external retry budget.
    """
    return _simulate(sizes, initial, offers, choose, score, policy, seeds, None)


def audit_phases(sizes, initial, offers, choose, score, *, boundaries, disclose=None, seeds=None):
    """Keep answers but renew the hidden order after each specified group.

    boundaries lists completed offer counts, e.g. (1, 4) for groups of
    lengths one, three and the remainder. At a boundary, disclose receives
    the just-completed group's immutable Offer records before choose runs.
    A trusted scorer may also release its previous logs at that point.
    Until the next boundary only verdicts may affect challenger selection.
    Scorers and the existing models' answer functions must stay fixed.

    Omit seeds for private randomization. Seeded replay requires a distinct
    seed per group. The whole run shares the original error budget.
    """
    cuts = tuple(_integer(k, 1) for k in _sequence(boundaries, "boundaries"))
    if (
        cuts != tuple(sorted(set(cuts)))
        or (cuts and cuts[-1] >= _integer(offers, 1))
        or (disclose is not None and not callable(disclose))
    ):
        raise ValueError("require ordered interior boundaries and a callable disclosure")
    return _simulate(
        sizes,
        initial,
        offers,
        choose,
        score,
        "shared",
        seeds,
        None,
        boundaries=cuts,
        disclose=disclose,
    )


def _simulate(
    sizes,
    initial,
    offers,
    choose,
    score,
    policy,
    seeds,
    intervene,
    *,
    boundaries=(),
    disclose=None,
    coverage=None,
):
    """Only a diagnostic may force the next incumbent onto the census path."""
    sizes = tuple(_integer(n, 1) for n in _sequence(sizes, "task sizes"))
    total = sum(sizes)
    offers = _integer(offers, 1)
    if (
        not sizes
        or total > np.iinfo(np.int64).max
        or not isinstance(initial, str)
        or not initial.strip()
    ):
        raise ValueError("invalid suite or initial incumbent")
    if policy not in ("fresh", "shared", "limited") or not callable(choose) or not callable(score):
        raise ValueError("unknown cache policy or missing callback")
    if coverage is not None and (
        policy != "shared" or boundaries or seeds is not None or intervene is not None
    ):
        raise ValueError("coverage supplies its own order on each live offer")
    starts = tuple(range(offers)) if policy == "fresh" else (0,) + boundaries
    count = len(starts)
    if seeds is not None:
        seeds = tuple(_integer(s, 0) for s in _sequence(seeds, "seeds"))
        if len(seeds) != count or len(set(seeds)) != count:
            raise ValueError("supply exactly one distinct replay seed per group")

    incumbent, names = initial, {initial}
    cache = np.zeros(total, dtype=np.uint8)
    history = []
    announcements = []
    group, orders = 0, None
    for i in range(offers):
        if group + 1 < count and i == starts[group + 1]:
            if disclose is not None:
                disclose(tuple(history[starts[group] :]))
            group += 1
        candidate = choose(incumbent, tuple(announcements))
        if not isinstance(candidate, str) or not candidate.strip() or candidate in names:
            raise ValueError("each offer requires a new, distinct model identity")
        names.add(candidate)
        if coverage is not None:
            orders, words = coverage(i)
        elif seeds is None and i == starts[group]:
            # Draw only after the previous reports and the new challenger.
            orders = _private_orders(sizes)
        new = np.zeros_like(cache)
        misses = 0

        def query(ids):
            nonlocal misses
            if np.any(new[ids]):
                raise ArithmeticError("duplicate request within an offer")
            absent = ids[cache[ids] == 0]
            for key, buf, wanted in ((incumbent, cache, absent), (candidate, new, ids)):
                if not len(wanted):
                    continue
                immutable = np.frombuffer(wanted.tobytes(), dtype=np.int64)
                bits = score(key, immutable)
                _check_request(immutable, len(wanted))
                if (
                    not isinstance(bits, np.ndarray)
                    or bits.dtype.kind != "b"
                    or bits.shape != wanted.shape
                    or np.ma.is_masked(bits)
                ):
                    raise ValueError("expected complete Boolean answers from the scorer")
                buf[wanted] = 1 + np.asarray(bits, dtype=np.uint8)
            misses += len(absent)
            return np.stack((cache[ids], new[ids])) == 2

        den = 40 * offers
        if policy == "limited" and i:
            den *= 2048
        if seeds is None:
            result = _paired(sizes, query, None, orders, den=den)
        else:
            result = audit_pair(sizes, query, seeds[group], den=den)
        if np.count_nonzero(new) != result.calls or not 0 <= misses <= result.calls:
            raise ArithmeticError("inconsistent score charges")
        decision = result.outcome if intervene is None else intervene(incumbent, candidate)
        if decision not in ("ship", "block"):
            raise ValueError("invalid incumbent intervention")
        promoted = decision == "ship"
        following = candidate if promoted else incumbent
        history.append(Offer(incumbent, candidate, result, misses, following))
        if promoted:
            cache = new
        incumbent = following
        announcements.append(decision)
        if coverage is not None and disclose is not None:
            disclose(words)
    return tuple(history)
