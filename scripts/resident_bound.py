"""Offline weight loads from reuse intervals, independent of cache eviction rules.

Each visit requires its own model to be resident. Keeping a model between
consecutive visits saves one load and consumes one of the other slots at
each strictly intervening visit. See docs/RESIDENCY-PROOF.md.
"""

from bisect import bisect_right
from collections.abc import Mapping, Set


def _checked(visits):
    if isinstance(visits, (str, Mapping, Set)):
        raise ValueError("expected an ordered sequence of visit IDs")
    try:
        stream = iter(visits)
    except TypeError as exc:
        raise ValueError("expected an iterable of visit IDs") from exc
    previous = None
    for model in stream:
        if type(model) is not int or model < 0:
            raise ValueError("visit IDs must be nonnegative integers")
        if model == previous:
            raise ValueError("collapse adjacent visits to the same model")
        yield model
        previous = model


def minimum(visits, slots):
    """Minimum loads from a cold start for a fixed compressed visit sequence.

    A reuse from position p to i occupies integer positions [p+1, i-1].
    Process in increasing i. Place it after the latest compatible occupied
    position, opening another lane only if necessary. A lane denotes one
    unit of spare capacity, independent of physical slot identity.
    """
    if type(slots) is not int or slots < 1:
        raise ValueError("expected a positive integer slot count")
    last = {}
    ends = []  # sorted last occupied position of each lane used so far
    loads = 0
    for i, model in enumerate(_checked(visits)):
        p = last.get(model)
        last[model] = i
        if p is None:
            loads += 1
            continue
        stop = bisect_right(ends, p)
        if stop:
            ends.pop(stop - 1)
        elif len(ends) == slots - 1:
            loads += 1
            continue
        # Each new right endpoint is strictly larger than every previous one.
        ends.append(i - 1)
    return loads


def warm_slots(visits):
    """Fewest slots allowing just one load per distinct model, zero if empty."""
    last = {}
    changes = {}
    for i, model in enumerate(_checked(visits)):
        if model not in last:
            changes[i] = 1
        last[model] = i
    for end in last.values():
        # Closed lifetimes include the last visit, even for singletons.
        changes[end + 1] = changes.get(end + 1, 0) - 1
    peak = live = 0
    for position in sorted(changes):
        live += changes[position]
        peak = max(peak, live)
    return peak
