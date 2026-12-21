"""Refresh the planned sequence of group labels, keeping within-group orders private."""

import numpy as np

from .difference import _integer, _private_orders, _sequence
from .incumbent import _simulate


def _labels(sizes, groups):
    """Snapshot task-local labels in global ID order before any callback."""
    groups = _sequence(groups, "partitions")
    if len(groups) != len(sizes):
        raise ValueError("expected one partition per task")
    flat = []
    for size, row in zip(sizes, groups, strict=True):
        row = _sequence(row, "labels")
        if len(row) != size:
            raise ValueError("expected one label per task item")
        flat.extend(_integer(x, 0, "invalid group label") for x in row)
    # Preserve large, sparse integer labels without rounding to float or
    # allocating an array indexed by the largest label.
    dtype = np.int64 if max(flat) <= np.iinfo(np.int64).max else object
    labels = np.array(flat, dtype=dtype)
    labels.flags.writeable = False
    return labels


def _draw(sizes, seeds, i):
    if seeds is None:
        return _private_orders(sizes)
    # Match audit_pair's public, task-indexed NumPy stream exactly.
    offset = 0
    orders = []
    for g, n in enumerate(sizes):
        ids = np.random.default_rng([seeds[i], g]).permutation(n)
        orders.append(ids.astype(np.int64, copy=False) + offset)
        offset += n
    return tuple(orders)


def _within(labels, shared):
    """Group IDs by label without disturbing their hidden relative order."""
    return tuple(ids[np.argsort(labels[ids], kind="stable")] for ids in shared)


def _interleave(labels, within, fresh, reveal):
    """Place the kth ID of each label into that label's kth slot in the word."""
    orders, words = [], []
    for grouped, draw in zip(within, fresh, strict=True):
        word = labels[draw]
        order = np.empty_like(grouped)
        order[np.argsort(word, kind="stable")] = grouped
        orders.append(order)
        if reveal:
            words.append(tuple(word.tolist()))
    return tuple(orders), tuple(words)


def audit_coverage(sizes, initial, offers, choose, score, *, groups, disclose=None, seeds=None):
    """Run incumbent comparisons while disclosing full planned coverage.

    groups[g][i] is a nonnegative integer label for task g's local item i.
    Fix these partitions before sampling. A hidden order inside each label
    persists across the run. After choose(incumbent, verdicts), independently
    shuffle the label sequence of every task. The scorer contract, cache and
    full-run denominator 40 * offers are identical to audit_offers.

    After each completed vote, including the last, disclose(words) receives
    a tuple of complete task words, each a tuple of labels. The chooser may
    use earlier words and verdicts. Hide actual depths, scored IDs, timings,
    costs, outcomes per item and scorer state. Even a singleton's planned
    position may be deducible. The API provides no process isolation.

    Omit seeds for private draws. On an immutable archive, supply one shared
    seed followed by one fresh seed per offer, all distinct. Return the tuple
    of Offer records to the trusted auditor only. Errors abort without retry.
    """
    sizes = tuple(_integer(n, 1, "invalid task size") for n in _sequence(sizes, "sizes"))
    offers = _integer(offers, 1, "invalid offer count")
    if not sizes or sum(sizes) > np.iinfo(np.int64).max:
        raise ValueError("invalid suite")
    labels = _labels(sizes, groups)
    if disclose is not None and not callable(disclose):
        raise ValueError("expected a disclosure callback")
    if seeds is not None:
        seeds = tuple(_integer(s, 0, "invalid seed") for s in _sequence(seeds, "seeds"))
        if len(seeds) != offers + 1 or len(set(seeds)) != len(seeds):
            raise ValueError("expected one shared and one distinct fresh seed per offer")
    within = None

    def plan(i):
        nonlocal within
        if within is None:
            within = _within(labels, _draw(sizes, seeds, 0))
        return _interleave(labels, within, _draw(sizes, seeds, i + 1), disclose is not None)

    return _simulate(
        sizes,
        initial,
        offers,
        choose,
        score,
        "shared",
        None,
        None,
        disclose=disclose,
        coverage=plan,
    )
