"""Disclose one least represented group per task while retaining private ranks."""

from dataclasses import asdict
from secrets import randbelow

import numpy as np

from .coverage import _draw, _labels, _sequence
from .difference import _integer
from .incumbent import _simulate
from .receipt import LeastReceipt, _encode


def _pick(seed, task, limit):
    if seed is None:
        return randbelow(limit)
    return int(np.random.default_rng([seed, task]).integers(limit))


def _first(prefix, count, seed, task):
    # The residual occupies real positions in the prefix but cannot win.
    counts = np.bincount(prefix, minlength=count)[:count]
    ties = np.flatnonzero(counts == counts.min())
    return int(ties[_pick(seed, task, len(ties))])


def _exchange(labels, order, old, new):
    """Exchange entire labels, pairing the kth occurrence of each in order."""
    if old == new:
        return order
    word = labels[order]
    left, right = np.flatnonzero(word == old), np.flatnonzero(word == new)
    changed = order.copy()
    changed[left] = order[right]
    changed[right] = order[left]
    return changed


def audit_least(
    sizes,
    initial,
    offers,
    choose,
    score,
    *,
    groups,
    count,
    depth,
    disclose=None,
    seeds=None,
    anchor=False,
    record=False,
):
    """Audit live offers with one reported minimum from each planned prefix.

    Assign every task-local ID a nonnegative integer label in groups. In each
    task labels 0 through count-1 must have the same positive size. Optional
    label count is a residual of any size. Fix groups, count and depth before
    the run. Use the first min(depth, task size) positions regardless of where
    the test stops. A depth of zero ties all eligible labels.

    After the first choice draw a uniform order and mark a uniformly chosen
    least represented eligible label in each task. On each later offer draw
    a new marker uniformly from all eligible labels after choosing the model.
    By default exchange the old and new labels in the prior plan. With
    anchor=True, exchange against the incumbent's first plan and mark.
    Start with the initial comparison's plan. A promotion replaces it with
    the just-scored candidate's plan. A rejection leaves it intact. Both
    modes preserve the marked minimum and within-group ranks. Cache hits
    never affect the plan. Actual stopping depths and costs may differ.

    After each completed verdict disclose(markers) receives a tuple of Python
    integers in task order. Only these prior reports and verdicts may influence
    choose(incumbent, verdicts). The trusted score(model, ids) must return fixed
    Boolean correctness in request order. Isolate it, timings, IDs, counts and
    returned Offer records from selection. The risk denominator is 40 * offers.

    Omit seeds for private draws. For a fixed archive supply distinct seeds
    for the initial order, first tie break and each subsequent marker draw.

    For private draws only, record=True returns a LeastReceipt instead of
    the usual tuple. Only a trusted auditor may access this receipt, including
    unused parts of the planned order and paid responses. No file is written.
    """
    if type(record) is not bool or (record and seeds is not None):
        raise ValueError("record must be a Boolean and applies only to private draws")
    if record and not callable(score):
        raise ValueError("expected a scoring callback")
    if type(anchor) is not bool:
        raise ValueError("anchor must be a Boolean")
    if anchor and not callable(choose):
        raise ValueError("expected a choice callback")
    sizes = tuple(_integer(n, 1, "invalid task size") for n in _sequence(sizes, "sizes"))
    offers = _integer(offers, 1, "invalid offer count")
    count = _integer(count, 1, "invalid group count")
    depth = _integer(depth, 0, "invalid depth")
    if not sizes or count > min(sizes) or sum(sizes) > np.iinfo(np.int64).max:
        raise ValueError("invalid suite or group count")
    labels = _labels(sizes, groups)
    if labels.max() > count:
        raise ValueError("label exceeds residual group")
    offset = 0
    for n in sizes:
        totals = np.bincount(labels[offset : offset + n], minlength=count)[:count]
        if totals[0] == 0 or np.any(totals != totals[0]):
            raise ValueError("eligible groups need equal positive sizes within each task")
        offset += n
    if disclose is not None and not callable(disclose):
        raise ValueError("expected a disclosure callback")
    if seeds is not None:
        seeds = tuple(_integer(s, 0, "invalid seed") for s in _sequence(seeds, "seeds"))
        if len(seeds) != offers + 1 or len(set(seeds)) != len(seeds):
            raise ValueError("expected one order seed and one distinct seed per offer")

    latest = base = None
    if record:
        cuts = np.cumsum(sizes)[:-1]
        log = dict(
            schema=1,
            sizes=sizes,
            initial=initial,
            count=count,
            depth=depth,
            anchor=anchor,
            groups=[row.tolist() for row in np.split(labels, cuts)],
            marks=[],
            purchases=[],
        )

    def capture(name, ids):
        bits = score(name, ids)
        # Let the controller reject invalid replies in the usual way.
        if (
            isinstance(bits, np.ndarray)
            and bits.dtype.kind == "b"
            and bits.shape == ids.shape
            and not np.ma.is_masked(bits)
        ):
            bits = np.asarray(bits).copy()
            log["purchases"].append((name, ids.tolist(), "".join("1" if b else "0" for b in bits)))
        return bits

    def select(incumbent, verdicts):
        nonlocal base
        # The preceding offer has finished. Use only its public decision,
        # even if an independent census would have decided differently.
        if verdicts and verdicts[-1] == "ship":
            base = latest
        return choose(incumbent, verdicts)

    def plan(i):
        nonlocal latest, base
        seed = None if seeds is None else seeds[i + 1]
        if i == 0:
            orders = _draw(sizes, seeds, 0)
            markers = tuple(
                _first(labels[order[:depth]], count, seed, g) for g, order in enumerate(orders)
            )
        else:
            orders, markers = base if anchor else latest
            next_markers = tuple(_pick(seed, g, count) for g in range(len(sizes)))
            orders = tuple(
                _exchange(labels, order, old, new)
                for order, old, new in zip(orders, markers, next_markers, strict=True)
            )
            markers = next_markers
        if record:
            if i == 0:
                log["planned"] = [order.tolist() for order in orders]
            log["marks"].append(markers)
        latest = orders, markers
        if anchor:
            for order in orders:
                order.flags.writeable = False
            if i == 0:
                base = latest
        return latest

    results = _simulate(
        sizes,
        initial,
        offers,
        select if anchor else choose,
        capture if record else score,
        "shared",
        None,
        None,
        disclose=disclose,
        coverage=plan,
    )
    if record:
        log["offers"] = [asdict(result) for result in results]
        return LeastReceipt(results, _encode(log))
    return results
