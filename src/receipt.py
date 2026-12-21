"""Private replay of a minimum-group audit. Never send a receipt to the chooser.

A receipt includes unused parts of the first plan and all paid replies. It
checks consistency, not authenticity or the randomness of an isolated run.
Accept only bounded, trusted files. There is no pickle, model call or redraw.
"""

from dataclasses import asdict, dataclass, field
import json

import numpy as np

from .difference import _paired
from .incumbent import Offer


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _check(ok):
    if not ok:
        raise ValueError("invalid private audit receipt")


def _nat(n):
    return type(n) is int and n >= 0


def _name(x):
    return isinstance(x, str) and bool(x.strip())


def _validate(doc):
    _check(
        type(doc) is dict
        and set(doc)
        == {
            "schema",
            "sizes",
            "initial",
            "count",
            "groups",
            "depth",
            "anchor",
            "planned",
            "marks",
            "purchases",
            "offers",
        }
    )
    _check(type(doc["schema"]) is int and doc["schema"] == 1)
    sizes, count = doc["sizes"], doc["count"]
    _check(type(sizes) is list and sizes and all(_nat(n) and n for n in sizes))
    _check(_nat(count) and 0 < count <= min(sizes))
    _check(_name(doc["initial"]) and _nat(doc["depth"]) and type(doc["anchor"]) is bool)
    _check(type(doc["purchases"]) is list)
    _check(type(doc["offers"]) is list and doc["offers"])
    _check(type(doc["marks"]) is list and len(doc["marks"]) == len(doc["offers"]))
    _check(all(type(doc[k]) is list and len(doc[k]) == len(sizes) for k in ("groups", "planned")))
    for row in doc["marks"]:
        _check(type(row) is list and len(row) == len(sizes))
        _check(all(_nat(v) and v < count for v in row))

    # Validate actual lengths before allocating any array based on file fields.
    start = 0
    labels = []
    for n, part, order in zip(sizes, doc["groups"], doc["planned"], strict=True):
        _check(type(part) is list and type(order) is list and len(part) == len(order) == n)
        _check(all(_nat(v) and v <= count for v in part))
        _check(all(_nat(i) and start <= i < start + n for i in order) and len(set(order)) == n)
        totals = [0] * (count + 1)
        for label in part:
            totals[label] += 1
        _check(totals[0] and all(v == totals[0] for v in totals[:count]))
        labels.extend(part)
        start += n
    return labels


def _swap(order, labels, old, new):
    """Independent reconstruction by walking the two private queues."""
    if old == new:
        return order
    left = iter(i for i in order if labels[i] == old)
    right = iter(i for i in order if labels[i] == new)
    return [
        next(right) if labels[i] == old else next(left) if labels[i] == new else i for i in order
    ]


def _rebuild(doc):
    labels = _validate(doc)
    paid = iter(doc["purchases"])

    def read(name, ids):
        if not ids:
            return ()
        entry = next(paid)
        _check(type(entry) is list and len(entry) == 3 and entry[0] == name)
        _, keys, bits = entry
        _check(keys == ids and all(_nat(i) for i in keys))
        _check(type(bits) is str and len(bits) == len(ids) and set(bits) <= {"0", "1"})
        return tuple(c == "1" for c in bits)

    known = {}
    incumbent = doc["initial"]
    seen = {incumbent}
    records = []
    count, depth = doc["count"], doc["depth"]
    n_offers = len(doc["offers"])
    saved = None
    for i, (record, marks) in enumerate(zip(doc["offers"], doc["marks"], strict=True)):
        candidate = record["challenger"]
        _check(_name(candidate) and candidate not in seen)
        seen.add(candidate)
        if i == 0:
            orders = doc["planned"]
        else:
            base, previous = saved
            orders = [
                _swap(order, labels, old, mark)
                for order, old, mark in zip(base, previous, marks, strict=True)
            ]
        for order, mark in zip(orders, marks, strict=True):
            coverage = [0] * (count + 1)
            for item in order[:depth]:
                coverage[labels[item]] += 1
            _check(coverage[mark] == min(coverage[:count]))

        new = {}
        before = len(known)

        def ask(keys):
            ids = keys.tolist()
            _check(all(item not in new for item in ids))
            missing = [item for item in ids if item not in known]
            known.update(zip(missing, read(incumbent, missing), strict=True))
            values = read(candidate, ids)
            new.update(zip(ids, values, strict=True))
            return np.array([[known[item] for item in ids], values], dtype=bool)

        audit = _paired(
            doc["sizes"],
            ask,
            None,
            tuple(np.asarray(row, dtype=np.int64) for row in orders),
            den=40 * n_offers,
        )
        _check(len(new) == audit.calls)
        promoted = audit.outcome == "ship"
        following = candidate if promoted else incumbent
        result = Offer(incumbent, candidate, audit, len(known) - before, following)
        _check(_encode(asdict(result)) == _encode(record))
        records.append(result)
        if not i or promoted or not doc["anchor"]:
            saved = orders, marks
        if promoted:
            known = new
        incumbent = following
    _check(next(paid, ()) == ())
    return tuple(records)


def _decode(data):
    # Do not expose IDs or answers from a malformed record in exception strings.
    try:
        _check(type(data) is bytes)
        doc = json.loads(data.decode("ascii"))
        _check(_encode(doc) == data)
        return _rebuild(doc)
    except (
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        ArithmeticError,
        RecursionError,
        StopIteration,
        RuntimeError,
    ):
        raise ValueError("invalid private audit receipt") from None


@dataclass(frozen=True, slots=True)
class LeastReceipt:
    """A trusted-only record of a completed private audit. Keep the bytes private."""

    offers: tuple[Offer, ...] = field(repr=False)
    _data: bytes = field(repr=False)

    def to_bytes(self):
        """Return the private transcript in canonical ASCII JSON. No I/O."""
        return self._data

    @classmethod
    def from_bytes(cls, data):
        """Load a private transcript only if the entire audit replays."""
        return cls(_decode(data), data)

    def replay(self):
        """Rebuild the plans, purchases, outcomes and promotions without a scorer."""
        records = _decode(self._data)
        _check(records == self.offers)
        return records
