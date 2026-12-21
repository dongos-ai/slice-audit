"""Charge every purchased item while recovering one or all historical order prices.

The optimizer sees only committed Record rows and a measured scorer callback.
All histories already have full checkpoint archives. These are replay costs.
"""

import argparse
from bisect import bisect_right
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path

import numpy as np

from scripts.acquisition_price import price
from src.acquisition import acquire
from src.learn_order import learn_order
from src.record_session import RecordOffer
from verify_censored import history
from verify_peaks import ORDER, SIZES, plain, read, require


def restore(log, sources):
    """Rebuild only the observed trajectory. Include the initial charge once."""
    result = []
    for run, (name, steps, _) in zip(log, sources, strict=True):
        models = run["models"]
        require(run["name"] == name and models == list(map(str, steps)), "wrong trajectory")
        incumbent = models[0]
        path = []
        for challenger, entry in zip(models[1:], run["offers"], strict=True):
            paid, q, costs, first = entry
            if first is None:
                incumbent = challenger
            row = RecordOffer(
                challenger,
                "ship" if first is None else "block",
                incumbent,
                first,
                paid,
                tuple(costs),
            )
            path.append((row, tuple(q)))
        result.append(tuple(path))
    return tuple(result)


class Meter:
    """Reads are disjoint, sequential, whole batches, and stop at the vote."""

    def __init__(self, sizes, logger, histories, sources, batch=64):
        self.offsets = tuple(accumulate(sizes, initial=0))
        self.batch = batch
        self.allowed = {}
        self.bits = {}
        self.depths = {}
        self.paid = self.calls = 0
        self.digest = sha256()
        for r, (path, (_, steps, hits)) in enumerate(zip(histories, sources, strict=True)):
            require(len(steps) == len(hits), "missing model answers")
            for (offer, hurdles), bits in zip(path, hits[1:], strict=True):
                stop = offer.failed_task
                if stop is None:
                    continue
                self.bits[r, offer.challenger] = bits
                for t in logger[logger.index(stop) + 1 :]:
                    if hurdles[t] > 0:
                        self.allowed[r, offer.challenger, t] = hurdles[t]

    def __call__(self, run, model, ids):
        require(
            isinstance(ids, np.ndarray)
            and ids.ndim == 1
            and 1 <= len(ids) <= self.batch
            and ids.dtype.kind in "iu",
            "invalid scorer request",
        )
        start, width = int(ids[0]), len(ids)
        t = bisect_right(self.offsets, start) - 1
        key = (run, model, t)
        require(key in self.allowed, "request outside a skipped, positive-hurdle task")
        q = self.allowed[key]
        offset, end = self.offsets[t : t + 2]
        depth, hits = self.depths.get(key, (0, 0))
        require(hits < q <= hits + end - offset - depth, "request after decisive prefix")
        require(
            start == offset + depth
            and width == min(self.batch, end - start)
            and np.array_equal(ids, np.arange(start, start + width)),
            "skipped, repeated or partial batch",
        )
        answers = self.bits[run, model][start : start + width]
        require(
            len(answers) == width and answers.count(0) + answers.count(1) == width,
            "invalid score",
        )
        self.depths[key] = (depth + width, hits + answers.count(1))
        receipt = [run, model, start, width, "".join(map(str, answers))]
        self.digest.update((json.dumps(receipt, separators=(",", ":")) + "\n").encode("utf8"))
        self.paid += width
        self.calls += 1
        return np.frombuffer(answers, dtype=np.bool_)

    def verify(self, expected):
        for key, (depth, hits) in self.depths.items():
            q = self.allowed[key]
            t = key[-1]
            n = self.offsets[t + 1] - self.offsets[t]
            require(hits >= q or hits + n - depth < q, "unfinished acquisition")
        require(self.paid == expected, "unbilled answers")


def run(root, logger, panel, out):
    data = read(root / "censored" / f"{logger}-{panel}.json.gz")
    order = ORDER[::-1] if logger == "large" else ORDER
    entries = data.pop("runs")
    require(
        plain(data) == plain(dict(sizes=SIZES, order=order, panel=panel, batch=64)),
        "wrong logger",
    )
    sources = [(name, steps, hits) for name, _, _, steps, hits, _ in history(root, panel)]
    logs = restore(entries, sources)
    meter = Meter(SIZES, order, logs, sources)
    result = learn_order(SIZES, order, logs, meter)
    meter.verify(result.extra)
    proof = dict(
        logger=logger,
        panel=panel,
        order=result.order,
        total=result.total,
        extra=result.extra,
        rounds=result.rounds,
        calls_sha256=meter.digest.hexdigest(),
    )
    # Compare with a separate acquisition. Do not reuse any observations in
    # either direction or add the bills of the two alternative experiments.
    full = Meter(SIZES, order, logs, sources)
    cheapest = actual = worst = original = optimum = 0
    for r, path in enumerate(logs):
        for entry, thresholds in path:
            dry = acquire(SIZES, order, entry, thresholds)
            exact = acquire(SIZES, order, entry, thresholds, lambda model, ids: full(r, model, ids))
            require(dry.best == exact.best and dry.worst == exact.worst, "bounds changed")
            cheapest += dry.best
            actual += exact.actual
            worst += dry.worst
            original += exact.price(order)
            optimum += exact.price(result.order)
    full.verify(actual)
    check = price(SIZES, order, sources, entries)
    require(
        (cheapest, actual, worst, original)
        == tuple(check[k] for k in ("cheapest", "actual", "worst", "seen"))
        and meter.depths.items() <= full.depths.items()
        and len(full.depths) == check["skipped"]
        and optimum == result.total,
        "independent acquisition did not reconcile",
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{logger}-{panel}.json").open("x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(proof, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(
        logger,
        panel,
        "rounds",
        len(result.rounds),
        "order",
        result.order,
        "bill",
        result.total,
        "purchased",
        meter.paid,
        "vs all",
        actual,
        "cells",
        len(meter.depths),
        "/",
        len(full.depths),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()):
        p.error("choose a new output outside the published results")
    for panel in ("fit", "test"):
        for logger in ("large", "small"):
            run(args.root, logger, panel, args.out)
