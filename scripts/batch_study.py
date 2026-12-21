"""Reprice every order after one batch and archive the exact sequence of requests."""

import argparse
from bisect import bisect_right
import gzip
from pathlib import Path

from scripts.learn_study import Meter, restore
from src.batch_order import learn_batches
from verify_censored import history
from verify_peaks import ORDER, SIZES, plain, read, require


class Recorder(Meter):
    """The answers known at the end may include unfinished task prefixes."""

    def __init__(self, sizes, logging_order, paths, sources):
        super().__init__(sizes, logging_order, paths, sources)
        self.sequence = []
        self.offers = {
            (r, row.challenger): i
            for r, path in enumerate(paths)
            for i, (row, _) in enumerate(path)
        }

    def __call__(self, run, model, ids):
        bits = super().__call__(run, model, ids)
        task = bisect_right(self.offsets, int(ids[0])) - 1
        self.sequence.append((run, self.offers[run, model], task))
        if self.calls % 10000 == 0:
            print(self.calls, "calls so far", self.paid, "answers", flush=True)
        return bits


def run(root, logger, panel, out, *, priority="width", reconsider="batch"):
    data = read(root / "censored" / f"{logger}-{panel}.json.gz")
    order = ORDER[::-1] if logger == "large" else ORDER
    entries = data.pop("runs")
    require(
        plain(data) == plain(dict(sizes=SIZES, order=order, panel=panel, batch=64)),
        "wrong logger",
    )
    sources = [(name, steps, hits) for name, _, _, steps, hits, _ in history(root, panel)]
    logs = restore(entries, sources)
    meter = Recorder(SIZES, order, logs, sources)
    result = learn_batches(SIZES, order, logs, meter, priority=priority, reconsider=reconsider)
    require(result.extra == meter.paid and result.rounds == meter.calls, "unbilled prefix")
    proof = dict(
        logger=logger,
        panel=panel,
        order=result.order,
        total=result.total,
        extra=result.extra,
        calls_sha256=meter.digest.hexdigest(),
        requests=meter.sequence,
    )
    if (priority, reconsider) != ("width", "batch"):
        proof["policy"] = [priority, reconsider]
        out = out / (priority + "-" + reconsider)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{logger}-{panel}.json.gz").open("xb") as f:
        f.write(gzip.compress((plain(proof) + "\n").encode("ascii"), mtime=0))
    print(
        priority,
        reconsider,
        logger,
        panel,
        "order",
        result.order,
        "bill",
        result.total,
        "paid",
        meter.paid,
        "calls",
        meter.calls,
        "cells",
        len(meter.depths),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--logger", choices=("large", "small"))
    p.add_argument("--panel", choices=("fit", "test"))
    p.add_argument("--controls", action="store_true", help="cross priority with recheck frequency")
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()):
        p.error("choose a new output outside the published results")
    for panel in (args.panel,) if args.panel else ("fit", "test"):
        for logger in (args.logger,) if args.logger else ("large", "small"):
            run(args.root, logger, panel, args.out)
            if args.controls:
                for priority, interval in (
                    ("width", "vote"),
                    ("chronological", "vote"),
                    ("chronological", "batch"),
                ):
                    run(args.root, logger, panel, args.out, priority=priority, reconsider=interval)
