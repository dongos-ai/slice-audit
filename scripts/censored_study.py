"""Replay the two historical logging orders and emit only committed Record data.

The fit command accepts one training log. It never opens any correctness
array, transfer receipt, fitted-order file or complete training response.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from src.record_session import RecordOffer, RecordSession
from src.task_order import _orders


def collect(root, panel, logger):
    from verify_ordering import inputs, manifest, p, plain, sealed
    from verify_peaks import require

    if panel == "fit":
        runs = [
            run
            for folder, mixes in (("decision_inputs", p.v.MIXTURES), ("peak_inputs", p.NEW_MIXES))
            for run in p.panel_runs(root / folder, mixes)
        ]
        require(plain(manifest(runs)) == plain(sealed()["runs"]), "wrong training inputs")
    else:
        runs, _ = inputs(root / "ordering_inputs")

    order = p.ORDER if logger == "small" else p.ORDER[::-1]
    records = []
    for name, _, _, steps, hits, _ in sorted(runs):
        keys = list(map(str, steps))
        responses = {
            k: np.frombuffer(row, dtype=np.bool_) for k, row in zip(keys, hits, strict=True)
        }
        session = RecordSession(p.SIZES, keys[0], suite=name, task_order=order, batch=64)
        log = []
        billed = 0

        def score(model, ids):
            nonlocal billed
            billed += len(ids)
            return responses[model][ids]

        for challenger in keys[1:]:
            offer = session.offer(challenger, score)
            require(session.paid == billed, name + " ledger drift")
            log.append((offer.paid, session.thresholds, offer.depths, offer.failed_task))
        records.append(dict(name=name, models=keys, offers=log))
    return dict(panel=panel, sizes=p.SIZES, order=order, batch=64, runs=records)


def summarize(log):
    from src.censored_order import CensoredOrder

    sizes = tuple(log["sizes"])
    order = tuple(log["order"])
    model = CensoredOrder(sizes, order, batch=log["batch"])
    # A deliberately wrong imputation treats all unvisited tasks as free passes.
    counts = [0] * len(sizes)
    charges = {}
    for run in log["runs"]:
        incumbent = run["models"][0]
        for challenger, row in zip(run["models"][1:], run["offers"], strict=True):
            bill, thresholds, depths, failed = row
            if failed is None:
                incumbent = challenger
            else:
                counts[failed] += 1
                vec = charges.setdefault(1 << failed, [0] * len(sizes))
                for t, n in enumerate(depths):
                    vec[t] += n
            decision = "ship" if failed is None else "block"
            entry = RecordOffer(challenger, decision, incumbent, failed, bill, tuple(depths))
            model.add(entry, tuple(thresholds))
    return model, _orders(counts, charges)[0]


def fit(log):
    if log["panel"] != "fit":
        raise ValueError("only the training log is eligible")
    obj, naive = summarize(log)
    plans = dict(robust=obj.fit(), preserve=obj.fit(preserve=True), naive=naive)
    return dict(plans=plans, prices={name: obj.price(order) for name, order in plans.items()})


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def write(path, data):
    raw = (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode(
        "ascii"
    )
    with path.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    c = cmds.add_parser("collect")
    c.add_argument("root", type=Path)
    c.add_argument("panel", choices=("fit", "test"))
    c.add_argument("logger", choices=("large", "small"))
    c.add_argument("out", type=Path)
    f = cmds.add_parser("fit")
    f.add_argument("log", type=Path)
    f.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        result = collect(args.root, args.panel, args.logger)
        print(
            args.panel,
            args.logger,
            len(result["runs"]),
            "logs,",
            sum(len(r["offers"]) for r in result["runs"]),
            "offers",
        )
    else:
        result = fit(read(args.log))
        print(result)
    write(args.out, result)


if __name__ == "__main__":
    main()
