"""Generate the offline replacement screen after replaying all sampled decisions."""

import argparse
import gzip
from itertools import chain
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.scale_pairing import compare
from verify_trajectories import require, unique_fields
import verify_scale as check


def overlap(uniform, routed, n):
    """Task-indexed membership. Do not treat cross-trial overlap as cache hits."""
    mask = [0] * n
    for bit, run in enumerate((uniform, routed)):
        ids = list(chain.from_iterable(run["batches"]))
        require(len(set(ids)) == len(ids) == run["questions"], "question count or uniqueness")
        for i in ids:
            require(type(i) is int and 0 <= i < n, "invalid question")
            mask[i] |= 1 << bit
    return "".join(".URB"[x] for x in mask)


def model_trials(size, entries, reference, candidate):
    records = []
    require(len(entries) == 9, "three complete rotations")
    for rep in range(3):
        u, r = (entries[rep, key] for key in ("uniform", "routed"))
        p = compare(size, rep, u, r, reference, candidate)
        mask = overlap(u, r, len(reference))
        require(
            mask.count("B") == p.both
            and mask.count("R") == p.extra
            and mask.count("U") == p.avoided,
            "overlap",
        )
        fields = ("seconds", "questions", "choices", "decision")
        row = {m: {k: entries[rep, m][k] for k in fields} for m in check.METHODS}
        records.append(
            dict(
                flips=p.flips,
                split=p.split,
                same=p.same_batches,
                shared=p.both,
                bothPrefix=p.prefix,
                mask=mask,
                **row,
            )
        )
    return records


def dataset(root):
    root = Path(root)
    report = check.verify(root, exact=True)
    prior, truth, choices, meta = check.calibration(root / "arc")
    models = []
    for size in check.SIZES:
        with gzip.open(root / "scale" / (size + ".json.gz"), "rt", encoding="utf8") as f:
            data = json.load(f, object_pairs_hook=unique_fields)
        check.identity(data, size, check.pins()[size], meta)
        pred = check.predictions(data, choices)
        current = bytes(x == y for x, y in zip(pred, truth, strict=True))
        result = check.score(prior, current)
        require(result == report["models"][size], "recomputed task scores")
        measured = check.timed(data, choices, prior, current, result["decision"])
        models.append(dict(size=size, **result, reps=model_trials(size, measured, prior, current)))

    rates = {}
    for key, row in report["methods"].items():
        rates[key] = {k: row[k] for k in ("false_clear", "false_block", "error_screens")}
        rates[key]["wrong_selection"] = len(row["wrong_reps"])
    totals = [
        {key: sum(m["reps"][rep][key]["seconds"] for m in models) for key in check.METHODS}
        for rep in range(3)
    ]
    for key, table in report["timing"]["all"].items():
        method, base = key.split("/")
        require(table["savings"] == [1 - x[method] / x[base] for x in totals], "unpaired timings")
    draws = {key: row["draws"] for key, row in report["methods"].items()}
    return dict(
        reference=report["reference"],
        smallest=report["smallest"],
        models=models,
        rates=rates,
        totals=totals,
        draws=draws,
    )


def render(data):
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    require(page.count("__DATA__") == 1, "single template slot")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return page.replace("__DATA__", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_bytes(render(dataset(args.root)).encode("utf8"))
