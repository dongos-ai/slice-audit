"""Reprice full transcript disclosure between groups on the incumbent panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import io
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.decisions import REPS, effect, evaluate, inventory, write

CONTROL = ("fresh", "shared", "limited")
METHODS = ("fresh", "pairs", "fours", "eights", "once", "shared", "limited")


def plan(offers):
    """Each pair holds the number of offers before each refresh and the RNG markers."""
    if offers < 1:
        raise ValueError("missing comparison")
    schedules = {}
    for name, length in zip(METHODS[:4], (1, 2, 4, 8), strict=True):
        starts = tuple(range(0, offers, length))
        schedules[name] = starts[1:], starts
    schedules["once"] = ((1,), (0, None)) if offers > 1 else ((), (0,))
    schedules["shared"] = (), (None,)
    schedules["limited"] = None
    return schedules


def one(job):
    path, _, _ = job
    with np.load(path, allow_pickle=False) as z:
        sizes = tuple(map(int, z["sizes"]))
        keys = tuple(map(str, z["steps"]))
        hits = dict(zip(keys, z["hits"], strict=True))
    return evaluate(sizes, keys, hits, path.stem, REPS, phases=plan(len(keys) - 1))


def summarize(work, oracle, paths, methods=METHODS):
    runs, metrics = [], {}
    for file, mix, size in work:
        local = [r for r in paths if r["run"] == file.stem]
        totals = {p: sum(r["paid"] for r in local if r["policy"] == p) for p in methods}
        for policy, paid in totals.items():
            runs.append(
                dict(
                    run=file.stem,
                    mixture=mix,
                    size=size,
                    policy=policy,
                    paid=paid,
                    fresh=totals["fresh"],
                    saving=1 - paid / totals["fresh"],
                )
            )
    for name in methods:
        rows = [r for r in paths if r["policy"] == name]
        sample = [r for r in runs if r["policy"] == name]
        savings = [r["saving"] for r in sample]
        stats = effect(sample, "saving")
        metrics[name] = dict(
            paths=len(rows),
            **{
                k: sum(r[k] for r in rows)
                for k in ("paid", "reuse", "false_clear", "false_block", "other_reference")
            },
            any_error=sum(r["false_clear"] + r["false_block"] > 0 for r in rows),
            wrong_final=sum(r["final"] != r["oracle_final"] for r in rows),
            **{k: stats[k] for k in ("mean", "lo", "hi")},
            min=min(savings),
            max=max(savings),
            wins=sum(x > 0 for x in savings),
        )
    return runs, dict(
        runs=len(work), checkpoints=len(oracle) + len(work), offers=len(oracle), policies=metrics
    )


def match(rows, prior, controls=CONTROL):
    """Require exact original controls, including all per-task stopping depths."""
    for row in rows:
        if row["policy"] in controls:
            old = next(prior, None)
            if old != {k: str(v) for k, v in row.items()}:
                raise ValueError(f"control mismatch for {row['run']}, {row['policy']}")


def original(stream, controls=CONTROL):
    return (r for r in csv.DictReader(stream) if r["policy"] in controls)


def publish(worker, methods, controls, description):
    """Compare each offer and complete path of common policies with the original archive."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("data", type=Path)
    p.add_argument("controls", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    a = p.parse_args()
    work, _ = inventory(a.data)
    a.out.mkdir(parents=True, exist_ok=True)
    oracle, paths = [], []
    with (
        gzip.open(a.controls / "offers.csv.gz", "rt", encoding="utf-8", newline="") as control,
        (a.out / "offers.csv.gz").open("wb") as raw,
        gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as z,
        io.TextIOWrapper(z, encoding="utf8", newline="") as f,
        ProcessPoolExecutor(a.workers) as pool,
    ):
        prior = original(control, controls)
        for k, (o, rows, pp) in enumerate(pool.map(worker, work)):
            match(rows, prior, controls)
            print(o[0]["run"], len(o), len(rows), flush=True)
            if not k:
                writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            oracle.extend(o)
            paths.extend(pp)
        if next(prior, None) is not None:
            raise ValueError("extra original offers")
    with (a.controls / "paths.csv").open(encoding="utf-8", newline="") as control:
        prior = original(control, controls)
        match(paths, prior, controls)
        if next(prior, None) is not None:
            raise ValueError("extra original paths")
    runs, summary = summarize(work, oracle, paths, methods)
    for name, rows in (("paths", paths), ("runs", runs)):
        with (a.out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            write(f, rows)
    (a.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    for k, r in summary["policies"].items():
        print(
            k,
            f"{r['paid']:,} scores",
            f"{r['mean']:.3%}",
            f"{r['wins']} runs strictly better than fresh",
            r["any_error"],
            "error paths",
        )


if __name__ == "__main__":
    publish(one, METHODS, CONTROL, __doc__)
