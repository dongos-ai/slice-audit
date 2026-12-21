"""Compare release policies with a persistent incumbent on a separate archive."""

import argparse
import csv
import gzip
import io
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.datadecide import TASKS
from scripts.decision_inputs import MIXES
from src.chain import replay_seed
from src.incumbent import audit_offers, audit_phases, _simulate
from src.releases import target_sets
from verify_trajectories import SUITE, TASKS as LAYOUT, SCHEDULE

POLICIES = ("fresh", "shared", "limited", "oracle_fresh", "oracle_shared")
REPS = 32


def write(f, rows):
    writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def inventory(root):
    """Keep every available nonzero step, and report deviations from the usual grids."""
    names = []
    schedule = []
    for mix in MIXES:
        with (root / (mix + ".csv")).open(newline="") as src:
            rows = list(csv.DictReader(src))
        if len(rows) != len(SCHEDULE) or {(r["size"], int(r["seed"])) for r in rows} != set(
            SCHEDULE
        ):
            raise ValueError("unexpected seed inventory")
        for r in rows:
            size, seed = r["size"], int(r["seed"])
            file = f"{mix}-{size}-{seed}.npz"
            if r["mixture"] != mix or r["file"] != file:
                raise ValueError("wrong model name")
            path = root / file
            with np.load(path) as z:
                steps = z["steps"]
                if (
                    r["identity"] != str(z["identity"])
                    or str(z["identity"]) != SUITE
                    or tuple(z["tasks"]) != TASKS
                    or tuple(z["sizes"]) != tuple(LAYOUT.values())
                    or int(r["items"]) != sum(LAYOUT.values())
                    or len(steps) != int(r["steps"])
                    or len(steps) < 2
                    or steps.dtype.kind not in "iu"
                    or steps[0] <= 0
                    or np.any(steps[1:] <= steps[:-1])
                    or steps[0] != int(r["first"])
                    or steps[-1] != int(r["last"])
                    or z["hits"].shape != (len(steps), sum(LAYOUT.values()))
                    or z["hits"].dtype.kind != "b"
                ):
                    raise ValueError("unexpected panel")
            _, first, last = SCHEDULE[size, seed]
            usual = set(range(first, last, first)) | {last}
            got = set(map(int, steps))
            schedule.append(
                dict(
                    run=path.stem,
                    steps=len(steps),
                    missing=sorted(usual - got),
                    extra=sorted(got - usual),
                )
            )
            names.append((path, mix, size))
    if {p.name for p in root.glob("*.npz")} != {p.name for p, _, _ in names}:
        raise ValueError("extra matrix")
    return sorted(names, key=lambda x: x[0].name), sorted(schedule, key=lambda x: x["run"])


def evaluate(sizes, keys, hits, run, reps, *, phases=None, coverage=None):
    """Charge the same scorer for incumbents, group restarts or label-word disclosures."""
    if phases is not None and coverage is not None:
        raise ValueError("choose one disclosure study")
    methods = coverage if coverage is not None else (POLICIES if phases is None else phases)
    n = sum(sizes)
    offers = len(keys) - 1

    @lru_cache(maxsize=None)
    def truth(old, new):
        return target_sets(sizes, hits[old]).vote(~hits[new])

    oracle = []
    incumbent = keys[0]
    for i, name in enumerate(keys[1:]):
        correct = truth(incumbent, name)
        oracle.append(dict(run=run, offer=i, ref=incumbent, step=name, truth=correct))
        if correct == "ship":
            incumbent = name
    final = incumbent
    decisions, paths = [], []
    for rep in range(reps):
        for policy in methods:
            method = policy.removeprefix("oracle_")
            schedule = phases[policy] if phases is not None else None
            if coverage is not None:
                markers = (None, *range(offers))
            elif schedule is None:
                markers = range(offers) if method == "fresh" else (None,)
            else:
                cuts, markers = schedule
            seeds = [replay_seed("release/" + run, rep, i) for i in markers]
            # Decoupled audit instrumentation. No state here can change the controller.
            seen = {key: np.zeros(n, bool) for key in keys}

            def score(model, ids):
                if seen[model][ids].any() or np.unique(ids).size != ids.size:
                    raise ArithmeticError("repeated purchase")
                seen[model][ids] = True
                return hits[model][ids]

            def choose(incumbent, bits):
                return keys[len(bits) + 1]

            if coverage is not None:
                records = coverage[policy](sizes, keys[0], offers, choose, score, seeds=seeds)
            elif schedule is not None:
                released = []
                boundaries_seen = []

                def disclose(group):
                    released.extend(group)
                    boundaries_seen.append(len(released))

                records = audit_phases(
                    sizes,
                    keys[0],
                    offers,
                    choose,
                    score,
                    boundaries=cuts,
                    disclose=disclose,
                    seeds=seeds,
                )
                if (
                    tuple(boundaries_seen) != cuts
                    or tuple(released) != records[: cuts[-1] if cuts else 0]
                ):
                    raise ArithmeticError("unexpected history disclosure")
            elif policy.startswith("oracle_"):
                records = _simulate(sizes, keys[0], offers, choose, score, method, seeds, truth)
            else:
                records = audit_offers(
                    sizes, keys[0], offers, choose, score, policy=method, seeds=seeds
                )
            actual = []
            for i, rec in enumerate(records):
                a = rec.audit
                actual.append(
                    dict(
                        run=run,
                        rep=rep,
                        policy=policy,
                        offer=i,
                        ref=rec.incumbent,
                        step=rec.challenger,
                        truth=truth(rec.incumbent, rec.challenger),
                        decision=a.outcome,
                        group=a.group,
                        reason=a.reason,
                        rounds=a.rounds,
                        reference=rec.reference_misses,
                        candidate=a.calls,
                        paid=rec.paid,
                        reuse=rec.reused,
                        **dict(zip(LAYOUT, a.depths, strict=True)),
                    )
                )
            decisions.extend(actual)
            paid = sum(r["paid"] for r in actual)
            if sum(int(v.sum()) for v in seen.values()) != paid:
                raise ArithmeticError("inconsistent charge counter")
            p = dict(
                run=run,
                rep=rep,
                policy=policy,
                offers=offers,
                census=n * len(keys),
                paid=paid,
                reuse=sum(r["reuse"] for r in actual),
                false_clear=sum(r["decision"] == "ship" and r["truth"] == "block" for r in actual),
                false_block=sum(r["decision"] == "block" and r["truth"] == "ship" for r in actual),
                other_reference=sum(
                    r["ref"] != o["ref"] for r, o in zip(actual, oracle, strict=True)
                ),
                final=records[-1].next_incumbent,
                oracle_final=final,
            )
            if policy.startswith("oracle_") and (p["other_reference"] or p["final"] != final):
                raise ArithmeticError("counterfactual path drift")
            if not (p["false_block"] or p["false_clear"]) and (
                p["other_reference"] or p["final"] != final
            ):
                raise ArithmeticError("drift without an error")
            paths.append(p)
    return oracle, decisions, paths


def one(job):
    path, mix, size = job
    with np.load(path) as z:
        sizes = tuple(map(int, z["sizes"]))
        keys = tuple(map(str, z["steps"]))
        hits = dict(zip(keys, z["hits"], strict=True))
    return evaluate(sizes, keys, hits, path.stem, REPS)


def effect(runs, field):
    vals = np.array([r[field] for r in runs])
    pos = np.random.default_rng(904103).integers(0, len(vals), size=(10000, len(vals)))
    lo, hi = np.quantile(vals[pos].mean(1), [0.025, 0.975])

    def split(key):
        return {
            x: float(np.mean([r[field] for r in runs if r[key] == x]))
            for x in sorted({r[key] for r in runs})
        }

    return dict(
        mean=float(vals.mean()),
        lo=float(lo),
        hi=float(hi),
        by_size=split("size"),
        by_mixture=split("mixture"),
    )


def aggregate(work, oracle, paths):
    runs = []
    for p, mix, size in work:
        local = [r for r in paths if r["run"] == p.stem]
        costs = {k: sum(r["paid"] for r in local if r["policy"] == k) for k in POLICIES}
        exact = [r for r in oracle if r["run"] == p.stem]
        longest = max(
            [0]
            + [
                sum(1 for _ in b)
                for a, b in groupby(exact, key=lambda r: r["truth"])
                if a == "block"
            ]
        )
        runs.append(
            dict(
                run=p.stem,
                mixture=mix,
                size=size,
                steps=len(exact) + 1,
                blocks=sum(r["truth"] == "block" for r in exact),
                longest=longest,
                live=1 - costs["shared"] / costs["fresh"],
                forced=1 - costs["oracle_shared"] / costs["oracle_fresh"],
                **costs,
            )
        )
    checkpoints = sum(r["steps"] for r in runs)
    policies = {}
    for name in POLICIES:
        rows = [r for r in paths if r["policy"] == name]
        policies[name] = dict(
            paths=len(rows),
            **{
                k: sum(r[k] for r in rows)
                for k in ("paid", "reuse", "false_clear", "false_block", "other_reference")
            },
            any_error=sum(r["false_clear"] + r["false_block"] > 0 for r in rows),
            wrong_final=sum(r["final"] != r["oracle_final"] for r in rows),
        )
    live, forced = effect(runs, "live"), effect(runs, "forced")
    material = (
        live["lo"] > 0.05
        and forced["lo"] > 0.05
        and min(live["by_mixture"].values()) > 0
        and policies["shared"]["paid"] < REPS * checkpoints * sum(LAYOUT.values())
        and all(40 * policies[k]["any_error"] < policies[k]["paths"] for k in POLICIES[:3])
    )
    return runs, dict(
        runs=len(runs),
        checkpoints=checkpoints,
        offers=len(oracle),
        oracle_blocks=sum(r["blocks"] for r in runs),
        longest_rejection_streak=max(r["longest"] for r in runs),
        policies=policies,
        live=live,
        forced=forced,
        material=material,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    a = p.parse_args()
    work, schedule = inventory(a.data)
    oracle, paths = [], []
    a.out.mkdir(parents=True, exist_ok=True)
    with (
        (a.out / "offers.csv.gz").open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as z,
        io.TextIOWrapper(z, encoding="utf8", newline="") as f,
    ):
        with ProcessPoolExecutor(a.workers) as pool:
            for k, (o, rows, pp) in enumerate(pool.map(one, work)):
                print(o[0]["run"], len(o), len(rows), flush=True)
                if not k:
                    writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                oracle.extend(o)
                paths.extend(pp)
    runs, summary = aggregate(work, oracle, paths)
    for name, rows in (("census", oracle), ("paths", paths), ("runs", runs)):
        with (a.out / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            write(f, rows)
    for name, obj in (("summary", summary), ("schedule", schedule)):
        (a.out / (name + ".json")).write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
