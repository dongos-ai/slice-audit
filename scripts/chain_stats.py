"""Independent replay of cache charges and chain-level inference from paid depths."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.chains import TASKS, REPS, METHODS, inputs, csv_rows, write
from src.chain import replay_seed


def prefix_floor(depths):
    """Lower bound on cost given empirical marginals, with all orders free to overlap."""
    x = np.asarray(depths)
    if x.ndim != 3 or x.dtype.kind not in "iu" or x.size == 0 or np.any(x < 0):
        raise ValueError("expected nonnegative integer depths [rep,edge,task]")
    sorted_depths = np.sort(x, axis=0)
    outside = x[:, 0].sum() + x[:, -1].sum()
    inside = np.maximum(sorted_depths[:, :-1], sorted_depths[:, 1:]).sum()
    return int(outside + inside)


def cache_charges(orders, depths, previous, batch=64):
    """Reconstruct exact misses, callbacks and reloads from task prefixes.

    All active tasks advance once per synchronized round. If the reference
    needs work after round 0 we must swap back and forth on a single slot.
    Between two comparisons the prior candidate is already resident.
    """
    rounds = (max(depths) + batch - 1) // batch
    missing_rounds = set()
    paid = 0
    masks = []
    for g, (order, n) in enumerate(zip(orders, depths, strict=True)):
        prefix = order[:n]
        mask = np.zeros(len(order), bool)
        mask[prefix] = True
        masks.append(mask)
        if previous is None:
            paid += n
            missing_rounds.update(range((n + batch - 1) // batch))
        else:
            fresh = np.flatnonzero(~previous[g][prefix])
            paid += len(fresh)
            # Only the first missing ID in each round causes a model switch.
            missing_rounds.update(np.unique(fresh // batch).tolist())
    loads = 1 + int(previous is None) + 2 * len(missing_rounds - {0})
    return masks, paid, rounds + len(missing_rounds), loads


def reconstruct(file, rows):
    path, mix, size, seed = file
    with np.load(path) as z:
        steps = list(map(str, z["steps"]))
        sizes = list(map(int, z["sizes"]))
        hits = z["hits"]
    n = sum(sizes)
    edges = len(steps) - 1
    counts = np.add.reduceat(hits.astype(np.int64), np.cumsum([0] + sizes[:-1]), axis=1)
    failures = np.any(counts[:-1] - counts[1:] > 3 * np.asarray(sizes) // 100, axis=1)
    truth = np.where(failures, "block", "ship")
    group = defaultdict(list)
    for row in rows:
        if (row["mixture"], row["size"], row["training_seed"]) != (mix, size, seed):
            raise ValueError("run metadata changed")
        group[row["policy"], int(row["rep"])].append(row)
    if set(group) != {(m, r) for m in METHODS for r in range(REPS)}:
        raise ValueError("incomplete policy or seed coverage")
    base = dict(
        run=path.stem,
        mixture=mix,
        size=size,
        edges=edges,
        blocked=int(failures.sum()),
        census=len(steps) * n,
        all_references=edges * n,
    )
    replicas = []
    costs = {}
    bounds = {}
    for method in METHODS:
        samples = []
        depths = []
        for r in range(REPS):
            order = sorted(group[method, r], key=lambda x: int(x["edge"]))
            if len(order) != edges:
                raise ValueError("missing comparison")
            calls = loads = paired = permits = blocks = 0
            previous = None
            path_depth = []
            for i, row in enumerate(order):
                d = tuple(int(row[t]) for t in TASKS)
                rounds = int(row["rounds"])
                decision = row["decision"]
                blocker = int(row["group"])
                if (
                    row["ref"] != steps[i]
                    or row["step"] != steps[i + 1]
                    or int(row["edge"]) != i
                    or row["truth"] != truth[i]
                    or decision not in ("block", "ship")
                    or row["reason"] not in ("wealth", "count")
                    or (decision == "ship" and blocker != -1)
                    or (decision == "block" and not 0 <= blocker < len(TASKS))
                    or any(
                        not 1 <= x <= s or (x % 64 and x != s)
                        for x, s in zip(d, sizes, strict=True)
                    )
                    or (max(d) + 63) // 64 != rounds
                    or (decision == "block" and (d[blocker] + 63) // 64 != rounds)
                ):
                    raise ValueError("invalid endpoint, decision or sample size")
                if i == 0 or method == "fresh":
                    sample_seed = replay_seed(path.stem, r, i if method == "fresh" else None)
                    orders = [
                        np.random.default_rng([sample_seed, g]).permutation(s)
                        for g, s in enumerate(sizes)
                    ]
                previous, misses, batches, swaps = cache_charges(orders, d, previous)
                # Verify deterministic witnesses directly from the observed
                # prefixes, without assuming a late census was actually used.
                total = np.asarray(
                    [
                        int(hits[i, start : start + n][used].sum())
                        - int(hits[i + 1, start : start + n][used].sum())
                        for start, n, used in zip(
                            np.cumsum([0] + sizes[:-1]), sizes, previous, strict=True
                        )
                    ]
                )
                left = np.asarray(sizes) - d
                threshold = 3 * np.asarray(sizes) // 100 + 1
                forced_block = total - left >= threshold
                forced_pass = total + left < threshold
                if decision == "ship":
                    possible = not forced_block.any()
                    certain = forced_pass.all()
                else:
                    possible = not forced_pass[blocker] and not forced_block[:blocker].any()
                    certain = forced_block[blocker]
                if not possible or certain != (row["reason"] == "count"):
                    raise ArithmeticError("incorrect deterministic stopping witness")
                candidate = sum(d)
                expected = dict(
                    reference=misses,
                    candidate=candidate,
                    reuse=candidate - misses,
                    submissions=batches,
                    loads=swaps,
                    paid=candidate + misses,
                )
                if any(int(row[k]) != v for k, v in expected.items()):
                    raise ArithmeticError(
                        f"inconsistent cache charges {path.stem} {method} {r} {i}"
                    )
                if (
                    method == "shared"
                    and i
                    and misses != sum(max(0, a - b) for a, b in zip(d, path_depth[-1]))
                ):
                    raise ArithmeticError("prefix charge disagreement")
                calls += candidate + misses
                paired += candidate
                loads += swaps
                permits += int(decision == "ship" and failures[i])
                blocks += int(decision == "block" and not failures[i])
                path_depth.append(d)
            if not calls <= base["census"] or loads < len(steps):
                raise ArithmeticError("impossible reuse or load count")
            depths.append(path_depth)
            samples.append(calls)
            replicas.append(
                dict(
                    **base,
                    rep=r,
                    policy=method,
                    paid=calls,
                    uncached=2 * paired,
                    loads=loads,
                    wrong_clear=permits,
                    wrong_block=blocks,
                )
            )
        bounds[method] = prefix_floor(depths)
        if not bounds[method] <= sum(samples):
            raise ArithmeticError("impossible cost below structural bound")
        costs[method] = np.asarray(samples, dtype=np.int64)
    shared, fresh = costs["shared"], costs["fresh"]
    report = dict(
        **base,
        shared=float(shared.mean()),
        fresh=float(fresh.mean()),
        effect=float(1 - shared.sum() / fresh.sum()),
        versus_full=float(1 - shared.mean() / base["census"]),
        versus_references=float(1 - shared.mean() / base["all_references"]),
        shared_floor=bounds["shared"] / REPS,
        overrun_reps=int(np.sum(shared > fresh)),
        worst_ratio=float(np.max(shared / fresh)),
    )
    return report, replicas


def effect(rows):
    x = np.array([r["effect"] for r in rows])
    means = np.random.default_rng(730101).choice(x, (10000, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975], method="linear")
    return dict(
        runs=len(rows),
        mean=float(x.mean()),
        lo=float(lo),
        hi=float(hi),
        positive=int((x > 0).sum()),
        versus_full=float(np.mean([r["versus_full"] for r in rows])),
        versus_references=float(np.mean([r["versus_references"] for r in rows])),
    )


def charges(rows):
    chains = len(rows)

    def total(key):
        return sum(r[key] for r in rows)

    a, b = total("census") - total("paid"), total("loads") - total("edges") - chains
    failed = sum(r["blocked"] > 0 for r in rows)
    passing = sum(r["blocked"] < r["edges"] for r in rows)
    wrong_clear = sum(r["wrong_clear"] > 0 for r in rows)
    wrong_block = sum(r["wrong_block"] > 0 for r in rows)
    return dict(
        chains=chains,
        chains_with_failures=failed,
        chains_with_passes=passing,
        chains_false_clear=wrong_clear,
        chains_false_block=wrong_block,
        chains_any_error=sum(r["wrong_clear"] + r["wrong_block"] > 0 for r in rows),
        false_clear=total("wrong_clear"),
        false_block=total("wrong_block"),
        failing_pairs=total("blocked"),
        passing_pairs=total("edges") - total("blocked"),
        paid=total("paid"),
        uncached=total("uncached"),
        loads=total("loads"),
        census=total("census"),
        minimum_loads=total("edges") + chains,
        questions_per_extra_load=a / b if b > 0 else None,
        errors_below_cap=bool(
            (not failed or 40 * wrong_clear < failed)
            and (not passing or 40 * wrong_block < passing)
        ),
    )


def summarize(src, out):
    rows = defaultdict(list)
    for r in csv_rows(out / "decisions.csv"):
        rows[r["run"]].append(r)
    files = inputs(src)
    if set(rows) != {a.stem for a, *_ in files}:
        raise ValueError("unexpected runs")
    runs = []
    totals = []
    for f in files:
        summary, reps = reconstruct(f, rows[f[0].stem])
        runs.append(summary)
        totals.extend(reps)
    write(out / "runs.csv", runs)
    write(out / "replications.csv", totals)
    groups = {
        k: {
            value: effect([r for r in runs if r[k] == value])
            for value in sorted({r[k] for r in runs})
        }
        for k in ("mixture", "size")
    }
    costs = {m: charges([r for r in totals if r["policy"] == m]) for m in METHODS}
    main = effect(runs)
    report = dict(
        overall=main,
        groups=groups,
        charges=costs,
        comparisons=sum(r["edges"] for r in runs),
        failures=sum(r["blocked"] for r in runs),
        overrun_reps=sum(r["overrun_reps"] for r in runs),
        worst_ratio=max(r["worst_ratio"] for r in runs),
        empirical_floor=sum(r["shared_floor"] for r in runs) * REPS,
        material=bool(
            main["lo"] > 0.05
            and all(r["mean"] > 0 for r in groups["mixture"].values())
            and main["versus_full"] > 0
            and costs["shared"]["errors_below_cap"]
        ),
    )
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    print("Shared orders vs fresh orders", main, "material", report["material"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    summarize(a.source, a.out)
