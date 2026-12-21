"""Audit aggregate DataDecide replay tables and price matched workloads.

Run python scripts/checkpoint_stats.py RESULTS. The default requires the frozen
panel. Use --allow-partial for smoke tests, which never establish a claim.
The two input files are sufficient. Audit traces and model weights are unused.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from math import fsum
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.checkpoints import MIXES, REPS
from scripts.datadecide import SIZES, TASKS
from src.bounds import LOOKS, RISK_DEN
from src.releases import POLICIES, edges

SEED, RESAMPLES = 615005, 10_000
MODES = ("next", "anchor")
# Step counts and endpoints from the public archive manifests. A 51st
# checkpoint alone starts no billable five-checkpoint block.
EXPECTED = {
    **{f"1B-{s}": (28, 2500, 69369) for s in (2, 4, 5)},
    "750M-2": (51, 1250, 63589),
    **{f"750M-{s}": (23, 1250, 28257) for s in (14, 15)},
}
PANEL = {f"{m}-{run}": spec for m in MIXES for run, spec in EXPECTED.items()}
ASSUMPTIONS = {
    "unit": "One scored question. No dollar, token, latency or training-time equivalence.",
    "totals": "One pass, averaged over audit seeds. All pilot questions and errors count.",
    "reused": "Reference scores already exist for every comparison.",
    "cold": "Pay one census per distinct reference, shared within each nonempty anchor block.",
    "chain": "Pay the initial census and complete every candidate used as a later reference.",
    "chain_reused": "As chain, with a free first reference.",
    "chain_complete": "Also complete the terminal candidate in a cold chain. No savings remain.",
    "censoring": "Keep every available edge even after a block. No extrapolation beyond the "
    "last observed checkpoint. Only the terminal audit can save calls in a chain.",
    "weight": "Mean of within-trajectory fractional savings. Raw totals weight every edge.",
    "means": "mean_calls pools edges. trajectory_mean_calls weights runs equally among those "
    "with at least one matching edge. Conditional costs include only candidate calls.",
    "interval": "Paired percentile interval over whole trajectories sorted by run name. "
    "Shared seeds, questions and training data limit interpretation to this panel.",
    "bootstrap_seed": SEED,
    "bootstrap_resamples": RESAMPLES,
    "errors": "Observed conditional frequencies per audit. Empty classes are null. "
    "The per-candidate cap is not a simultaneous guarantee across a sequence.",
    "cap_per_direction": 1 / RISK_DEN,
    "early": "First ceiling-half of the ordered edges within each trajectory and cadence.",
    "worst": "Largest mean extra candidate calls versus uniform. Positive deltas cost more.",
}


def rows(path, numeric, labels):
    """Reject malformed tables before joining on the four-column comparison ID."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        ints = ("ref", "step", *numeric.split())
        if set(header) != {"run", "mode", *ints, *labels.split()} or len(set(header)) != len(
            header
        ):
            raise ValueError(f"bad header in {path.name}")
        for line, row in enumerate(reader, 2):
            if (
                None in row
                or not all(row.values())
                or not all(row[k].isascii() and row[k].isdigit() for k in ints)
            ):
                raise ValueError(f"malformed {path.name} line {line}")
            row.update({k: int(row[k]) for k in ints})
            key = tuple(row.pop(k) for k in ("run", "mode", "ref", "step"))
            run, mode, ref, step = key
            mix, size, seed = run.rsplit("-", 2)
            if (
                mix not in MIXES
                or size not in SIZES
                or not seed.isdecimal()
                or mode not in MODES
                or not 0 < ref < step
            ):
                raise ValueError(f"invalid edge {key}")
            yield key, row


def read_panel(folder, allow_partial):
    """Check both gates from task counts, paired denominators and chronological coverage."""
    tasks = defaultdict(dict)
    widths, scores = {}, {}
    for key, row in rows(folder / "outcomes.csv", "n correct lost recovered", "task"):
        run, mode, ref, step = key
        task = row["task"]
        n, old, lost, won = (row[k] for k in ("n", "correct", "lost", "recovered"))
        if task in tasks[key] or widths.setdefault(task, n) != n:
            raise ValueError(f"duplicate or resized task {key} {task}")
        if not (lost <= old <= n and won <= n - old and old > 3 * n // 100):
            raise ValueError(f"infeasible counts or inactive task {key} {task}")
        for i, count in ((ref, old), (step, old - lost + won)):
            if scores.setdefault((run, i, task), count) != count:
                raise ValueError(f"inconsistent checkpoint score {run} {i} {task}")
        tasks[key][task] = row

    events, timeline = {}, defaultdict(set)
    for key, data in sorted(tasks.items()):
        run, mode, ref, step = key
        if set(data) != set(widths):
            raise ValueError(f"incomplete tasks {key}")
        timeline[run].update((ref, step))
        old = sum(t["correct"] for t in data.values())
        loss = {k: t["lost"] - t["recovered"] for k, t in data.items()}
        failing = [k for k, t in data.items() if loss[k] > 3 * t["n"] // 100]
        gross = any(t["lost"] > t["correct"] // 20 for t in data.values())
        worst = max(sorted(data), key=lambda k: loss[k] / widths[k])
        events[key] = dict(
            run=run,
            mode=mode,
            ref=ref,
            step=step,
            n=sum(widths.values()),
            old=old,
            new=old - sum(loss.values()),
            truth="block" if failing else "ship",
            retention="block" if gross else "ship",
            worst_task=worst,
            worst_net_drop=loss[worst] / widths[worst],
            methods={},
        )
    expected = set()
    specs = {}
    for run, points in timeline.items():
        steps = sorted(points)
        specs[run] = (len(steps), steps[0], steps[-1])
        for mode in MODES:
            pairs = list(edges(steps, mode))
            for pos, (i, j) in enumerate(pairs):
                key = run, mode, steps[i], steps[j]
                expected.add(key)
                if key not in events:
                    raise ValueError(f"missing comparison {key}")
                events[key]["late"] = int(2 * pos >= len(pairs))
    if not events or set(events) != expected:
        raise ValueError("empty panel or invalid cadence")

    reps = set()
    numeric = "n late old new trials errors calls rounds p95"
    labels = "truth retention method"
    for key, row in rows(folder / "edges.csv", numeric, labels):
        method = row.pop("method")
        if key not in events or method not in POLICIES or method in events[key]["methods"]:
            raise ValueError(f"unmatched or duplicate method {key} {method}")
        event = events[key]
        if any(row.pop(k) != event[k] for k in ("n", "late", "old", "new", "truth", "retention")):
            raise ValueError(f"disagrees with census or cadence {key} {method}")
        r, calls, p = row["trials"], row["calls"], row["p95"]
        # The higher 95th percentile has index ceil(.95 * (r - 1)).
        j = (95 * (r - 1) + 99) // 100
        n = event["n"]
        # Every task is active on the first round, including on a block.
        field = "correct" if method in ("paired", "pooled") else "n"
        batch = LOOKS[0] if method == "fixed" else 64
        minimum = sum(min(batch, task[field]) for task in tasks[key].values())
        if not (
            1 <= r <= REPS
            and row["errors"] <= r
            and r <= row["rounds"] <= calls
            and minimum <= p <= n
            and j * minimum + (r - j) * p <= calls <= (j + 1) * p + (r - j - 1) * n
        ):
            raise ValueError(f"impossible audit totals {key} {method}")
        reps.add(r)
        event["methods"][method] = row
    if len(reps) != 1 or any(set(e["methods"]) != set(POLICIES) for e in events.values()):
        raise ValueError("incomplete policy panel or unequal repetitions")
    # The seed schedule depends on the pair, not its cadence. The first edge
    # of each block appears twice, so it supplies an internal replication.
    for key, event in events.items():
        run, mode, ref, step = key
        adjacent = run, "next", ref, step
        if (
            mode == "anchor"
            and adjacent in events
            and (tasks[key] != tasks[adjacent] or event["methods"] != events[adjacent]["methods"])
        ):
            raise ValueError(f"repeated pair disagrees {key}")
    repeats = reps.pop()
    if not allow_partial and (
        specs != PANEL
        or set(widths) != set(TASKS)
        or sum(widths.values()) != 13598
        or repeats != REPS
    ):
        raise ValueError("expected the full frozen panel and 32 repetitions")
    meta = dict(
        trajectories=len(specs),
        checkpoints=sum(s[0] for s in specs.values()),
        questions=sum(widths.values()),
        tasks=widths,
        repetitions=repeats,
        partial_mode=allow_partial,
    )
    return meta, list(events.values())


def mean(values):
    return fsum(values) / len(values) if values else None


def rates(subset, method):
    """Compute errors only over the class in which the error can occur."""
    records = [e["methods"][method] for e in subset]
    trials = sum(r["trials"] for r in records)
    errors = sum(r["errors"] for r in records)
    groups = defaultdict(list)
    for event, record in zip(subset, records, strict=True):
        groups[event["run"]].append(record["calls"] / record["trials"])
    return dict(
        edges=len(records),
        trials=trials,
        errors=errors,
        trajectories=len(groups),
        trajectory_mean_calls=mean([mean(v) for v in groups.values()]),
        rate=errors / trials if trials else None,
        affected_edges=sum(r["errors"] > 0 for r in records),
        max_errors_on_edge=max((r["errors"] for r in records), default=None),
        below_cap=RISK_DEN * errors < trials if trials else None,
        mean_calls=sum(r["calls"] for r in records) / trials if trials else None,
        mean_rounds=sum(r["rounds"] for r in records) / trials if trials else None,
    )


def describe(events, method):
    result = rates(events, method)
    result["by_truth"] = {
        t: rates([e for e in events if e["truth"] == t], method) for t in ("ship", "block")
    }
    result["by_half"] = {
        k: rates([e for e in events if e["late"] == i], method)
        for i, k in enumerate(("early", "late"))
    }
    for truth, name in (("block", "false_clear"), ("ship", "false_block")):
        result[name] = result["by_truth"][truth]
    return result


def price(events, method):
    """Price one ordered trajectory, retaining all seeds until normalization."""
    n = events[0]["n"]
    r = events[0]["methods"][method]["trials"]
    samples = sum(e["methods"][method]["calls"] for e in events)
    terminal = events[-1]["methods"][method]["calls"]
    references = len({e["ref"] for e in events})
    missing = (len(events) - 1) * n * r - (samples - terminal)
    scenarios = {"reused": (0, 0), "cold": (references * n, 0)}
    if events[0]["mode"] == "next":
        scenarios.update(
            chain=(n, missing),
            chain_reused=(0, missing),
            chain_complete=(n, missing + n * r - terminal),
        )
    return {
        name: dict(
            sampled_calls=samples / r,
            reference_calls=baseline,
            completion_calls=completion / r,
            total_calls=(samples + completion) / r + baseline,
            census_calls=baseline + n * len(events),
        )
        for name, (baseline, completion) in scenarios.items()
    }


def run_rows(events):
    """Pair methods inside a trajectory before averaging or resampling."""
    groups = defaultdict(list)
    for event in events:
        groups[event["run"]].append(event)
    for run, sequence in sorted(groups.items()):
        sequence.sort(key=lambda e: e["step"])
        mix, size, seed = run.rsplit("-", 2)
        costs = {m: price(sequence, m) for m in POLICIES}
        for m in POLICIES:
            for scenario, bill in costs[m].items():
                item = dict(
                    run=run,
                    mode=sequence[0]["mode"],
                    mixture=mix,
                    size=size,
                    seed=seed,
                    scenario=scenario,
                    method=m,
                    edges=len(sequence),
                    **bill,
                )
                bases = {"census": bill["census_calls"]}
                bases.update(
                    {
                        base: costs[base][scenario]["total_calls"]
                        for base in ("fixed", "uniform", "paired", "pooled")
                    }
                )
                for base, comparator in bases.items():
                    delta = bill["total_calls"] - comparator
                    item[f"delta_vs_{base}"] = delta
                    item[f"saving_vs_{base}"] = -delta / comparator if delta else 0.0
                yield item


def aggregate(items):
    """Estimate paired relative savings with a common trajectory bootstrap."""
    draws = np.random.default_rng(SEED).integers(len(items), size=(RESAMPLES, len(items)))
    result = dict(trajectories=len(items), edges=sum(i["edges"] for i in items))
    for k in (
        "sampled_calls",
        "reference_calls",
        "completion_calls",
        "total_calls",
        "census_calls",
    ):
        result[k] = fsum(i[k] for i in items)
    result["mean_calls_per_edge"] = result["total_calls"] / result["edges"]
    result["trajectory_mean_calls_per_edge"] = mean([i["total_calls"] / i["edges"] for i in items])
    for base in ("uniform", "fixed", "census", "paired", "pooled"):
        values = [i[f"saving_vs_{base}"] for i in items]
        result[f"saving_vs_{base}"] = mean(values)
        result[f"delta_vs_{base}"] = fsum(i[f"delta_vs_{base}"] for i in items)
        trajectory_means = np.asarray(values)[draws].mean(axis=1)
        result[f"ci95_vs_{base}"] = np.quantile(trajectory_means, [0.025, 0.975]).tolist()
    result["trajectories_beating_uniform"] = sum(i["delta_vs_uniform"] < 0 for i in items)
    return result


def contrasts(events):
    """Keep the entire ranked table, including ties and any erroneous decisions."""
    result = []
    for e in events:
        record = {k: v for k, v in e.items() if k != "methods"}
        record["trials"] = e["methods"]["routed"]["trials"]
        for method in POLICIES:
            stats = e["methods"][method]
            record[f"{method}_calls"] = stats["calls"] / stats["trials"]
            record[f"{method}_errors"] = stats["errors"]
        record["delta_vs_uniform"] = record["routed_calls"] - record["uniform_calls"]
        record["saving_vs_uniform"] = -record["delta_vs_uniform"] / record["uniform_calls"]
        result.append(record)
    return sorted(result, key=lambda r: (-r["delta_vs_uniform"], r["run"], r["step"]))


def claim_checks(primary, by_size, method, eligible):
    """Apply strict inequalities. Both error classes must actually be observed."""
    checks = dict(
        primary_full_panel=eligible,
        saving_above_3pct=primary["saving_vs_uniform"] > 0.03,
        lower_above_zero=primary["ci95_vs_uniform"][0] > 0,
        both_sizes_improve=all(s in by_size and by_size[s]["saving_vs_uniform"] > 0 for s in SIZES),
        false_clear_below_cap=method["false_clear"]["below_cap"] is True,
        false_block_below_cap=method["false_block"]["below_cap"] is True,
    )
    return dict(substantial=all(checks.values()), checks=checks)


def report_mode(events, partial):
    """Separate statistical claims about candidate calls from accounting sensitivities."""
    mode = events[0]["mode"]
    methods = {m: describe(events, m) for m in POLICIES}
    runs = list(run_rows(events))
    paired = contrasts(events)
    scenarios = sorted({r["scenario"] for r in runs})
    costs = {
        s: {
            m: aggregate([r for r in runs if r["scenario"] == s and r["method"] == m])
            for m in POLICIES
        }
        for s in scenarios
    }
    scenario = "reused" if mode == "next" else "cold"
    primary = costs[scenario]["routed"]
    routed = [r for r in runs if r["scenario"] == scenario and r["method"] == "routed"]
    by_size = {
        s: aggregate([r for r in routed if r["size"] == s])
        for s in sorted({r["size"] for r in routed})
    }
    mixes = sorted({r["mixture"] for r in routed})
    by_mix = {m: aggregate([r for r in routed if r["mixture"] == m]) for m in mixes}
    leave_out = {
        m: aggregate([r for r in routed if r["mixture"] != m]) for m in mixes if len(mixes) > 1
    }
    report = dict(
        edges=len(events),
        net_blocks=sum(e["truth"] == "block" for e in events),
        retention_blocks=sum(e["retention"] == "block" for e in events),
        net_only=sum(e["truth"] == "block" and e["retention"] == "ship" for e in events),
        retention_only=sum(e["retention"] == "block" and e["truth"] == "ship" for e in events),
        net_blocks_with_nondecreasing_accuracy=sum(
            e["truth"] == "block" and e["new"] >= e["old"] for e in events
        ),
        methods=methods,
        costs=costs,
        comparison_scenario=scenario,
        by_size=by_size,
        by_mixture=by_mix,
        leave_one_out=leave_out,
        worst=paired[0],
        worst_relative=min(paired, key=lambda r: r["saving_vs_uniform"]),
        worst_run=min(routed, key=lambda r: r["saving_vs_uniform"]),
        edges_costing_more=sum(r["delta_vs_uniform"] > 0 for r in paired),
        edges_costing_less=sum(r["delta_vs_uniform"] < 0 for r in paired),
        claim=claim_checks(primary, by_size, methods["routed"], mode == "next" and not partial),
    )
    if mode == "next":
        report["completion"] = {
            name: {
                "saving_vs_uniform": costs[name]["routed"]["saving_vs_uniform"],
                "saving_vs_census": costs[name]["routed"]["saving_vs_census"],
                "advantage_over_uniform": costs[name]["routed"]["saving_vs_uniform"] > 0,
                "clears_cost_threshold": (
                    costs[name]["routed"]["saving_vs_uniform"] > 0.03
                    and costs[name]["routed"]["ci95_vs_uniform"][0] > 0
                ),
            }
            for name in ("reused", "chain_reused", "chain", "chain_complete")
        }
    return report, runs, paired


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(folder, *, allow_partial=False):
    """Validate both inputs before writing any derived tables."""
    folder = Path(folder)
    meta, events = read_panel(folder, allow_partial)
    summary = dict(panel=meta, assumptions=ASSUMPTIONS)
    runs, paired = [], []
    for mode in MODES:
        report, items, contrasts_ = report_mode(
            [e for e in events if e["mode"] == mode], allow_partial
        )
        summary[mode] = report
        runs.extend(items)
        paired.extend(contrasts_)
    text = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False)
    write_csv(folder / "runs.csv", runs)
    write_csv(folder / "counterexamples.csv", paired)
    (folder / "summary.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--allow-partial", action="store_true", help="Allow smaller fixtures and suppress claims."
    )
    args = parser.parse_args()
    summary = summarize(args.results, allow_partial=args.allow_partial)
    for mode in MODES:
        report = summary[mode]
        primary = report["costs"][report["comparison_scenario"]]["routed"]
        print(
            mode,
            report["edges"],
            "edges, routed saving vs uniform",
            f"{primary['saving_vs_uniform']:.2%}",
            primary["ci95_vs_uniform"],
        )
