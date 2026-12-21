"""Replay failures on real tasks and expose the exact evidence at retirement."""

import argparse
import csv
import gzip
from pathlib import Path
import sys
import json
from fractions import Fraction
from collections import Counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.releases import target_sets
from src.profile import maximum, mass, support
from src.race import other_groups


def witness(a, b, k, at_least):
    """Profile by scanning A, then clamping the separately enumerated B mode.

    This slower route certifies the binary search and returns an explicit
    maximizing pair for a reviewer. Ties need only one witness.
    """
    b_min, b_max = b[2], b[0] - b[1] + b[2]
    mode = max(range(b_min, b_max + 1), key=lambda j: mass(*b, j))
    best, pair = 0, None
    for i in range(a[2], a[0] - a[1] + a[2] + 1):
        j = max(mode, k - i) if at_least else min(mode, k - i)
        if not b_min <= j <= b_max:
            continue
        product = mass(*a, i) * mass(*b, j)
        if product > best:
            best, pair = product, (i, j)
    if best != maximum(a, b, k, at_least):
        raise ArithmeticError("profile and independent scan disagree")
    return best, pair


def evidence(a, b, bad, pivot, prior, clear):
    num = weight = 0
    for i, j, m in support(a[0], b[0], bad, clear, pivot, prior):
        num += m * mass(*a, i) * mass(*b, j)
        weight += m
    maximum_null, pair = witness(a, b, bad if clear else bad - 1, clear)
    den = weight * maximum_null
    return (float(Fraction(num, den)) if den else None), pair


def walk(file, case):
    with np.load(file) as z:
        ref, new = [z["hits"][z["steps"].tolist().index(int(case[k]))] for k in ("ref", "step")]
        sizes, groups = z["sizes"], z["tasks"]
    wrong = ~new
    plan = target_sets(sizes, ref)
    batches = []

    def ask(idx):
        batches.append(idx.copy())
        return wrong[idx]

    record = plan.run("routed", ask, int(case["seed"]), detail=True)
    if (
        case["method"] != "routed"
        or record.calls != int(case["calls"])
        or record.rounds != int(case["rounds"])
        or record.outcome != case["outcome"]
        or record.reason != case["reason"]
        or record.group != int(case["task"])
        or record.outcome == plan.vote(wrong)
    ):
        raise ArithmeticError("cannot reconstruct error")
    active = []
    for g, s in enumerate(plan.groups):
        if record.outcome == "ship" and int(wrong[s].sum()) >= plan.targets[g]:
            active.append(g)
        elif record.outcome == "block" and record.group == g:
            active.append(g)
    pilot = batches[0]
    counts = []
    for idx in plan.groups:
        q = pilot[np.isin(pilot, idx)]
        counts.append((int(ref[q].sum()), int((ref[q] & wrong[q]).sum())))
    report = []
    for g in active:
        s = plan.groups[g]
        pivot = int((~ref[s]).sum())
        k = plan.targets[g]
        path = [x for x in record.checks if x["group"] == g]
        routed = path[0]["cell"] == -1
        weight = other_groups(counts)[g] if routed else None
        for event in path:
            a, b = event["a"], event["b"]
            for clear, tag in [(True, "clear"), (False, "block")]:
                event[tag + "_e"], event[tag + "_null"] = evidence(a, b, k, pivot, weight, clear)
        terminal = path[-1]
        key = "clear_e" if record.outcome == "ship" else "block_e"
        threshold = 40 if key == "clear_e" else 40 * len(plan.groups)
        if terminal[key] is None or terminal[key] < threshold:
            raise ArithmeticError("error cannot have a deterministic witness")
        report.append(
            dict(
                task=str(groups[g]),
                n=len(s),
                pivot=pivot,
                first_bad=k,
                errors=int(wrong[s].sum()),
                lost=int((ref[s] & wrong[s]).sum()),
                recovered=int((~ref[s] & new[s]).sum()),
                paired=routed,
                prior_bp=weight,
                threshold=threshold,
                checks=path,
            )
        )
    if not report:
        raise ArithmeticError("no active failing task")
    return dict(
        run=file.stem,
        mode=case["mode"],
        reference=int(case["ref"]),
        candidate=int(case["step"]),
        seed=int(case["seed"]),
        calls=record.calls,
        decision=record.outcome,
        tasks=report,
    )


def investigate(archive, folder):
    results = []
    for gz in sorted(folder.glob("*.csv.gz")):
        panel = archive / gz.name.removesuffix(".csv.gz")
        with (folder / "edges.csv").open() as f:
            truth = {
                (r["mode"], r["ref"], r["step"]): r["truth"]
                for r in csv.DictReader(f)
                if r["run"] == panel.name and r["method"] == "routed"
            }
        with gzip.open(gz, "rt") as f:
            for r in csv.DictReader(f):
                if (
                    r["method"] == "routed"
                    and r["outcome"] != truth[r["mode"], r["ref"], r["step"]]
                ):
                    results.append(walk(panel.with_name(panel.name + ".npz"), r))
    counts = Counter((x["mode"], x["decision"]) for x in results)
    if counts != Counter({("next", "ship"): 3, ("anchor", "ship"): 6, ("anchor", "block"): 1}):
        raise ArithmeticError("unexpected archive mismatch")
    (folder / "misses.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    print("All routed errors reconstructed", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    investigate(a.archive, a.folder)
