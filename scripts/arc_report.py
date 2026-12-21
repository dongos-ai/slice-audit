"""Recompute both gates, actual question costs and paired system checks on ARC."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from math import isclose, isfinite
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gate import bucketize, full, audit
from src.race import race
from src.releases import target_sets, POLICIES
from scripts.artifacts import STEPS
from scripts.weights import DERIVED as SOURCE_LOCK, validate


# Ordered questions, prompts, choices and keys from the two pinned test shards.
TEST_IDENTITY = "151020aa70687b2411efdd6e21bd75087ac0091e59d7d20f7e22a27d3f93c4f7"
TEST_GROUPS = ("ARC-Challenge", "ARC-Easy")
TEST_SIZES = (1172, 2376)
BENCH_POLICIES = ("uniform", "routed", "fixed", "census")
BENCH_SEEDS = (8100, 8101, 8102)
BENCH_STEP = 143000
HASH_KEYS = (
    "source_sha256",
    "parameters_sha256",
    "file_sha256",
    "export_sha256",
    "export_parameters_sha256",
)


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_json(path):
    def unique(pairs):
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ValueError(f"duplicate JSON field in {path.name}")
        return record

    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique)


def corrected_sources():
    """Reject partial locks and duplicate learned states, even across distant steps."""
    lock = read_json(SOURCE_LOCK)
    if not isinstance(lock, dict) or lock.keys() != set(map(str, STEPS)):
        raise ValueError("expected exactly the eight corrected checkpoint identities")
    counts = ("tensors", "parameters", "different_parameters")
    exports = {}
    for step, item in lock.items():
        if (
            not isinstance(item, dict)
            or item.keys() != {"revision", *HASH_KEYS, *counts}
            or any(type(item[k]) is not str for k in ("revision", *HASH_KEYS))
            or any(type(item[k]) is not int for k in counts)
        ):
            raise ValueError(f"invalid corrected weight record at step {step}")
        # Identical publisher exports must also have identical learned contents.
        contents = item["export_parameters_sha256"]
        if exports.setdefault(item["export_sha256"], contents) != contents:
            raise ValueError("conflicting learned states for the same publisher export")
    # This reads the two upstream metadata locks. It never loads model files.
    validate(lock)
    return lock


def panel(folder, step, sources=None):
    """Bind the exact answer-file bytes to the recorded corrected scoring run."""
    if sources is None:
        sources = corrected_sources()
    expected = sources[str(step)]
    meta = read_json(folder / f"step{step}.json")
    if not isinstance(meta, dict):
        raise ValueError(f"invalid step {step} scoring record")
    source = meta.get("source")
    if (
        meta.get("step") != step
        or meta.get("split") != "test"
        or meta.get("parameters") != expected["parameters"]
        or source != expected
        or any(type(source[k]) is not type(v) for k, v in expected.items())
    ):
        raise ValueError(f"step {step} differs from the corrected weight lock")
    # Hash and parse the very same bytes. ZIP container metadata is intentionally
    # part of this binding, even when two models happen to predict alike.
    answers = (folder / f"step{step}.npz").read_bytes()
    if sha256(answers).hexdigest() != meta.get("answers_sha256"):
        raise ValueError(f"step {step} answer digest mismatch")
    with np.load(BytesIO(answers), allow_pickle=False) as data:
        if len(set(data.files)) != len(data.files):
            raise ValueError(f"step {step} has duplicate answer arrays")
        a = {k: data[k] for k in data.files}
    n = sum(TEST_SIZES)
    if (
        not np.array_equal(a["sizes"], TEST_SIZES)
        or not np.array_equal(a["groups"], TEST_GROUPS)
        or not np.array_equal(a["identity"], TEST_IDENTITY)
        or ("step" in a and not np.array_equal(a["step"], step))
        or ("split" in a and not np.array_equal(a["split"], "test"))
    ):
        raise ValueError(f"step {step} does not match the ordered ARC test suite")
    if (
        any(a[k].shape != (n,) for k in ("truth", "pred", "choices", "risk"))
        or any(a[k].dtype.kind not in "iu" for k in ("truth", "pred", "choices", "sizes"))
        or a["risk"].dtype.kind != "f"
        or not np.isfinite(a["risk"]).all()
        or np.any(a["risk"] > 0)
        or np.any((a["choices"] < 2) | (a["choices"] > 8))
        or any(np.any((a[k] < 0) | (a[k] >= a["choices"])) for k in ("pred", "truth"))
    ):
        raise ValueError(f"invalid ARC predictions at step {step}")
    check_metadata(step, a, meta)
    a["meta"] = meta
    return a


def panels(data):
    sources = corrected_sources()
    arrays = {s: panel(data, s, sources) for s in STEPS}
    first = arrays[STEPS[0]]
    for b in arrays.values():
        for key in ("truth", "choices", "sizes", "groups", "identity"):
            if not np.array_equal(first[key], b[key]):
                raise ValueError(f"checkpoints disagree on {key}")
    return arrays


def replay(data, out):
    arrays = panels(data)
    first = arrays[STEPS[0]]
    n = len(first["pred"])
    groups = np.repeat(np.arange(len(first["sizes"])), first["sizes"])
    choices = first["choices"]
    comparisons = []
    logs = []
    for s, t in zip(STEPS, STEPS[1:]):
        a, b = arrays[s], arrays[t]
        ref = a["pred"] == a["truth"]
        wrong = b["pred"] != a["truth"]
        net = target_sets(a["sizes"], ref)
        sets = bucketize(groups, ref)
        identity = dict(reference=s, candidate=t, late=int(s >= 138000))
        truth = {"net": net.vote(wrong), "retention": full(sets, wrong)}
        for g, label in enumerate(a["groups"]):
            idx = groups == g
            old = int(ref[idx].sum())
            m = int(idx.sum())
            lost = int((ref[idx] & wrong[idx]).sum())
            won = int((~ref[idx] & ~wrong[idx]).sum())
            comparisons.append(
                dict(
                    **identity,
                    task=str(label),
                    n=m,
                    old=old,
                    lost=lost,
                    recovered=won,
                    new=old + won - lost,
                    net_block=int(lost - won > 3 * m // 100),
                    attrition_block=int(lost > old // 20),
                    net=truth["net"],
                    retention=truth["retention"],
                )
            )
        for rule in ("net", "retention"):
            policies = POLICIES if rule == "net" else ("fixed", "focused", "uniform", "ranked")
            for method in policies:
                for r in range(32):
                    seed = 190003 + t * 101 + r
                    requested = []

                    def ask(ids):
                        requested.extend(ids)
                        return wrong[ids]

                    if rule == "net":
                        result = net.run(method, ask, seed)
                    elif method in ("fixed", "focused"):
                        result = audit(
                            sets, a["risk"], ask, seed, prefix=128 if method == "focused" else 0
                        )
                    else:
                        result = race(sets, a["risk"], ask, seed, batch=64, rank=method == "ranked")
                    if len(requested) != result.calls or len(set(requested)) != result.calls:
                        raise ArithmeticError("invalid query charge")
                    logs.append(
                        dict(
                            **identity,
                            rule=rule,
                            policy=method,
                            seed=seed,
                            truth=truth[rule],
                            decision=result.outcome,
                            reason=result.reason,
                            questions=result.calls,
                            choice_calls=int(choices[requested].sum()),
                            rounds=result.rounds,
                            eligible=n if rule == "net" else int(ref.sum()),
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    table(out / "comparisons.csv", comparisons)
    table(out / "trials.csv", logs)
    summary = {}
    for period in ("all", "late"):
        for rule in ("net", "retention"):
            chosen = [r for r in logs if r["rule"] == rule and (period == "all" or r["late"])]
            block = len({r["candidate"] for r in chosen if r["truth"] == "block"})
            d = dict(candidates=len({r["candidate"] for r in chosen}), blocked=block)
            for method in sorted({r["policy"] for r in chosen}):
                rows = [r for r in chosen if r["policy"] == method]
                d[method] = dict(
                    questions=float(np.mean([r["questions"] for r in rows])),
                    choices=float(np.mean([r["choice_calls"] for r in rows])),
                    calls_per_eligible=sum(r["questions"] for r in rows)
                    / sum(r["eligible"] for r in rows),
                    false_clears=sum(
                        r["truth"] == "block" and r["decision"] == "ship" for r in rows
                    ),
                    false_blocks=sum(
                        r["truth"] == "ship" and r["decision"] == "block" for r in rows
                    ),
                )
            summary[period + "_" + rule] = d
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print("ARC", summary["all_net"])


def check_clock(row, seconds_key, cpu):
    seconds = float(row[seconds_key])
    rate, p50, p99 = (float(row[k]) for k in ("questions_s", "p50_ms", "p99_ms"))
    n = int(row["questions"])
    # Each question runs serially. At least ceil(n/2) durations reach p50,
    # of which at least ceil(n/100) reach p99, even with linear interpolation.
    upper_half, tail = (n + 1) // 2, (n + 99) // 100
    minimum_ms = (upper_half - tail) * p50 + tail * p99
    if (
        not all(isfinite(x) and x > 0 for x in (seconds, rate, p50, p99))
        or p50 > p99
        or minimum_ms > 1000 * seconds
        or not isclose(rate * seconds, n)
    ):
        raise ValueError("inconsistent latency or throughput")
    # The online writer stores a missing GPU peak as JSON null or a blank CSV cell.
    peak = row["peak_bytes"]
    if (cpu and peak not in (None, "")) or (not cpu and (not peak or int(peak) <= 0)):
        raise ValueError("inconsistent GPU allocation")


def check_metadata(step, a, meta):
    n = len(a["truth"])
    expected = dict(
        step=step,
        split="test",
        n=n,
        questions=n,
        correct=int((a["truth"] == a["pred"]).sum()),
        choices=int(a["choices"].sum()),
        fingerprint=str(a["identity"]),
        direct_questions=min(n, 12),
    )
    if any(meta.get(k) != value for k, value in expected.items()):
        raise ValueError(f"step {step} census does not match the panel")
    if not 0 <= meta["max_loglikelihood_delta"] <= 0.05:
        raise ValueError("independent likelihood check failed")


def check_census(step, a, meta, ms):
    check_metadata(step, a, meta)
    n = len(a["truth"])
    check_clock(meta, "census_s", meta["device"] == "cpu")
    if (
        ms.shape != (n,)
        or ms.dtype.kind != "f"
        or not np.isfinite(ms).all()
        or ms.min() <= 0
        or ms.sum() > meta["census_s"] * 1000
        or not isclose(meta["p50_ms"], np.median(ms))
        or not isclose(meta["p99_ms"], np.quantile(ms, 0.99))
    ):
        raise ValueError(f"step {step} census latencies disagree with the trace")


def check_benchmark(step, rows, ref, by, cpu):
    """Reconstruct the exact paired workload before summarizing any timings."""
    expected = {(policy, rep) for policy in BENCH_POLICIES for rep in range(len(BENCH_SEEDS))}
    keys = [(r["policy"], int(r["rep"])) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("expected every policy once per paired repetition")
    test = target_sets(by["sizes"], ref["pred"] == by["truth"])
    wrong = by["pred"] != by["truth"]
    truth = test.vote(wrong)
    for r, (policy, rep) in zip(rows, keys, strict=True):
        seed = BENCH_SEEDS[rep]
        if (
            int(r["step"]) != step
            or int(r["seed"]) != seed
            or int(r["mismatches"]) != 0
            or truth != r["truth"]
        ):
            raise ValueError("benchmark identifiers, prediction agreement or truth mismatch")
        asked = []

        def ask(idx):
            asked.extend(idx)
            return wrong[idx]

        if policy == "census":
            asked = list(range(len(wrong)))
            decision, rounds = truth, 1
        else:
            result = test.run(policy, ask, seed)
            decision, rounds = result.outcome, result.rounds
            if result.calls != len(asked):
                raise ArithmeticError("replayed query count mismatch")
        if (
            decision != r["decision"]
            or rounds != int(r["rounds"])
            or len(asked) != int(r["questions"])
            or len(set(asked)) != len(asked)
            or by["choices"][asked].sum() != int(r["choices"])
        ):
            raise ValueError("live and replayed decisions or charges disagree")
        check_clock(r, "elapsed_s", cpu)


def bench_files(data, require_bench):
    files = {p.name: p for p in data.glob("bench-*.csv")}
    allowed = {f"bench-{step}.csv": step for step in STEPS[1:]}
    if files.keys() - allowed.keys():
        raise ValueError("unexpected benchmark step or missing predecessor")
    if require_bench and f"bench-{BENCH_STEP}.csv" not in files:
        raise ValueError(f"missing required benchmark at step {BENCH_STEP}")
    return [(allowed[name], files[name]) for name in sorted(files)]


def timing(data, out, require_bench=False):
    files = bench_files(data, require_bench)
    arrays = panels(data)
    census = {}
    for step, a in arrays.items():
        meta = a["meta"]
        with np.load(data / f"latency-{step}.npz", allow_pickle=False) as z:
            check_census(step, a, meta, z["ms"])
        census[step] = meta | {
            "source": json.dumps(meta["source"], sort_keys=True, separators=(",", ":"))
        }
    runs = []
    for step, f in files:
        with f.open(newline="") as reader:
            rows = list(csv.DictReader(reader))
        ref = arrays[STEPS[STEPS.index(step) - 1]]
        cpu = census[step]["device"] == "cpu"
        check_benchmark(step, rows, ref, arrays[step], cpu)
        for method in sorted(BENCH_POLICIES):
            subset = [r for r in rows if r["policy"] == method]
            stats = {
                key: float(np.median([float(r[key]) for r in subset]))
                for key in (
                    "elapsed_s",
                    "questions",
                    "choices",
                    "rounds",
                    "questions_s",
                    "p50_ms",
                    "p99_ms",
                )
            }
            stats["peak_bytes"] = (
                None if cpu else float(np.median([int(r["peak_bytes"]) for r in subset]))
            )
            runs.append(dict(step=step, method=method, reps=len(subset), **stats))
    out.mkdir(parents=True, exist_ok=True)
    table(out / "census.csv", list(census.values()))
    if runs:
        table(out / "timing.csv", runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--timing", action="store_true")
    p.add_argument(
        "--require-bench",
        action="store_true",
        help="require the paired final-step benchmark with --timing",
    )
    a = p.parse_args()
    if a.require_bench and not a.timing:
        p.error("--require-bench needs --timing")
    if a.timing:
        timing(a.data, a.out, a.require_bench)
    replay(a.data, a.out)
