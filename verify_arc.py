"""Check recorded ARC measurements offline with Python 3.10+.

Rebuild both census gates, the trial summaries, the warm trial totals and the
timed chains' purchases. Check the separate 143k repeat outside all estimates.
Compare six earlier trials with their replacements.
Only the new rotation contributes timing evidence. --exact also reconstructs
all 2,016 scored-reference trials, every cold schedule and the order of every
timed cold submission. Warm records have aggregates only.
No archived record can authenticate wall clocks or rerun model inference.
"""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from itertools import accumulate, groupby, pairwise
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median, quantiles
import struct
from zipfile import ZipFile

from scripts.arc_replay import POLICIES, draw
from verify_chains import permutation
from verify_decisions import decide, evidence
from verify_trajectories import array, check_table, compare, pcg_words, require
from verify_weights import ROOT, STEPS, read, small_file, vector

IDENTITY = "151020aa70687b2411efdd6e21bd75087ac0091e59d7d20f7e22a27d3f93c4f7"
GROUPS = ("ARC-Challenge", "ARC-Easy")
SIZES = (1172, 2376)
MODELS = STEPS[2:]
ARMS = ("census", "fresh", "shared")
WARM = ("uniform", "routed", "fixed", "census")
WORK = (
    "rep policy questions choices submissions loads reused unused decisions truth "
    "false_clear false_block"
).split()
TRIAL = (
    "reference candidate late rule policy seed truth decision reason questions "
    "choice_calls rounds eligible"
).split()


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(len(reader.fieldnames) == len(set(reader.fieldnames)), "duplicate CSV field")
        return list(reader)


def archive(path, digest):
    raw = small_file(path)
    require(sha256(raw).hexdigest() == digest, f"changed archive {path.name}")
    return ZipFile(BytesIO(raw))


def positive(*values):
    return all(type(x) in (int, float) and isfinite(x) and x > 0 for x in values)


def clock(row, field):
    """Bound the minimum elapsed time implied by serial question latencies."""
    n = int(row["questions"])
    seconds, rate, p50, p99, peak = (
        float(row[k]) for k in (field, "questions_s", "p50_ms", "p99_ms", "peak_bytes")
    )
    tail = (n + 99) // 100
    require(
        positive(seconds, rate, p50, p99, peak)
        and isclose(rate * seconds, n)
        and p50 <= p99
        and p50 * ((n + 1) // 2 - tail) + p99 * tail <= 1000 * seconds,
        "inconsistent latency or throughput",
    )


def _latencies(folder, step, meta):
    """Reconcile one census clock with its own vector of serial question times."""
    n = sum(SIZES)
    require(
        positive(*(meta[k] for k in (
            "census_s", "questions_s", "p50_ms", "p99_ms", "initialization_s", "input_s",
            "host_peak_kib", "peak_bytes",
        ))),
        "invalid census measurements",
    )
    clock(meta, "census_s")
    with ZipFile(BytesIO(small_file(folder / f"latency-{step}.npz"))) as z:
        require(z.namelist() == ["ms.npy"], "unexpected latency members")
        ms = struct.unpack(f"<{n}d", vector(z, "ms", "<f8", 8, n))
    require(
        positive(*ms) and sum(ms) <= meta["census_s"] * 1000
        and isclose(median(ms), meta["p50_ms"])
        and isclose(quantiles(ms, n=100, method="inclusive")[-1], meta["p99_ms"])
        and type(meta["max_loglikelihood_delta"]) in (int, float)
        and 0 <= meta["max_loglikelihood_delta"] <= 0.05,
        "invalid census latency or direct check",
    )
    return ms


def replica(primary, repeat):
    """Compare a separate validation run to the already verified final census.

    Require identical answer bytes, including the ZIP container, but separate
    clocks. These are consistency checks, not proof of process independence.
    """
    step = 143000
    expected, observed = (read(p / f"step{step}.json") for p in (primary, repeat))
    variable = {
        "input_s", "initialization_s", "census_s", "questions_s", "p50_ms", "p99_ms",
        "peak_bytes", "host_peak_kib",
    }
    require(expected.keys() == observed.keys(), "143k replica metadata fields")
    compare(
        {k: v for k, v in expected.items() if k not in variable},
        {k: v for k, v in observed.items() if k not in variable},
        "143k replica",
    )
    original, copied = (small_file(p / f"step{step}.npz") for p in (primary, repeat))
    require(
        copied == original and sha256(copied).hexdigest() == observed["answers_sha256"],
        "143k replica answer bytes",
    )
    old = _latencies(primary, step, expected)
    new = _latencies(repeat, step, observed)
    require(
        new != old and observed["census_s"] != expected["census_s"],
        "143k replica reused the original clock or latency trace",
    )


def census(folder):
    sources = read(ROOT / "docs" / "corrected.json")
    n = sum(SIZES)
    panels, records = {}, []
    shared = None
    for step in STEPS:
        meta = read(folder / f"step{step}.json")
        source = sources[str(step)]
        compare(source, meta["source"], f"source {step}")
        with archive(folder / f"step{step}.npz", meta["answers_sha256"]) as z:
            require(
                len(z.namelist()) == 7
                and array(z, "groups", (2,)) == GROUPS
                and array(z, "sizes", (2,)) == SIZES
                and array(z, "identity", ()) == (IDENTITY,),
                "wrong ARC suite",
            )
            pred, truth, choices = (vector(z, k, "|u1", 1, n) for k in ("pred", "truth", "choices"))
            margins = struct.unpack(f"<{n}d", vector(z, "risk", "<f8", 8, n))
        require(
            all(isfinite(x) and x <= 0 for x in margins)
            and all(max(x, y) < k and 2 <= k <= 8 for x, y, k in zip(pred, truth, choices))
            and sum(choices) == 14188,
            "invalid census answers",
        )
        if shared is not None:
            require((truth, choices) == shared, "label or choice mismatch")
        shared = truth, choices
        hits = bytes(x == y for x, y in zip(pred, truth))
        panels[step] = dict(pred=pred, hits=hits, risk=margins, digest=source["file_sha256"])
        required = dict(
            step=step, split="test", n=n, questions=n, fingerprint=IDENTITY, choices=sum(choices),
            correct=sum(hits), parameters=source["parameters"], direct_questions=12,
        )
        compare(required, {k: meta[k] for k in required}, f"census {step}")
        _latencies(folder, step, meta)
        records.append(meta | {"source": json.dumps(source, sort_keys=True, separators=(",", ":"))})
    check_table(folder / "census.csv", records)
    return panels, choices


def comparisons(panels):
    for a, b in pairwise(panels):
        tasks = []
        start = 0
        for label, n in zip(GROUPS, SIZES, strict=True):
            old, new = (panels[k]["hits"][start:start + n] for k in (a, b))
            lost = sum(x > y for x, y in zip(old, new))
            won = sum(new) - sum(old) + lost
            tasks.append(dict(
                reference=a, candidate=b, late=int(a >= MODELS[0]), task=label, n=n,
                old=sum(old), lost=lost, recovered=won, new=sum(new),
                net_block=int(lost - won > 3 * n // 100), attrition_block=int(lost > sum(old) // 20),
            ))
            start += n
        net = "block" if any(t["net_block"] for t in tasks) else "ship"
        retention = "block" if any(t["attrition_block"] for t in tasks) else "ship"
        for task in tasks:
            yield dict(**task, net=net, retention=retention)


def warm_order(rep):
    """Fisher-Yates on a single PCG64 stream, seeded separately from the audit."""
    order = list(WARM)
    words = pcg_words(8200 + rep)
    for i in range(len(order) - 1, 0, -1):
        mask = (1 << i.bit_length()) - 1
        j = next(words) & mask
        while j > i:
            j = next(words) & mask
        order[i], order[j] = order[j], order[i]
    return order


def check_charge(row, prefix):
    """Any subset of this size must fit between the cheapest and costliest choices."""
    q, c = int(row["questions"]), int(row["choices"])
    require(0 < q < len(prefix) and prefix[q] <= c <= prefix[-1] - prefix[-1-q], "item charges")


def trial_summary(trials):
    """Reprice questions, choices and both error types on all and late edges."""
    summary = {}
    for period in ("all", "late"):
        for rule, methods in POLICIES.items():
            subset = [
                r for r in trials if r["rule"] == rule and (period == "all" or r["late"])
            ]
            truth = {r["candidate"]: r["truth"] for r in subset}
            item = dict(candidates=len(truth), blocked=sum(t == "block" for t in truth.values()))
            for method in methods:
                selected = [r for r in subset if r["policy"] == method]
                questions = sum(r["questions"] for r in selected)
                mistakes = [r["decision"] for r in selected if r["truth"] != r["decision"]]
                item[method] = dict(
                    questions=questions / len(selected),
                    choices=sum(r["choice_calls"] for r in selected) / len(selected),
                    calls_per_eligible=questions / sum(r["eligible"] for r in selected),
                    false_clears=mistakes.count("ship"),
                    false_blocks=mistakes.count("block"),
                )
            summary[period + "_" + rule] = item
    return summary


def scored_trials(folder, panels, choices, *, exact=False):
    """Tie each trial to its census pair before checking aggregate claims."""
    raw = iter(rows(folder / "trials.csv"))
    trials = []
    for _, tasks in groupby(comparisons(panels), key=lambda r: r["candidate"]):
        edge = next(tasks)
        a, b = edge["reference"], edge["candidate"]
        for rule, methods in POLICIES.items():
            eligible = [c for c, hit in zip(choices, panels[a]["hits"], strict=True)
                        if rule == "net" or hit]
            prefix = list(accumulate(sorted(eligible), initial=0))
            for method in methods:
                statistical = "upper_tail" if method in ("fixed", "focused") else "profile"
                for rep in range(32):
                    seed = 190003 + b * 101 + rep
                    label = f"ARC {a}-{b} {rule} {method} draw {rep}"
                    row = next(raw, None)
                    require(row is not None and set(row) == set(TRIAL), label + " trial fields")
                    for field in ("reference", "candidate", "late", "seed", "eligible",
                                  "questions", "choice_calls", "rounds"):
                        row[field] = int(row[field])
                    expected = dict(
                        reference=a, candidate=b, late=edge["late"], rule=rule, policy=method,
                        seed=seed, truth=edge[rule], eligible=len(eligible),
                    )
                    require(all(row[k] == v for k, v in expected.items()), label + " identity")
                    q, vote, reason = row["questions"], row["decision"], row["reason"]
                    check_charge(dict(questions=q, choices=row["choice_calls"]), prefix)
                    require(
                        1 <= row["rounds"] <= q
                        and ((vote == "ship" and reason == "all_clear")
                             or (vote == "block" and reason in (statistical, "count")))
                        and (reason != "count" or edge[rule] == "block")
                        and (q != len(eligible) or vote == edge[rule]),
                        label + " stopping record",
                    )
                    if exact:
                        result = draw(SIZES, panels[a], panels[b], choices, rule, method, seed)
                        compare(result, {k: row[k] for k in result}, label)
                    trials.append(row)
    require(next(raw, None) is None, "extra ARC trial")
    summary = trial_summary(trials)
    compare(summary, read(folder / "summary.json"), "ARC scored-reference summary")
    return summary


def warm_replay(panels, choices, method, seed):
    """Expected warm verdict, rounds, scored questions and answer choices.

    The original warm comparison uses a denominator of 40. Unlike SCALE it
    tests one update. Both tasks are active and there is no ranked probe.
    """
    require(method in ("fixed", "uniform", "routed"), "unknown warm audit")
    row = draw(SIZES, panels[STEPS[-2]], panels[STEPS[-1]], choices, "net", method, seed)
    return row["decision"], row["rounds"], row["questions"], row["choice_calls"]


def warm(folder, choices, truth, *, panels=None):
    if panels is None:
        panels, expected = census(folder)
        require(choices == expected, "warm choice counts")
    raw = rows(folder / "bench-143000.csv")
    prefix = list(accumulate(sorted(choices), initial=0))
    schedule = ((r, m) for r in range(3) for m in warm_order(r))
    for row, (rep, method) in zip(raw, schedule, strict=True):
        require(
            row["policy"] == method and int(row["rep"]) == rep and int(row["seed"]) == 8100 + rep
            and int(row["step"]) == STEPS[-1] and int(row["mismatches"]) == 0
            and row["truth"] == truth and row["decision"] in ("ship", "block"),
            "warm arm, seed or truth",
        )
        check_charge(row, prefix)
        clock(row, "elapsed_s")
        n, rounds = int(row["questions"]), int(row["rounds"])
        if method == "census":
            require(n == len(choices) and rounds == 1 and row["decision"] == truth, "warm census")
        else:
            require(
                (row["decision"], rounds, n, int(row["choices"]))
                == warm_replay(panels, choices, method, 8100 + rep),
                f"warm seeded replay mismatch for {rep}-{method}",
            )
    fields = "elapsed_s questions choices rounds questions_s p50_ms p99_ms peak_bytes".split()
    result = []
    for method in sorted(WARM):
        subset = [r for r in raw if r["policy"] == method]
        medians = {k: median(float(r[k]) for r in subset) for k in fields}
        result.append(dict(step=STEPS[-1], method=method, reps=len(subset), **medians))
    check_table(folder / "timing.csv", result)
    return result


def windows(previous, candidate, orders, depths, cached):
    """Emit the paid batches implied by fixed stopping depths, in submission order.

    At the start of a window, the reference buys all eight rounds for
    every task still active. Retirement can shorten candidate prefixes only.
    No question belongs to two windows, so only prior-edge hits can be free.
    """
    for start in range(0, max(depths), 64):
        if start % 512 == 0:
            items = tuple(
                q
                for ids, d in zip(orders, depths, strict=True)
                if start < d
                for q in ids[start : start + 512]
                if q not in cached
            )
            if items:
                yield previous, items
        yield candidate, tuple(
            q
            for ids, d in zip(orders, depths, strict=True)
            for q in ids[start : min(start + 64, d)]
        )


def purchases(panels, rep, arm, truth, *, requests=None):
    """Rebuild paid sets by unions, optionally recording the implied schedule."""
    require(arm in ARMS, "unknown chain policy")
    if arm == "census":
        ids = tuple(range(sum(SIZES)))
        if requests is not None:
            requests.extend((k, ids) for k in MODELS)
        return {k: set(ids) for k in MODELS}, 0, 0, truth
    bought = {k: set() for k in MODELS}
    reused = unused = 0
    outcomes = []
    for edge, (a, b) in enumerate(pairwise(MODELS)):
        marker = "all" if arm == "shared" else edge
        orders = [permutation("pythia-2.8b-arc", rep, g, marker) for g in range(2)]
        traces = [
            evidence(panels[a]["hits"], panels[b]["hits"], offset, order)
            for offset, order in zip((0, SIZES[0]), orders)
        ]
        vote, _, _, _, depths = decide(traces, 40 * (len(MODELS) - 1))
        outcomes.append(vote)
        if requests is not None:
            global_ids = (orders[0], [SIZES[0] + q for q in orders[1]])
            requests.extend(windows(a, b, global_ids, depths, bought[a]))
        for offset, order, d in zip((0, SIZES[0]), orders, depths, strict=True):
            # A task must enter its last 512-question window, even if it
            # retires partway through it. Cached extra IDs incur no charge.
            end = (d + 511) // 512 * 512
            paired = {offset + q for q in order[:d]}
            extra = {offset + q for q in order[d:end]}
            reused += len(paired & bought[a])
            unused += len(extra - bought[a])
            bought[a].update(paired, extra)
            bought[b].update(paired)
    return bought, reused, unused, " ".join(outcomes)


def schedule(stats, panels, choices):
    """Check one work row from the censuses and reconstruct its four trace vectors."""
    requests = []
    bought, reused, unused, votes = purchases(
        panels, stats["rep"], stats["policy"], stats["truth"], requests=requests
    )
    # The per-window sequence must use precisely the union of paid prefixes.
    pending = {model: set(ids) for model, ids in bought.items()}
    for model, batch in requests:
        require(batch and set(batch) <= pending[model], "unexpected or repeated request")
        pending[model].difference_update(batch)
    require(not any(pending.values()), "missing payment")
    keys = tuple(model for model, _ in requests)
    widths = tuple(len(batch) for _, batch in requests)
    ids = tuple(q for _, batch in requests for q in batch)
    pred = bytes(panels[model]["pred"][q] for model, batch in requests for q in batch)
    require(sum(map(len, bought.values())) == len(ids), "duplicate payment within submission")
    expected = dict(
        questions=len(ids),
        choices=sum(choices[q] for q in ids),
        submissions=len(requests),
        loads=sum(1 for _ in groupby(keys)),
        reused=reused,
        unused=unused,
        decisions=votes,
    )
    label = f"{stats['rep']}-{stats['policy']}"
    for key, value in expected.items():
        require(stats[key] == value, f"{label} seeded schedule differs in {key}")
    return keys, widths, ids, pred


def _transcript(z, stats, panels, choices):
    """Count each recorded purchase once and match the actual predicted choice."""
    n, s = stats["questions"], stats["submissions"]
    require(0 < s <= n <= len(choices) * len(MODELS) and len(z.namelist()) == 4, "trace size")
    keys, widths, ids = (
        struct.unpack(f"<{size}i", vector(z, name, "<i4", 4, size))
        for name, size in (("step", s), ("width", s), ("ids", n))
    )
    pred = vector(z, "pred", "|u1", 1, n)
    require(min(widths) > 0 and sum(widths) == n, "submission boundaries")
    expected, reuse, unused, votes = purchases(panels, stats["rep"], stats["policy"], stats["truth"])
    actual = {k: set() for k in MODELS}
    require(list(dict.fromkeys(keys)) == list(MODELS), "unexpected model order")
    loads = [[k, panels[k]["digest"]] for k, _ in groupby(keys)]
    cursor = total = 0
    for model, width in zip(keys, widths):
        batch = ids[cursor:cursor + width]
        require(min(batch) >= 0 and max(batch) < len(choices), "question ID out of bounds")
        if stats["policy"] == "census":
            require(batch == tuple(range(len(choices))), "incomplete census request")
        for q in batch:
            require(q not in actual[model], "duplicate model-question charge")
            require(pred[cursor] == panels[model]["pred"][q], "prediction differs from census")
            actual[model].add(q)
            total += choices[q]
            cursor += 1
    require(actual == expected, "incorrect model-question purchases")
    require(
        (total, len(loads), reuse, unused, votes)
        == tuple(stats[k] for k in ("choices", "loads", "reused", "unused", "decisions")),
        "trace charges or decisions",
    )
    return loads, (keys, widths, ids, pred)


def transcript(z, stats, panels, choices):
    return _transcript(z, stats, panels, choices)[0]


def measurement(folder, stats, panels, choices, *, traces=False):
    base = folder / f"{stats['rep']}-{stats['policy']}"
    meta = read(base.with_suffix(".json"))
    with archive(base.with_suffix(".npz"), meta["transcript_sha256"]) as z:
        loaded, vectors = _transcript(z, stats, panels, choices)
    for k in stats.keys() - {"truth", "false_clear", "false_block"}:
        require(type(meta.get(k)) is type(stats[k]), f"{base.name} invalid {k}")
        compare(stats[k], meta[k], f"{base.name} {k}")
    elapsed, durations = meta["elapsed_s"], meta["load_s"]
    start, end = (datetime.fromisoformat(meta[k]) for k in ("started", "finished"))
    require(
        meta["identity"] == IDENTITY and meta["loaded"] == loaded
        and len(durations) == len(loaded)
        and positive(elapsed, meta["peak_bytes"], meta["host_peak_kib"], *durations)
        and sum(durations) < elapsed
        and start.tzinfo and end.tzinfo and end > start
        and abs((end - start).total_seconds() - elapsed) <= 1,
        "invalid model loads or clocks",
    )
    environment = tuple(meta[k] for k in ("device", "torch", "cuda", "lm_eval", "transformers", "numpy"))
    require(all(isinstance(x, str) and x.strip() for x in environment), "missing environment")
    result = dict(
        **stats, elapsed_s=elapsed, model_s=sum(durations), peak_bytes=meta["peak_bytes"],
        host_peak_kib=meta["host_peak_kib"], questions_s=stats["questions"]/elapsed, mismatches=0,
    )
    record = result, start, end, environment
    return (*record, vectors) if traces else record


def paired(records, field):
    """Compare within each repetition before taking the median."""
    result = {}
    for base in ("fresh", "census"):
        reductions = [1 - r["shared"][field] / r[base][field] for r in records]
        result[base] = dict(
            median_reduction=median(reductions), wins=sum(x > 0 for x in reductions),
            total=len(reductions),
        )
    return result


def rotation(folder, reps):
    """Only completed pairs of metadata and answers count as trials."""
    files = {f"{r}-{a}.{ext}" for r in range(reps) for a in ARMS for ext in ("json", "npz")}
    runs = folder / "runs"
    require(
        runs.is_dir() and {p.name for p in runs.iterdir()} == files,
        f"incomplete timing archive or extra trial in {folder.name}",
    )
    return runs


def chains(folder, panels, choices, truth, *, attempt=None, exact=False):
    runs = rotation(folder, 3)
    # Two complete earlier rotations. The interrupted 2-shared has only
    # a memory diagnostic outside runs/ and supplies no transcript or time.
    earlier = rotation(attempt, 2) if attempt is not None else None
    prefix = list(accumulate(sorted(choices * len(MODELS)), initial=0))
    first_start = prior = old_end = environment = None
    work = [{} for _ in range(32)]
    timed = []
    order = ((r, ARMS[(r + i) % 3]) for r in range(32) for i in range(3))
    for raw, (rep, arm) in zip(rows(folder / "work.csv"), order, strict=True):
        require(raw.keys() == set(WORK) and all(raw.values()), "unexpected chain work schema")
        stats = {k: x if k in ("policy", "decisions", "truth") else int(x) for k, x in raw.items()}
        require((stats["rep"], stats["policy"], stats["truth"]) == (rep, arm, truth), "rotation")
        check_charge(stats, prefix)
        correct, votes = truth.split(), stats["decisions"].split()
        require(set(votes) <= {"ship", "block"}, "unknown verdict")
        errors = [t for t, d in zip(correct, votes, strict=True) if t != d]
        require(
            stats["false_clear"] == errors.count("block") and stats["false_block"] == errors.count("ship")
            and len(MODELS) <= stats["loads"] <= stats["submissions"] <= stats["questions"],
            "work or error counts",
        )
        q, used, extra = stats["questions"], stats["reused"], stats["unused"]
        if arm == "census":
            require(
                q == len(prefix) - 1 and stats["submissions"] == len(MODELS)
                and used == extra == 0 and not errors, "inconsistent chain census",
            )
        else:
            require(0 <= used <= q - extra <= q and (q + used - extra) % 2 == 0, "paired charges")
        planned = schedule(stats, panels, choices) if exact else None
        if rep < 3:
            current, begin, finish, env, trace = measurement(runs, stats, panels, choices, traces=True)
            require(prior is None or (prior <= begin and environment == env), "timing order or host")
            if first_start is None:
                first_start = begin
            prior, environment = finish, env
            if exact:
                require(trace == planned, f"{rep}-{arm} submission order or boundaries")
            if earlier is not None and rep < 2:
                # Validate each version's own clock, digest and model history.
                # Compare decoded arrays independently of NPZ compression.
                _, started, ended, host, original = measurement(
                    earlier, stats, panels, choices, traces=True
                )
                require(old_end is None or old_end <= started, "earlier timing order")
                require(ended <= first_start, "earlier trial overlaps or follows the restart")
                require(host == env, "earlier environment mismatch")
                require(original == trace, f"{rep}-{arm} earlier transcript mismatch")
                old_end = ended
            stats = current
            timed.append(stats)
        work[rep][arm] = stats
    check_table(folder / "timings.csv", timed)
    summary = {k: paired(work, k) for k in ("questions", "choices")}
    summary["elapsed_s"] = paired(work[:3], "elapsed_s")
    compare(summary, read(folder / "summary.json"), "paired summary")
    return summary


def verify(root=ROOT / "results", *, exact=False):
    folder = Path(root) / "arc"
    panels, choices = census(folder)
    replica(folder, Path(root) / "replica")
    transitions = list(comparisons(panels))
    check_table(folder / "comparisons.csv", transitions)
    scored_trials(folder, panels, choices, exact=exact)
    times = warm(folder, choices, transitions[-1]["net"], panels=panels)
    truth = " ".join(row["net"] for row in transitions if row["late"] and row["task"] == GROUPS[0])
    return times, chains(
        Path(root) / "arc-chain", panels, choices, truth,
        attempt=Path(root) / "arc-attempt", exact=exact,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT / "results")
    parser.add_argument("--exact", action="store_true", help="replay 2,016 trials and 32 cold rotations")
    args = parser.parse_args()
    timings, report = verify(args.root, exact=args.exact)
    print("Verified eight censuses, 12 warm records and nine live chain transcripts.")
    print("Matched the separate 143k answer file byte for byte. Repeat excluded from all estimates.")
    print("Recomputed net and retention summaries for all seven and the five late updates.")
    print("Matched six earlier transcripts. Interrupted trial excluded from timing.")
    if args.exact:
        print("Replayed all 2,016 scored-reference trials and 32 cold rotations.")
        print("Checked each timed cold submission in order.")
    for r in timings:
        print(f"Warm {r['method']:7}  {r['questions']:,.0f} median questions  {r['elapsed_s']:.2f} s")
    for arm, data in report["elapsed_s"].items():
        print(f"Shared vs {arm}  {data['median_reduction']:+.2%} median time saved  {data['wins']}/3 wins")
    print("Warm decisions and counts replayed. Actual warm IDs are absent. Clocks checked for consistency.")
