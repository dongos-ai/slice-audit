"""Check the DataDecide evidence and print one missed regression, offline.

Only the Python 3.10+ standard library is used. Input to the independent
calculation is the archived correctness matrix plus the per-draw audit ledgers.
Derived CSV and JSON files are assertions to check, never sources of estimates.
Use --exact to independently rebuild the draws and all five stopping policies.
"""

import argparse
import ast
import csv
import gzip
import json
import math
import struct
import zipfile
import zlib
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = dict(
    arc_challenge=1172,
    arc_easy=2376,
    boolq=3270,
    csqa=1221,
    openbookqa=500,
    piqa=1838,
    socialiqa=1954,
    winogrande=1267,
)
N = sum(TASKS.values())
FIXED_LOOKS = (128, 256, 512, 896, 1280, 1792, max(TASKS.values()))
SUITE = "9ca00424ef57bd7a182b77a6b2d0d302378691370a46f4ce7257ccea786b8c7f"
MIXTURES = ("dclm-baseline", "dolma1.7", "fineweb-edu")
SCHEDULE = {
    ("1B", 2): (28, 2500, 69369),
    ("1B", 4): (28, 2500, 69369),
    ("1B", 5): (28, 2500, 69369),
    ("750M", 2): (51, 1250, 63589),
    ("750M", 14): (23, 1250, 28257),
    ("750M", 15): (23, 1250, 28257),
}
METHODS = ("fixed", "uniform", "paired", "pooled", "routed")
REPS = 32
SEED = 615005
BOOT = 10_000
HEADER = "mode ref step seed method calls rounds outcome reason task".split()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique_fields(pairs):
    """Reject repeated JSON keys, which could conceal inconsistent reports."""
    fields = dict(pairs)
    require(len(fields) == len(pairs), "repeated report field")
    return fields


def compare(expected, observed, label):
    """Reject missing, additional or changed values, including NaN and bool-as-int."""
    if isinstance(expected, dict):
        require(
            isinstance(observed, dict) and expected.keys() == observed.keys(), label + " fields"
        )
        for key, value in expected.items():
            compare(value, observed[key], f"{label}.{key}")
    elif isinstance(expected, list):
        require(isinstance(observed, list) and len(observed) == len(expected), label + " length")
        for i, value in enumerate(expected):
            compare(value, observed[i], f"{label}[{i}]")
    else:
        if type(expected) is int:
            ok = type(observed) in (float, int) and expected == observed
        elif type(expected) is float:
            ok = type(observed) in (float, int) and math.isclose(
                expected, observed, rel_tol=1e-12, abs_tol=1e-12
            )
        else:
            ok = type(expected) is type(observed) and expected == observed
        require(ok, f"{label} expected {expected!r}, found {observed!r}")


def check_table(path, expected):
    """The published tables have a deterministic order and no open-ended schema."""
    with path.open(encoding="utf8", newline="") as stream:
        table = csv.DictReader(stream)
        require(len(table.fieldnames or []) == len(set(table.fieldnames or [])), f"{path} header")
        for line, row in enumerate(expected, 2):
            raw = next(table, None)
            label = f"{path.name} line {line}"
            require(
                raw is not None and raw.keys() == row.keys() and None not in raw.values(), label
            )
            observed = {
                k: float(raw[k]) if type(v) in (int, float) else raw[k] for k, v in row.items()
            }
            compare(row, observed, label)
        require(next(table, None) is None, f"extra record in {path}")


def array(archive, key, shape):
    """Read only the three primitive dtypes used here. Never unpickle or extract."""
    info = archive.getinfo(key + ".npy")
    require(info.file_size <= 1_000_000, "oversized " + key)
    buf = archive.read(info)
    require(buf[:8] == b"\x93NUMPY\x01\x00", "unexpected array format " + key)
    start = 10 + int.from_bytes(buf[8:10], "little")
    require(start <= 1024, "oversized array header")
    meta = ast.literal_eval(buf[10:start].decode("ascii").strip())
    require(meta["fortran_order"] is False and meta["shape"] == shape, "layout " + key)
    desc, raw = meta["descr"], buf[start:]
    count = math.prod(shape)
    if key == "hits":
        require(desc == "|b1" and len(raw) == count and max(raw) <= 1, "invalid correctness bits")
        return raw
    if key in ("steps", "sizes"):
        require(desc in ("<i4", "<i8"), "expected little-endian integer " + key)
        return struct.unpack(f"<{count}" + ("q" if desc == "<i8" else "i"), raw)
    require(desc.startswith("<U"), "expected unicode " + key)
    width = 4 * int(desc[2:])
    require(width > 0 and len(raw) == count * width, "string width " + key)
    return tuple(
        raw[i : i + width].decode("utf-32-le").rstrip("\0") for i in range(0, len(raw), width)
    )


def panel(path, spec):
    count, first, last = spec
    with zipfile.ZipFile(path) as z:
        keys = ["hits", "steps", "sizes", "tasks", "identity"]
        require(sorted(z.namelist()) == sorted(k + ".npy" for k in keys), f"members {path}")
        steps = array(z, "steps", (count,))
        # All runs use a regular cadence followed by one final, shorter interval.
        require(steps == (*range(first, last, first), last), f"invalid step sequence {path}")
        require(array(z, "tasks", (len(TASKS),)) == tuple(TASKS), f"task order {path}")
        require(array(z, "sizes", (len(TASKS),)) == tuple(TASKS.values()), f"task sizes {path}")
        require(array(z, "identity", ()) == (SUITE,), f"suite identity {path}")
        raw = array(z, "hits", (count, N))
    matrix = []
    # One 0/1 byte per item. Bit intersections count exact paired transitions.
    pos = 0
    for _ in steps:
        row = []
        for n in TASKS.values():
            row.append(int.from_bytes(raw[pos : pos + n], "little"))
            pos += n
        matrix.append(row)
    return steps, matrix


def populations(folder):
    # Both replay modes include six archived C4 development trajectories.
    # Validate their inputs with the same rigor, but never pass them to a
    # held-out scoring routine or include them in an estimate.
    archive_mixes = ("c4", *MIXTURES)
    ledger = sha256()
    held = []
    expected_names = {f"{mix}-{size}-{seed}.npz" for mix in archive_mixes for size, seed in SCHEDULE}
    require({p.name for p in folder.glob("*.npz")} == expected_names, "unexpected checkpoint panel")
    for mix in archive_mixes:
        expected = []
        for (size, seed), (count, first, last) in SCHEDULE.items():
            name = f"{mix}-{size}-{seed}"
            expected.append(
                dict(
                    mixture=mix,
                    size=size,
                    seed=seed,
                    steps=count,
                    first=first,
                    last=last,
                    items=N,
                    identity=SUITE,
                    file=name + ".npz",
                )
            )
        check_table(folder / (mix + ".csv"), expected)
        for record in expected:
            path = folder / record["file"]
            frames = panel(path, SCHEDULE[record["size"], record["seed"]])
            steps, rows = frames
            ledger.update(path.name.encode("ascii"))
            ledger.update(json.dumps(steps, separators=(",",":")).encode("ascii"))
            for row in rows:
                for value, n in zip(row, TASKS.values(), strict=True):
                    ledger.update(value.to_bytes(n, "little"))
            if mix in MIXTURES:
                held.append((path.stem, frames))
    # Post-study identity also covers valid-looking one-bit changes. ZIP
    # container metadata is irrelevant to this comparison.
    require(ledger.hexdigest() == "86f515d19c56321b0af2ead32ef8f87751500136f09f9e260dba1265058d57d8",
            "trajectory answer digest")
    yield from held


def census(key, a, b, late):
    tasks = []
    failed = []
    retained = True
    for i, ((task, n), x, y) in enumerate(zip(TASKS.items(), a, b, strict=True)):
        old = x.bit_count()
        lost, recovered = (x & ~y).bit_count(), (y & ~x).bit_count()
        require(100 * old > 3 * n, "inactive group")
        if 100 * (lost - recovered) > 3 * n:
            failed.append(i)
        retained &= 20 * lost <= old
        tasks.append(dict(**key, task=task, n=n, correct=old, lost=lost, recovered=recovered))
    edge = dict(
        **key,
        n=N,
        late=int(late),
        old=sum(x.bit_count() for x in a),
        new=sum(y.bit_count() for y in b),
        truth="block" if failed else "ship",
        retention="ship" if retained else "block",
    )
    return edge, tasks, failed


@lru_cache(maxsize=7)
def possible_fixed(rounds):
    """Bit k marks a reachable k-call total after that many nonempty fixed looks."""
    active, exited = 0, 1
    for n in TASKS.values():
        earlier = {min(n, x) for x in FIXED_LOOKS[: rounds - 1]}
        later = min(n, FIXED_LOOKS[rounds - 1])
        still, done = 0, 0
        for count in earlier:
            still |= active << count
            done |= exited << count
        if later not in earlier:
            still |= (active | exited) << later
        active, exited = still, done
    return active


def audit_record(row, identity, tasks, failed):
    """Check necessary constraints observable without the undisclosed draw order."""
    require(
        row is not None and len(row) == 10 and tuple(row[:5]) == identity,
        f"missing or misidentified trial {identity}",
    )
    method = identity[4]
    calls, rounds, group = int(row[5]), int(row[6]), int(row[9])
    outcome, reason = row[7:9]
    require(1 <= calls <= N and 1 <= rounds <= calls, f"trial bounds {identity}")
    if method == "fixed":
        require(
            rounds <= len(FIXED_LOOKS) and possible_fixed(rounds) >> calls & 1,
            f"fixed looks {identity}",
        )
    else:
        pilot = (
            sum(min(64, t["correct"]) for t in tasks)
            if method in ("paired", "pooled")
            else 64 * len(tasks)
        )
        # At most one batch from each task per round. Splitting a task into
        # two cells adds at most one partial batch to its unsplit budget.
        limit = sum((n + 63) // 64 + 1 for n in TASKS.values())
        require(
            pilot + rounds - 1 <= calls <= pilot + (rounds - 1) * len(tasks) * 64
            and rounds <= limit,
            f"profile rounds {identity}",
        )
    if outcome == "ship":
        require(reason == "all_clear" and group == -1, f"clearance reason {identity}")
    else:
        require(outcome == "block" and 0 <= group < len(tasks), f"block task {identity}")
        if reason == "count":
            require(group in failed, f"impossible count witness {identity}")
            n = tuple(TASKS.values())[group]
            required = n - tasks[group]["correct"] + 3 * n // 100 + 1
            possible = FIXED_LOOKS[rounds - 1] if method == "fixed" else 64 * rounds
            require(required <= min(possible, calls), f"insufficient draws for witness {identity}")
        else:
            require(
                reason == ("upper_tail" if method == "fixed" else "profile"),
                f"block reason {identity}",
            )
    error = bool(failed) != (outcome == "block")
    require(calls < N or not error, f"census disagreement {identity}")
    return calls, rounds, error


def replay(name, frames, path, missed, *, exact=False):
    """Stream the raw draws. Pair seeds across methods and match shared cadence edges."""
    steps, matrix = frames
    if exact:
        from scripts.trajectory_replay import expand, trials

        sizes = tuple(TASKS.values())
        hits = [expand(row, sizes) for row in matrix]
    same = {}
    with gzip.open(path, "rt", encoding="utf8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader, None) == HEADER, f"trial header {name}")
        for mode in ("next", "anchor"):
            pairs = (
                [(i - 1, i) for i in range(1, len(steps))]
                if mode == "next"
                else [
                    (i, j)
                    for i in range(0, len(steps), 5)
                    for j in range(i + 1, min(i + 5, len(steps)))
                ]
            )
            for index, (i, j) in enumerate(pairs):
                key = dict(run=name, mode=mode, ref=steps[i], step=steps[j])
                late = index >= (len(pairs) + 1) // 2
                edge, tasks, failed = census(key, matrix[i], matrix[j], late)
                audits = {}
                seeds = [
                    str(zlib.crc32(f"{SEED}/{name}/{i}/{j}/{k}".encode())) for k in range(REPS)
                ]
                require(len(set(seeds)) == REPS, "seed collision within comparison")
                # An adjacent edge starting at a cadence boundary also
                # appears in anchor mode. Compare those identical records
                # below instead of regenerating the same draws twice.
                duplicate = mode == "anchor" and i % 5 == 0 and j == i + 1
                reconstructed = {}
                if exact and not duplicate:
                    for seed in seeds:
                        reconstructed[seed] = trials(sizes, hits[i], hits[j], int(seed), pcg_words)
                for method in METHODS:
                    counts, rounds, errors = [], 0, 0
                    for seed in seeds:
                        identity = (mode, str(steps[i]), str(steps[j]), seed, method)
                        row = next(reader, None)
                        count, elapsed, error = audit_record(row, identity, tasks, failed)
                        if reconstructed:
                            expected = reconstructed[seed][method]
                            observed = (count, elapsed, row[7], row[8], int(row[9]))
                            require(
                                observed == expected,
                                f"draw mismatch {name} {identity}, expected {expected}, got {observed}",
                            )
                        if i % 5 == 0 and j == i + 1:
                            if mode == "next":
                                same[identity[1:]] = row[5:]
                            else:
                                require(same.pop(identity[1:]) == row[5:], "shared pair changed")
                        counts.append(count)
                        rounds += elapsed
                        errors += error
                        if method == "routed" and error and failed:
                            missed.append(
                                dict(
                                    **key,
                                    seed=seed,
                                    calls=count,
                                    rounds=elapsed,
                                    task=tasks[failed[0]],
                                )
                            )
                    # For 32 repetitions the higher 95th percentile is the second largest.
                    audits[method] = dict(
                        **edge,
                        method=method,
                        trials=REPS,
                        errors=errors,
                        calls=sum(counts),
                        rounds=rounds,
                        p95=sorted(counts)[-2],
                    )
                yield edge, tasks, audits
        require(not same and next(reader, None) is None, f"trial count {name}")


def pcg_words(seed, group=None, cell=None):
    """PCG64 words with a scalar seed, a group or a group and cell.

    SeedSequence splits each integer into its shortest nonempty list of
    little-endian 32-bit words before padding the concatenation to four.
    PCG64 returns the low 32 bits of each output first.
    """
    mask = (1 << 32) - 1
    if group is None:
        require(cell is None, "cell requires a group")
        require(0 <= seed <= mask, "expected a one-word bootstrap seed")
        entropy = [seed]
    else:
        require(0 <= seed < 1 << 128 and 0 <= group <= mask, "invalid chain seed")
        width = max(1, (seed.bit_length() + 31) // 32)
        entropy = [(seed >> (32 * i)) & mask for i in range(width)] + [group]
        if cell is not None:
            require(cell in (0, 1), "invalid profile cell")
            entropy.append(cell)
    h = 0x43B0D7E5

    def fold(word):
        nonlocal h
        word ^= h
        h = (h * 0x931E8875) & mask
        word = (word * h) & mask
        return word ^ (word >> 16)

    def mix(j, word):
        x = (0xCA01F9DD * pool[j] - 0x4973F715 * fold(word)) & mask
        pool[j] = x ^ (x >> 16)

    pool = [fold(x) for x in (entropy + [0] * 3)[:4]]
    for i in range(4):
        for j in range(4):
            if j != i:
                mix(j, pool[i])
    for word in entropy[4:]:
        for j in range(4):
            mix(j, word)
    h = 0x8B51F9DD
    words = []
    for x in pool * 2:
        x ^= h
        h = (h * 0x58F38DED) & mask
        x = (x * h) & mask
        words.append(x ^ (x >> 16))
    u, v, a, b = struct.unpack("<4Q", struct.pack("<8I", *words))
    multiplier = 0x2360ED051FC65DA44385DF649FCCF645
    modulus = 1 << 128
    increment = (a << 65 | b << 1 | 1) % modulus
    state = ((increment + (u << 64 | v)) * multiplier + increment) % modulus
    while True:
        state = (state * multiplier + increment) % modulus
        x = (state ^ (state >> 64)) & ((1 << 64) - 1)
        r = state >> 122
        value = (x >> r) | (x << (64 - r))
        yield value & mask
        yield (value >> 32) & mask


def bounded(n, seed):
    """Multiply and reject overhang to reproduce bounded integer draws."""
    threshold = (1 << 32) % n
    for word in pcg_words(seed):
        product = word * n
        if product & 0xFFFFFFFF >= threshold:
            yield product >> 32


@lru_cache(maxsize=4)
def resamples(n):
    draws = bounded(n, SEED)
    return [bytes(next(draws) for _ in range(n)) for _ in range(BOOT)]


@lru_cache(maxsize=256)
def interval(values):
    """Percentile endpoints with linear interpolation, resampling whole runs."""
    n = len(values)
    if len(set(values)) == 1:
        return [values[0], values[0]]
    lookup = values.__getitem__
    samples = sorted(sum(map(lookup, indices)) / n for indices in resamples(n))
    bounds = []
    for q in (0.025, 0.975):
        position = q * (BOOT - 1)
        j = math.floor(position)
        bounds.append(samples[j] + (position - j) * (samples[j + 1] - samples[j]))
    return bounds


def conditional(rows):
    """Pooled attempts and the mean of run means need different denominators."""
    per_run = defaultdict(list)
    for row in rows:
        per_run[row["run"]].append(row["calls"] / REPS)
    n = len(rows) * REPS
    errors = [r["errors"] for r in rows]
    return dict(
        edges=len(rows),
        trials=n,
        trajectories=len(per_run),
        errors=sum(errors),
        rate=sum(errors) / n if n else None,
        affected_edges=sum(x > 0 for x in errors),
        max_errors_on_edge=max(errors, default=None),
        below_cap=sum(errors) * 40 < n if n else None,
        mean_rounds=sum(r["rounds"] for r in rows) / n if n else None,
        mean_calls=sum(r["calls"] for r in rows) / n if n else None,
        trajectory_mean_calls=math.fsum(sum(x) / len(x) for x in per_run.values()) / len(per_run)
        if per_run
        else None,
    )


def method_report(rows):
    result = conditional(rows)
    result["by_truth"] = {
        truth: conditional([r for r in rows if r["truth"] == truth]) for truth in ("block", "ship")
    }
    result["by_half"] = {
        name: conditional([r for r in rows if r["late"] == late])
        for late, name in enumerate(("early", "late"))
    }
    result["false_clear"] = result["by_truth"]["block"]
    result["false_block"] = result["by_truth"]["ship"]
    return result


def contrast(edge, tasks, audits):
    def drop(task):
        return (task["lost"] - task["recovered"]) / task["n"]

    worst = max(tasks, key=drop)
    item = dict(**edge, trials=REPS, worst_task=worst["task"], worst_net_drop=drop(worst))
    for m in METHODS:
        item[m + "_calls"] = audits[m]["calls"] / REPS
        item[m + "_errors"] = audits[m]["errors"]
    delta = item["routed_calls"] - item["uniform_calls"]
    return dict(**item, delta_vs_uniform=delta, saving_vs_uniform=-delta / item["uniform_calls"])


def prices(sequence):
    """Rebuild one-pass bills directly by counting completed checkpoints.

    With E adjacent edges, a cold chain needs E full checkpoints plus only
    the final sampled candidate. This identity checks the completion charges
    independently of the original calculation from unscored items.
    """
    first = sequence[0]
    run, mode, e = first["run"], first["mode"], len(sequence)
    mixture, size, seed = run.rsplit("-", 2)
    refs = len({r["ref"] for r in sequence})
    scenarios = ["reused", "cold"]
    if mode == "next":
        scenarios.extend(("chain", "chain_reused", "chain_complete"))
    samples = {m: sum(r[m + "_calls"] for r in sequence) for m in METHODS}
    for m in METHODS:
        for s in scenarios:
            initial = dict(reused=0, cold=refs, chain=1, chain_reused=0, chain_complete=1)[s] * N
            full = initial + e * N

            def total(method):
                if s == "chain_complete":
                    return full
                if s.startswith("chain"):
                    return initial + (e - 1) * N + sequence[-1][method + "_calls"]
                return initial + samples[method]

            bill = total(m)
            out = dict(
                run=run,
                mode=mode,
                mixture=mixture,
                size=size,
                seed=seed,
                scenario=s,
                method=m,
                edges=e,
                sampled_calls=samples[m],
                reference_calls=initial,
                completion_calls=bill - initial - samples[m],
                total_calls=bill,
                census_calls=full,
            )
            for base in ("census", *METHODS[:-1]):
                comparator = full if base == "census" else total(base)
                out["delta_vs_" + base] = bill - comparator
                out["saving_vs_" + base] = (comparator - bill) / comparator
            yield out


def portfolio(bills):
    """Every training seed receives equal weight in relative savings."""
    n = len(bills)
    result = dict(
        trajectories=n,
        edges=sum(b["edges"] for b in bills),
        trajectories_beating_uniform=sum(b["delta_vs_uniform"] < 0 for b in bills),
    )
    for field in (
        "sampled_calls",
        "reference_calls",
        "completion_calls",
        "total_calls",
        "census_calls",
    ):
        result[field] = sum(b[field] for b in bills)
    result["mean_calls_per_edge"] = result["total_calls"] / result["edges"]
    result["trajectory_mean_calls_per_edge"] = (
        math.fsum(b["total_calls"] / b["edges"] for b in bills) / n
    )
    for base in ("census", *METHODS[:-1]):
        gains = tuple(b["saving_vs_" + base] for b in bills)
        result["saving_vs_" + base] = math.fsum(gains) / n
        result["delta_vs_" + base] = sum(b["delta_vs_" + base] for b in bills)
        result["ci95_vs_" + base] = interval(gains)
    return result


def recover(mode, evidence):
    """Recover all estimates before consulting the summary."""
    rows = []
    groups = defaultdict(list)
    by_method = defaultdict(list)
    for edge, tasks, audits in evidence:
        if edge["mode"] != mode:
            continue
        item = contrast(edge, tasks, audits)
        groups[edge["run"]].append(item)
        rows.append(item)
        for m, audit in audits.items():
            by_method[m].append(audit)
    rows.sort(key=lambda r: (-r["delta_vs_uniform"], r["run"], r["step"]))
    bills = [b for name in sorted(groups) for b in prices(groups[name])]
    primary = "reused" if mode == "next" else "cold"
    estimates = {m: method_report(by_method[m]) for m in METHODS}
    routed = [b for b in bills if b["scenario"] == primary and b["method"] == "routed"]
    costs = {
        s: {
            m: portfolio([b for b in bills if b["scenario"] == s and b["method"] == m])
            for m in METHODS
        }
        for s in sorted({b["scenario"] for b in bills})
    }
    by_size = {s: portfolio([b for b in routed if b["size"] == s]) for s in ("750M", "1B")}
    by_mix = {m: portfolio([b for b in routed if b["mixture"] == m]) for m in MIXTURES}
    without = {m: portfolio([b for b in routed if b["mixture"] != m]) for m in MIXTURES}
    p = costs[primary]["routed"]
    checks = dict(
        primary_full_panel=mode == "next",
        saving_above_3pct=p["saving_vs_uniform"] > 0.03,
        lower_above_zero=p["ci95_vs_uniform"][0] > 0,
        both_sizes_improve=min(b["saving_vs_uniform"] for b in by_size.values()) > 0,
        false_clear_below_cap=estimates["routed"]["false_clear"]["below_cap"] is True,
        false_block_below_cap=estimates["routed"]["false_block"]["below_cap"] is True,
    )
    summary = dict(
        edges=len(rows),
        methods=estimates,
        costs=costs,
        comparison_scenario=primary,
        net_blocks=sum(r["truth"] == "block" for r in rows),
        retention_blocks=sum(r["retention"] == "block" for r in rows),
        net_blocks_with_nondecreasing_accuracy=sum(
            r["truth"] == "block" and r["new"] >= r["old"] for r in rows
        ),
        net_only=sum(r["truth"] == "block" and r["retention"] == "ship" for r in rows),
        retention_only=sum(r["truth"] == "ship" and r["retention"] == "block" for r in rows),
        edges_costing_more=sum(r["delta_vs_uniform"] > 0 for r in rows),
        edges_costing_less=sum(r["delta_vs_uniform"] < 0 for r in rows),
        by_size=by_size,
        by_mixture=by_mix,
        leave_one_out=without,
        worst=rows[0],
        worst_relative=min(rows, key=lambda r: r["saving_vs_uniform"]),
        worst_run=min(routed, key=lambda b: b["saving_vs_uniform"]),
        claim=dict(substantial=all(checks.values()), checks=checks),
    )
    if mode == "next":
        summary["completion"] = {}
        for key in ("reused", "chain_reused", "chain", "chain_complete"):
            c = costs[key]["routed"]
            gain = c["saving_vs_uniform"]
            summary["completion"][key] = dict(
                saving_vs_uniform=gain,
                saving_vs_census=c["saving_vs_census"],
                advantage_over_uniform=gain > 0,
                clears_cost_threshold=gain > 0.03 and c["ci95_vs_uniform"][0] > 0,
            )
    return summary, bills, rows


def verify(folder, *, exact=False, progress=None):
    """Check archived DataDecide files without importing the experiment code."""
    source, dest = folder / "checkpoints", folder / "trajectory"
    expected_logs = {f"{m}-{s}-{i}.csv.gz" for m in MIXTURES for s, i in SCHEDULE}
    require(
        {p.name for p in dest.glob("*.csv.gz")} == expected_logs, "expected 18 held-out ledgers"
    )
    missed, evidence = [], []
    count = 0
    for name, frames in populations(source):
        count += len(frames[0])
        evidence.extend(replay(name, frames, dest / (name + ".csv.gz"), missed, exact=exact))
        if progress:
            progress(name)
    require(count == 543 and len(evidence) == 951, "incomplete checkpoint census")
    check_table(dest / "outcomes.csv", (t for _, tasks, _ in evidence for t in tasks))
    check_table(dest / "edges.csv", (r for _, _, audits in evidence for r in audits.values()))

    recovered, bills, contrasts = {}, [], []
    for mode in ("next", "anchor"):
        report, run_rows, ranked = recover(mode, evidence)
        recovered[mode] = report
        bills.extend(run_rows)
        contrasts.extend(ranked)
    check_table(dest / "runs.csv", bills)
    check_table(dest / "counterexamples.csv", contrasts)
    published = json.loads(
        (dest / "summary.json").read_text(encoding="utf8"), object_pairs_hook=unique_fields
    )
    require(published.keys() == {"panel", "assumptions", "next", "anchor"}, "report schema")
    compare(
        dict(
            checkpoints=count,
            trajectories=len(expected_logs),
            questions=N,
            tasks=TASKS,
            repetitions=REPS,
            partial_mode=False,
        ),
        published["panel"],
        "panel",
    )
    for key, expected in (
        ("bootstrap_seed", SEED),
        ("bootstrap_resamples", BOOT),
        ("cap_per_direction", 1 / 40),
    ):
        compare(expected, published["assumptions"][key], key)
    for mode, report in recovered.items():
        compare(report, published[mode], mode)
    return recovered, missed


def demo(report, missed, *, exact=False):
    """Short interview walkthrough. All numbers come from the reconstruction."""
    main, alt = report["next"], report["anchor"]
    total = (main["edges"] + alt["edges"]) * REPS * len(METHODS)
    print(f"Verified {total:,} audits across 18 runs and 543 checkpoints.")
    print(
        f"Adjacent pairs blocked {main['net_blocks']} of {main['edges']} by net loss "
        f"and {main['retention_blocks']} by retention."
    )
    costs = main["costs"]
    warm = costs["reused"]["routed"]
    low, high = warm["ci95_vs_uniform"]
    print(
        f"Routed savings with existing references were {warm['saving_vs_uniform']:.2%} "
        f"vs anytime uniform and {warm['saving_vs_fixed']:.2%} vs six looks."
    )
    print(f"The descriptive 95% trajectory interval vs anytime spans {low:.2%} to {high:.2%}.")
    print(
        f"Fresh references {costs['cold']['routed']['saving_vs_uniform']:.2%}  |  "
        f"Shared blocks {alt['costs']['cold']['routed']['saving_vs_uniform']:.2%}  |  "
        f"Chain {costs['chain']['routed']['saving_vs_uniform']:.2%}  |  "
        f"Complete all {costs['chain_complete']['routed']['saving_vs_uniform']:.2%}"
    )
    model = main["methods"]["routed"]
    fc, fb = model["false_clear"], model["false_block"]
    print(
        f"False clears {fc['errors']}/{fc['trials']:,}  |  "
        f"False blocks {fb['errors']}/{fb['trials']:,}"
    )
    case = next((x for x in missed if x["mode"] == "next"), None)
    if case:
        t = case["task"]
        print(
            f"Missed block on {case['run']} at {case['ref']} -> {case['step']}, "
            f"seed {case['seed']}, {case['calls']:,} calls over {case['rounds']} rounds."
        )
        print(
            f"{t['task']} lost {t['lost']} and recovered {t['recovered']}. "
            f"Net loss {t['lost'] - t['recovered']} exceeded the allowed {3 * t['n'] // 100}."
        )
    worst = main["worst"]
    print(
        f"Largest overrun on {worst['run']} at {worst['ref']} -> {worst['step']}, "
        f"{worst['delta_vs_uniform']:,.2f} extra questions per audit."
    )
    if exact:
        print("Reconstructed all five policies, including pilots, focus, stop, reason and charge.")
    else:
        print("Checked the recorded decisions. Add --exact to regenerate the samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=ROOT / "results",
        help="Directory containing checkpoints/ and trajectory/",
    )
    parser.add_argument(
        "--exact", action="store_true", help="also replay all samples and stopping rules"
    )
    args = parser.parse_args()
    try:
        progress = (lambda name: print("Replayed", name, flush=True)) if args.exact else None
        demo(*verify(args.folder, exact=args.exact, progress=progress), exact=args.exact)
    except (
        ValueError,
        OSError,
        EOFError,
        KeyError,
        zipfile.BadZipFile,
        struct.error,
        SyntaxError,
        csv.Error,
        zlib.error,
        TypeError,
    ) as exc:
        parser.exit(1, f"Verification failed for {exc}\n")
