"""Check the cold-chain archive offline with Python 3.10+ and no site packages.

Inputs are the correctness matrices and stopping ledger. Add --exact to
regenerate every seeded stop, cache intersection and model switch. See
docs/CHAIN-CHECKS.md for what these records can establish.
"""

import argparse
import csv
import json
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path
from statistics import fmean, quantiles
from zipfile import ZipFile

from verify_trajectories import (
    N,
    SCHEDULE,
    SUITE,
    TASKS,
    array,
    bounded,
    check_table,
    compare,
    pcg_words,
    require,
    unique_fields,
)

MIXES = ("dolma1.7-no-code", "falcon", "fineweb-pro")
POLICIES = ("fresh", "shared")
REPS = 32
SIZES = tuple(TASKS.values())
LIMIT = tuple(3 * n // 100 + 1 for n in SIZES)
OFFSETS = tuple(accumulate(SIZES, initial=0))
WINDOWS = (0, 64, 128, 256, 512, 1024, 2048, 4096)
SCALE = 1 << 40
MISS = ("fineweb-pro-750M-2", 11)
HEADER = (
    "run mixture size training_seed rep policy edge ref step truth decision group reason "
    "rounds reference candidate paid reuse submissions loads"
).split() + list(TASKS)


def panels(src):
    expected = set()
    for mix in MIXES:
        manifest = []
        for (size, seed), (_, first, last) in SCHEDULE.items():
            name = f"{mix}-{size}-{seed}"
            steps = set(range(first, last, first)) | {last}
            if name == "falcon-750M-2":
                steps -= {27500, 48750}
            if name == "fineweb-pro-1B-5":
                steps.add(62250)
            steps = tuple(sorted(steps))
            filename = name + ".npz"
            expected.add(filename)
            manifest.append(
                dict(
                    mixture=mix,
                    size=size,
                    seed=seed,
                    steps=len(steps),
                    first=first,
                    last=last,
                    items=N,
                    identity=SUITE,
                    file=filename,
                )
            )
            with ZipFile(src / filename) as z:
                layout = dict(steps=steps, tasks=tuple(TASKS), sizes=SIZES, identity=(SUITE,))
                require(sorted(z.namelist()) == sorted(k + ".npy" for k in (*layout, "hits")), name)
                for k, target in layout.items():
                    shape = () if k == "identity" else (len(target),)
                    require(array(z, k, shape) == target, f"{name} {k}")
                raw = array(z, "hits", (len(steps), N))
            yield (name, mix, size, seed), steps, [raw[i : i + N] for i in range(0, len(raw), N)]
        check_table(src / (mix + ".csv"), manifest)
    require({p.name for p in src.glob("*.npz")} == expected, "extra panel")


def census(hits):
    """A net loss counts recoveries with the opposite sign."""
    totals = [[row.count(1, a, b) for a, b in pairwise(OFFSETS)] for row in hits]
    return [tuple(x - y for x, y in zip(a, b)) for a, b in pairwise(totals)]


def prefix(old, new, window):
    """Each bit marks one reference window containing a new purchase."""
    mask = misses = 0
    for p, d, n in zip(old or (0,) * len(new), new, SIZES, strict=True):
        stop = (d + window - 1) // window
        end = min(n, stop * window)
        if end > p:
            misses += end - p
            mask |= (1 << stop) - (1 << (p // window))
    return misses, mask.bit_count(), 1 + int(old is None) + 2 * (mask >> 1).bit_count()


def permutation(run, rep, g, marker="all"):
    """Reverse Fisher-Yates with bit-mask rejection for the inclusive index."""
    material = f"chain-1/{run}/{rep}/{marker}".encode()
    words = pcg_words(int.from_bytes(sha256(material).digest()[:16], "big"), g)
    order = list(range(SIZES[g]))
    for i in range(len(order) - 1, 0, -1):
        mask = (1 << i.bit_length()) - 1
        j = next(words) & mask
        while j > i:
            j = next(words) & mask
        order[i], order[j] = order[j], order[i]
    return order


def first_overlap(run, old, new):
    """Sample one fresh-order intersection per run, at replay zero, edge one."""
    batches = set()
    misses = 0
    for g, (p, x) in enumerate(zip(old, new, strict=True)):
        cache = set(permutation(run, 0, g, 0)[:p])
        for j, q in enumerate(permutation(run, 0, g, 1)[:x]):
            if q not in cache:
                misses += 1
                batches.add(j // 64)
    return misses, len(batches), 1 + 2 * len(batches - {0})


def purchases(orders, depths, cache):
    """Rebuild every score request and simulate one resident model by round."""
    current = []
    misses = 0
    needs = set()
    for g, (order, d) in enumerate(zip(orders, depths, strict=True)):
        ids = order[:d]
        current.append(frozenset(ids))
        require(len(current[-1]) == d, "duplicate or missing candidate score")
        prior = cache[g] if cache is not None else frozenset()
        for start in range(0, d, 64):
            batch = ids[start : start + 64]
            new = len(batch) - len(prior.intersection(batch))
            if new:
                misses += new
                needs.add(start // 64)

    # On later edges the preceding candidate is already resident. A round
    # with a fully cached reference sends just the candidate request.
    resident = None if cache is None else "R"
    submissions = loads = 0
    for turn in range((max(depths) + 63) // 64):
        for model in "RC" if turn in needs else "C":
            submissions += 1
            loads += resident != model
            resident = model
    return current, misses, submissions, loads


def seeded_path(run, rep, policy, hits):
    """Compute decisions and bills solely from answers and the public schedule."""
    # The incumbent verifier imports our order generator. Delay the reverse
    # import until both modules are initialized and an exact check is requested.
    from verify_decisions import decide, evidence

    den = 40 * (len(hits) - 1)
    cache = None
    for i, (before, after) in enumerate(pairwise(hits)):
        if i == 0 or policy == "fresh":
            marker = i if policy == "fresh" else "all"
            orders = [permutation(run, rep, g, marker) for g in range(len(SIZES))]
        traces = [
            evidence(before, after, offset, order)
            for offset, order in zip(OFFSETS[:-1], orders, strict=True)
        ]
        decision, group, reason, rounds, depths = decide(traces, den)
        cache, reference, submissions, loads = purchases(orders, depths, cache)
        candidate = sum(depths)
        yield dict(
            decision=decision,
            group=group,
            reason=reason,
            rounds=rounds,
            reference=reference,
            candidate=candidate,
            paid=reference + candidate,
            reuse=candidate - reference,
            submissions=submissions,
            loads=loads,
            **dict(zip(TASKS, depths, strict=True)),
        )


def check_edge(row, losses, old, expected=None):
    d = tuple(int(row[t]) for t in TASKS)
    rounds = int(row["rounds"])
    label = f"{row['run']} {row['policy']} rep {row['rep']} edge {row['edge']}"
    if expected is not None:
        for key, value in expected.items():
            require(row[key] == str(value), f"{label} exact replay of {key}")
    require(
        all(0 < x <= n and (x == n or x % 64 == 0) for x, n in zip(d, SIZES))
        and rounds == (max(d) + 63) // 64,
        label + " depths",
    )
    ship, group = row["decision"] == "ship", int(row["group"])
    count = row["reason"] == "count"
    require(
        row["decision"] in ("ship", "block")
        and row["reason"] in ("count", "wealth")
        and (group == -1 if ship else 0 <= group < len(d) and (d[group] + 63) // 64 == rounds),
        label + " outcome",
    )
    # Necessary completion bounds even without knowing the sampled IDs.
    # The prefix sum lies in [-x,x] and within 'left' of the known final loss.
    can_count, must_count = [], []
    for g, (x, n, m, k) in enumerate(zip(d, SIZES, losses, LIMIT, strict=True)):
        left = n - x
        lo, hi = max(-x, m - left), min(x, m + left)
        if g == group:
            require(
                hi + left >= k and (hi - left >= k if count else lo - left < k), label + " block"
            )
        elif ship or g < group or (x + 63) // 64 < rounds:
            require(lo - left < k, label + " forced blocker")
        can_count.append(lo + left < k)
        must_count.append(hi + left < k)
    if ship:
        require(all(can_count) if count else not all(must_count), label + " clearance")
    candidate = sum(d)
    misses, loads = int(row["reference"]), int(row["loads"])
    batches = int(row["submissions"]) - rounds
    require(
        int(row["candidate"]) == candidate
        and int(row["reuse"]) == candidate - misses
        and int(row["paid"]) == candidate + misses,
        label + " bill",
    )
    if old is None or row["policy"] == "shared":
        require((misses, batches, loads) == prefix(old, d, 64), label + " prefix overlap")
    else:
        # Each nonempty reference batch after the first round costs two swaps.
        first = loads == 2 * batches - 1
        require(
            loads == 1 + 2 * (batches - first) and first <= batches <= rounds - 1 + first,
            label + " fresh loads",
        )
        # Earliest eligible rounds maximize capacity simultaneously for every
        # task. At least x-p answers must be new and at most n-p can be new.
        low = high = 0
        for p, x, n in zip(old, d, SIZES):
            capacity = min(64 * batches, max(0, x - (0 if first else 64)))
            require(x - p <= capacity, label + " infeasible fresh overlap")
            low += max(0, x - p)
            high += min(capacity, n - p)
        require(max(low, batches) <= misses <= high, label + " infeasible fresh overlap")
        if row["rep"] == "0" and row["edge"] == "1":
            require(
                (misses, batches, loads) == first_overlap(row["run"], old, d),
                label + " seeded fresh overlap",
            )
    return d


def floor_cost(paths):
    """Rank-align neighboring empirical depths. Include both endpoints via zero padding."""
    previous = [0] * (len(paths) * len(paths[0][0]))
    variation = total = 0
    for edge in zip(*paths, strict=True):
        now = [x for task in zip(*edge, strict=True) for x in sorted(task)]
        total += sum(now)
        variation += sum(abs(a - b) for a, b in zip(now, previous, strict=True))
        previous = now
    return total + (variation + sum(previous)) // 2


def schedules(run, rep, path):
    models = len(path) + 1
    yield dict(run=run, rep=rep, window=0, paid=models * N, loads=models, unused=0)
    for window in WINDOWS[1:]:
        paid = loads = 0
        for old, new in pairwise([None, *path]):
            misses, _, visits = prefix(old, new, window)
            paid += sum(new) + misses
            loads += visits
        if window == 64:
            demand = paid
        yield dict(run=run, rep=rep, window=window, paid=paid, loads=loads, unused=paid - demand)


def capacity(windows):
    for w in WINDOWS:
        subset = [r for r in windows if r["window"] == w]
        row = dict(window=w, **{k: sum(r[k] for r in subset) for k in ("paid", "loads", "unused")})
        if not w:
            full = row["paid"]
            minimum = row["loads"]
        for p in (0, 100, 250, 500, 1000, 2000):
            row[f"saving_{p}"] = 1 - (row["paid"] + p * row["loads"]) / (full + p * minimum)
        extra = row["loads"] - minimum
        row["breakeven"] = (full - row["paid"]) / extra if extra else ""
        yield row


def bet(wealth, n, t, m, h, boundary, values):
    """Literal rational stake and a separate integer floor on every observation."""
    u, v = Fraction(boundary - m, n - t), Fraction(m, t + 32)
    variance = Fraction(h + 4, t + 32) - v * v
    a = max(0, min(230, (256 * (u - v) * (1 - u)) // (variance + (u - v) ** 2)))
    for x in values:
        r, need = n - t, boundary - m
        if -r <= need < r:
            wealth = int(wealth * (1 + Fraction(a * (need - r * x), 256 * (r - need))))
        t, m = t + 1, m + x
    return wealth, a


def check_miss(out, before, after, depths, losses, den):
    require(
        [task for task, m, k in zip(TASKS, losses, LIMIT) if m >= k] == ["boolq"],
        "wrong failing task",
    )
    history = [[] for _ in TASKS]
    orders = [permutation(*MISS, g) for g in range(len(TASKS))]

    def records():
        for start in range(0, max(depths), 64):
            for g, (task, d) in enumerate(zip(TASKS, depths, strict=True)):
                for q in orders[g][start : min(start + 64, d)]:
                    i = OFFSETS[g] + q
                    history[g].append(before[i] - after[i])
                    yield dict(
                        round=1 + start // 64,
                        id=i,
                        task=task,
                        row=q,
                        reference_correct=before[i],
                        candidate_correct=after[i],
                    )

    check_table(out / "miss_order.csv", records())
    trace = []
    for task, values, n, k, net in zip(TASKS, history, SIZES, LIMIT, losses, strict=True):
        clear = block = SCALE
        m = h = 0
        for t in range(0, len(values), 64):
            batch = values[t : t + 64]
            clear, a = bet(clear, n, t, m, h, k, batch)
            block, _ = bet(block, n, t, -m, h, 1 - k, (-x for x in batch))
            m += sum(batch)
            h += sum(map(abs, batch))
            end = t + len(batch)
            left = n - end
            certain = m + left < k
            require(
                certain or (m - left < k and block < len(TASKS) * den * SCALE), task + " blocked"
            )
            require((end == len(values)) == (certain or clear >= den * SCALE), task + " stopping")
            if task == "boolq":
                require(not certain, "unexpected deterministic miss")
                trace.append(
                    dict(
                        round=1 + t // 64,
                        task=task,
                        observed=end,
                        net_losses=m,
                        changes=h,
                        stake_over_256=a,
                        wealth_integer=str(clear),
                        wealth_ratio=clear / SCALE,
                        required=den,
                        unseen=left,
                        full_net_losses=net,
                        first_bad=k,
                    )
                )
    check_table(out / "miss_evidence.csv", trace)
    require(
        (trace[-1]["observed"], trace[-1]["net_losses"], trace[-1]["full_net_losses"])
        == (192, -19, 120),
        "unexpected BoolQ miss",
    )


def replay(identity, steps, hits, rows, out, *, exact=False):
    name, mix, size, _ = identity
    losses = census(hits)
    failed = [any(m >= k for m, k in zip(edge, LIMIT)) for edge in losses]
    edges = len(losses)
    base = dict(
        run=name,
        mixture=mix,
        size=size,
        edges=edges,
        blocked=sum(failed),
        census=N * len(steps),
        all_references=N * edges,
    )
    bills = {p: [] for p in POLICIES}
    paths = {p: [] for p in POLICIES}
    windows = []
    for rep in range(REPS):
        for policy in POLICIES:
            paid = uncached = loads = wrong_clear = wrong_block = 0
            path = []
            expected = seeded_path(name, rep, policy, hits) if exact else None
            for i, (a, b) in enumerate(pairwise(steps)):
                row = next(rows, None)
                truth = "block" if failed[i] else "ship"
                key = (*identity, rep, policy, i, a, b, truth)
                require(
                    row is not None
                    and None not in row
                    and None not in row.values()
                    and all(row[k] == str(v) for k, v in zip(HEADER, key)),
                    f"ledger {key}",
                )
                d = check_edge(
                    row,
                    losses[i],
                    path[-1] if path else None,
                    next(expected) if expected is not None else None,
                )
                path.append(d)
                paid += int(row["paid"])
                uncached += 2 * sum(d)
                loads += int(row["loads"])
                if row["decision"] != truth:
                    wrong_clear += failed[i]
                    wrong_block += not failed[i]
                    require(
                        (name, rep, policy, a, b, truth)
                        == (*MISS, "shared", 47500, 48750, "block"),
                        "unexpected error",
                    )
                    check_miss(out, hits[i], hits[i + 1], d, losses[i], 40 * edges)
            require(paid <= base["census"] and loads >= len(steps), "infeasible chain")
            paths[policy].append(path)
            bills[policy].append(
                dict(
                    **base,
                    rep=rep,
                    policy=policy,
                    paid=paid,
                    uncached=uncached,
                    loads=loads,
                    wrong_clear=wrong_clear,
                    wrong_block=wrong_block,
                )
            )
            if policy == "shared":
                windows.extend(schedules(name, rep, path))
    fresh, shared = ([r["paid"] for r in bills[p]] for p in POLICIES)
    floor = floor_cost(paths["shared"])
    require(floor <= sum(shared) and floor_cost(paths["fresh"]) <= sum(fresh), "prefix floor")
    ratios = [s / f for s, f in zip(shared, fresh)]
    run = dict(
        **base,
        shared=fmean(shared),
        fresh=fmean(fresh),
        effect=1 - sum(shared) / sum(fresh),
        versus_full=1 - fmean(shared) / base["census"],
        versus_references=1 - fmean(shared) / base["all_references"],
        shared_floor=floor / REPS,
        overrun_reps=sum(x > 1 for x in ratios),
        worst_ratio=max(ratios),
    )
    return run, bills["fresh"] + bills["shared"], windows


def effects(runs):
    values = [r["effect"] for r in runs]
    n = len(values)
    stream = bounded(n, 730101)
    means = [sum(values[next(stream)] for _ in range(n)) / n for _ in range(10_000)]
    cuts = quantiles(means, n=40, method="inclusive")
    return dict(
        runs=n,
        mean=fmean(values),
        lo=cuts[0],
        hi=cuts[-1],
        positive=sum(x > 0 for x in values),
        versus_full=fmean(r["versus_full"] for r in runs),
        versus_references=fmean(r["versus_references"] for r in runs),
    )


def charges(rows):
    def total(key):
        return sum(r[key] for r in rows)

    fails = sum(r["blocked"] > 0 for r in rows)
    passes = sum(r["edges"] > r["blocked"] for r in rows)
    clear = sum(r["wrong_clear"] > 0 for r in rows)
    block = sum(r["wrong_block"] > 0 for r in rows)
    minimum = total("edges") + len(rows)
    extra = total("loads") - minimum
    return dict(
        chains=len(rows),
        chains_with_failures=fails,
        chains_with_passes=passes,
        chains_false_clear=clear,
        chains_false_block=block,
        chains_any_error=sum(bool(r["wrong_clear"] or r["wrong_block"]) for r in rows),
        false_clear=total("wrong_clear"),
        false_block=total("wrong_block"),
        failing_pairs=total("blocked"),
        passing_pairs=total("edges") - total("blocked"),
        paid=total("paid"),
        uncached=total("uncached"),
        loads=total("loads"),
        census=total("census"),
        minimum_loads=minimum,
        questions_per_extra_load=(total("census") - total("paid")) / extra if extra else None,
        errors_below_cap=(not fails or 40 * clear < fails) and (not passes or 40 * block < passes),
    )


def verify(folder, *, exact=False):
    out = folder / "chains"
    runs, bills, windows = [], [], []
    with (out / "decisions.csv").open(encoding="utf8", newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == HEADER, "decisions header")
        for identity, steps, hits in panels(folder / "chain_inputs"):
            run, reps, plans = replay(identity, steps, hits, rows, out, exact=exact)
            runs.append(run)
            bills.extend(reps)
            windows.extend(plans)
        require(next(rows, None) is None, "extra decision")
    windows.sort(key=lambda r: (r["run"], r["rep"], r["window"]))
    check_table(out / "windows.csv", windows)
    check_table(out / "capacity.csv", capacity(windows))
    check_table(out / "runs.csv", runs)
    check_table(out / "replications.csv", bills)
    groups = {
        k: {x: effects([r for r in runs if r[k] == x]) for x in sorted({r[k] for r in runs})}
        for k in ("mixture", "size")
    }
    costs = {p: charges([r for r in bills if r["policy"] == p]) for p in POLICIES}
    require(costs["shared"]["false_clear"] == 1, "missing false clearance")
    overall = effects(runs)
    report = dict(
        overall=overall,
        groups=groups,
        charges=costs,
        comparisons=sum(r["edges"] for r in runs),
        failures=sum(r["blocked"] for r in runs),
        overrun_reps=sum(r["overrun_reps"] for r in runs),
        worst_ratio=max(r["worst_ratio"] for r in runs),
        empirical_floor=REPS * sum(r["shared_floor"] for r in runs),
        material=overall["lo"] > 0.05
        and overall["versus_full"] > 0
        and all(g["mean"] > 0 for g in groups["mixture"].values())
        and costs["shared"]["errors_below_cap"],
    )
    observed = json.loads(
        (out / "summary.json").read_text(encoding="utf8"), object_pairs_hook=unique_fields
    )
    compare(report, observed, "summary")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).resolve().parent / "results"
    )
    parser.add_argument(
        "--exact", action="store_true", help="rebuild all seeded decisions and purchases"
    )
    args = parser.parse_args()
    report = verify(args.root, exact=args.exact)
    overall = report["overall"]
    print(
        f"Verified {overall['runs']} runs, {report['comparisons']} pairs, {report['failures']} failures."
    )
    for policy, cost in report["charges"].items():
        print(
            f"{policy} paid {cost['paid']:,}, reused {cost['uncached'] - cost['paid']:,}, "
            f"{cost['loads']:,} loads, errors in {cost['chains_any_error']}/{cost['chains']} chains."
        )
    print(
        f"Mean savings {overall['mean']:.2%} (95% descriptive interval {overall['lo']:.2%} to {overall['hi']:.2%})."
    )
    print("Replayed the BoolQ false clearance. Net gain of 19 in 192, net loss of 120 overall.")
    if args.exact:
        count = REPS * len(POLICIES) * report["comparisons"]
        print(f"Replayed {count:,} seeded decisions, including purchases and loads.")
    else:
        print("Checked one fresh overlap per run. Add --exact to replay every decision and bill.")
