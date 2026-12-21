"""Verify the incumbent-release archive with Python 3.10+ and no site packages.

Default checks are conditional on the sampled depths and decisions. They check
necessary completion bounds and feasible fresh-cache intersections. --exact
also regenerates every order, integer test and fresh-cache purchase from the
Boolean archive, without importing the production scheduler or NumPy.
"""

import argparse
import csv
from dataclasses import dataclass
import gzip
from itertools import pairwise, tee
import json
from pathlib import Path
from statistics import fmean, quantiles
from zipfile import ZipFile

from verify_chains import LIMIT, OFFSETS, REPS, SCALE, SIZES, permutation
from verify_trajectories import (
    N,
    SCHEDULE,
    SUITE,
    TASKS,
    array,
    bounded,
    check_table,
    compare,
    require,
    unique_fields,
)

ROOT = Path(__file__).resolve().parent / "results"
MIXTURES = ("dclm-baseline-top-10p", "dolma1.7-no-reddit", "falcon-with-cc")
POLICIES = ("fresh", "shared", "limited", "oracle_fresh", "oracle_shared")
HEADER = (
    "run rep policy offer ref step truth decision group reason rounds reference "
    "candidate paid reuse"
).split() + list(TASKS)
PATH_TOTALS = ("paid", "reuse", "false_clear", "false_block", "other_reference")
BOOTSTRAP_SEED = 904103


def schedule(name, size, seed, steps):
    """The nominal cadence is a comparator. The input array determines the actual offers."""
    require(
        len(steps) >= 2 and steps[0] > 0 and all(a < b for a, b in pairwise(steps)),
        name + " invalid step sequence",
    )
    _, first, last = SCHEDULE[size, seed]
    usual = set(range(first, last, first)) | {last}
    actual = set(steps)
    return dict(
        run=name, steps=len(steps), missing=sorted(usual - actual), extra=sorted(actual - usual)
    )


def panels(folder, *, mixtures=None, exclusions=frozenset()):
    """Check all manifests and load one trajectory of packed Boolean bytes at a time."""
    if mixtures is None:
        mixtures = MIXTURES
    names = set()
    require(exclusions <= {(mix, size, seed) for mix in mixtures for size,seed in SCHEDULE},
            "unknown exclusion")
    for mix in mixtures:
        source = folder / (mix + ".csv")
        with source.open(encoding="utf8", newline="") as stream:
            counts = {r["file"]: int(r["steps"]) for r in csv.DictReader(stream)}
        manifest = []
        # The offer stream is sorted by filename (14 before 2), the input
        # manifest by numeric training seed (2 before 14).
        for size, seed in sorted(SCHEDULE, key=lambda x: f"{x[0]}-{x[1]}"):
            if (mix,size,seed) in exclusions:
                continue
            name = f"{mix}-{size}-{seed}"
            filename = name + ".npz"
            count = counts.get(filename, 0)
            require(2 <= count <= 1_000_000 // N, name + " checkpoint count")
            names.add(filename)
            with ZipFile(folder / filename) as archive:
                layout = dict(sizes=SIZES, tasks=tuple(TASKS), identity=(SUITE,))
                require(
                    sorted(archive.namelist())
                    == sorted(k + ".npy" for k in (*layout, "steps", "hits")),
                    name + " archive members",
                )
                for key, target in layout.items():
                    shape = () if key == "identity" else (len(target),)
                    require(array(archive, key, shape) == target, name + " " + key)
                steps = array(archive, "steps", (count,))
                info = schedule(name, size, seed, steps)
                data = array(archive, "hits", (len(steps), N))
            manifest.append(
                dict(
                    mixture=mix,
                    size=size,
                    seed=seed,
                    steps=len(steps),
                    first=steps[0],
                    last=steps[-1],
                    items=N,
                    identity=SUITE,
                    file=filename,
                )
            )
            hits = [data[i : i + N] for i in range(0, len(data), N)]
            yield name, mix, size, steps, hits, info
        manifest.sort(key=lambda r: (r["size"], r["seed"]))
        check_table(source, manifest)
    require({f.name for f in folder.glob("*.npz")} == names, "unexpected input trajectory")


def stake(n, t, m, h, boundary):
    """Clear the common denominator of the variance and squared mean gap."""
    r = n - t
    need = boundary - m
    a = t + 32
    delta = need * a - m * r
    variance = (h + 4) * a - m * m
    return min(230, max(0, 256 * delta * (r - need) * a // (variance * r * r + delta * delta)))


def update(wealth, n, t, m, h, boundary, batch, sign):
    """Use one predictable stake and round down at each individual observation."""
    m *= sign
    fraction = stake(n, t, m, h, boundary)
    if not fraction or not wealth:
        return wealth
    left, need = n - t, boundary - m
    for raw in batch:
        if not -left <= need < left:
            break
        x = raw * sign
        divisor = 256 * (left - need)
        wealth = wealth * (divisor + fraction * (need - left * x)) // divisor
        left -= 1
        need -= x
    return wealth


def evidence(previous, candidate, offset, order):
    """One task's sequence of round-end evidence, independent of risk budget."""
    n = len(order)
    k = 3 * n // 100 + 1
    m = h = 0
    clear = block = SCALE
    for start in range(0, n, 64):
        batch = [previous[offset + q] - candidate[offset + q] for q in order[start : start + 64]]
        depth = start + len(batch)
        end = m + sum(batch)
        remaining = n - depth
        if end - remaining >= k or end + remaining < k:
            yield depth, ("block" if end - remaining >= k else "ship"), 0, 0
            return
        clear = update(clear, n, start, m, h, k, batch, 1)
        block = update(block, n, start, m, h, 1 - k, batch, -1)
        yield depth, None, clear, block
        m = end
        h += len(batch) - batch.count(0)


def decide(traces, den):
    """Synchronize tasks, charging the full last round before selecting the first veto."""
    depths = [0] * len(traces)
    active = list(range(len(traces)))
    reason = "count"
    rounds = 0
    while active:
        rounds += 1
        pending = []
        veto = None
        for g in active:
            depths[g], certain, clear, block = next(traces[g])
            if certain == "block" or block >= den * SCALE * len(traces):
                if veto is None:
                    veto = g, ("count" if certain else "wealth")
            elif certain == "ship":
                continue
            elif clear >= den * SCALE:
                reason = "wealth"
            else:
                pending.append(g)
        if veto is not None:
            return "block", veto[0], veto[1], rounds, tuple(depths)
        active = pending
    return "ship", -1, reason, rounds, tuple(depths)


def exact_votes(previous, candidate, orders, denominators):
    """Reuse one sequence of evidence for both disclosure budgets on the same pair."""
    streams = [
        tee(evidence(previous, candidate, start, order), len(denominators))
        for start, order in zip(OFFSETS[:-1], orders, strict=True)
    ]
    return {den: decide([s[j] for s in streams], den) for j, den in enumerate(denominators)}


def bounds(vote, losses, label):
    """Necessary conditions from the full net losses, even without sampled IDs."""
    decision, group, reason, rounds, depths = vote
    ship = decision == "ship"
    require(
        decision in ("ship", "block")
        and reason in ("count", "wealth")
        and all(0 < d <= n and (d == n or d % 64 == 0) for d, n in zip(depths, SIZES, strict=True))
        and rounds == (max(depths) + 63) // 64,
        label + " depths or stop",
    )
    require(
        (
            group == -1
            if ship
            else 0 <= group < len(depths) and (depths[group] + 63) // 64 == rounds
        ),
        label + " blocking task",
    )
    possible = []
    forced = []
    for g, (n, d, k, loss) in enumerate(zip(SIZES, depths, LIMIT, losses, strict=True)):
        left = n - d
        lo, hi = max(-d, loss - left), min(d, loss + left)
        if g == group:
            require(
                hi + left >= k and (hi - left >= k if reason == "count" else lo - left < k),
                label + " impossible block",
            )
        elif ship or g < group or (d + 63) // 64 < rounds:
            require(lo - left < k, label + " forced veto")
        possible.append(lo + left < k)
        forced.append(hi + left < k)
    if ship:
        require(
            all(possible) if reason == "count" else not all(forced), label + " impossible clear"
        )


class Cache:
    """The only retained answers belong to the current incumbent.

    For a shared order these are prefixes. For fresh orders the quick pass
    propagates per-task lower and upper cardinalities plus an exact total.
    The exact pass keeps task-relative ID sets instead.
    """

    def __init__(self):
        self.low = self.high = (0,) * len(SIZES)
        self.total = 0
        self.items = tuple(frozenset() for _ in SIZES)

    def account(self, depths, reuse, ship, fresh, label, items=None):
        if not fresh:
            require(reuse == sum(map(min, self.low, depths)), label + " shared reuse")
            self.low = depths if ship else tuple(map(max, self.low, depths))
            return
        if items is not None:
            require(
                reuse == sum(len(x & y) for x, y in zip(self.items, items, strict=True)),
                label + " fresh reuse",
            )
            self.items = (
                items if ship else tuple(x | y for x, y in zip(self.items, items, strict=True))
            )
            return

        low = sum(max(0, x + d - n) for x, d, n in zip(self.low, depths, SIZES, strict=True))
        high = sum(map(min, self.high, depths))
        require(
            max(low, self.total + sum(depths) - N) <= reuse <= min(high, self.total),
            label + " infeasible fresh reuse",
        )
        if ship:
            self.low = self.high = depths
            self.total = sum(depths)
            return
        self.total += sum(depths) - reuse
        lower = tuple(map(max, self.low, depths))
        upper = tuple(min(n, d + x) for x, d, n in zip(self.high, depths, SIZES, strict=True))
        slack_low = sum(upper) - self.total
        slack_high = self.total - sum(lower)
        require(min(slack_low, slack_high) >= 0, label + " impossible retained cache")
        self.low = tuple(max(a, b - slack_low) for a, b in zip(lower, upper, strict=True))
        self.high = tuple(min(b, a + slack_high) for a, b in zip(lower, upper, strict=True))


@dataclass
class State:
    incumbent: int = 0
    paid: int = 0
    reuse: int = 0
    false_clear: int = 0
    false_block: int = 0
    other_reference: int = 0
    history: tuple = ()


def release_truth(totals):
    """Indices before the first offer and after every full-evaluation decision."""
    path = [0]
    blocks = longest = streak = 0
    for j in range(1, len(totals)):
        prior = path[-1]
        veto = any(x - y >= k for x, y, k in zip(totals[prior], totals[j], LIMIT, strict=True))
        path.append(prior if veto else j)
        blocks += veto
        streak = streak + 1 if veto else 0
        longest = max(streak, longest)
    return path, blocks, longest


def draw(name, rep, marker="all"):
    return tuple(permutation("release/" + name, rep, g, marker) for g in range(len(TASKS)))


def check_run(name, steps, hits, rows, *, exact=False, reps=REPS, census=None):
    """Consume one filename's records. Verify both live and forced paths for each draw."""
    totals = [tuple(row.count(1, a, b) for a, b in pairwise(OFFSETS)) for row in hits]
    oracle, blocks, streak = release_truth(totals)
    if census is not None:
        for i, (previous, retained) in enumerate(pairwise(oracle)):
            census.append(
                dict(
                    run=name,
                    offer=i,
                    ref=steps[previous],
                    step=steps[i + 1],
                    truth="block" if previous == retained else "ship",
                )
            )
    offers = len(steps) - 1
    bills = []
    for rep in range(reps):
        states = {p: State() for p in POLICIES}
        cache = {p: Cache() for p in POLICIES}
        ledger = {p: [next(rows, None) for _ in range(offers)] for p in POLICIES}
        shared = draw(name, rep) if exact else None
        for i in range(offers):
            j = i + 1
            criteria = {}
            for p, state in states.items():
                key = (p.endswith("fresh"), state.incumbent)
                den = 40 * offers * (2048 if p == "limited" and i else 1)
                criteria.setdefault(key, set()).add(den)
            fresh_order = draw(name, rep, i) if exact else None
            computed = {}
            if exact:
                for (fresh, ref), budgets in criteria.items():
                    computed[fresh, ref] = exact_votes(
                        hits[ref], hits[j], fresh_order if fresh else shared, sorted(budgets)
                    )
            # Live and forced copies use identical orders. Identical pairs and
            # risk budgets must reproduce every depth even after reconvergence.
            duplicate = {}
            charged = {}
            samples = {}
            for p, state in states.items():
                label = f"{name} rep {rep} {p} offer {i}"
                row = ledger[p][i]
                ref = state.incumbent
                fresh = p.endswith("fresh")
                forced = p.startswith("oracle_")
                den = 40 * offers * (2048 if p == "limited" and i else 1)
                require(
                    row is not None
                    and None not in row
                    and None not in row.values()
                    and (
                        row["run"],
                        row["rep"],
                        row["policy"],
                        row["offer"],
                        row["ref"],
                        row["step"],
                    )
                    == (name, str(rep), p, str(i), str(steps[ref]), str(steps[j])),
                    label + " identity",
                )
                losses = tuple(a - b for a, b in zip(totals[ref], totals[j], strict=True))
                truth = (
                    "block" if any(x >= k for x, k in zip(losses, LIMIT, strict=True)) else "ship"
                )
                require(row["truth"] == truth, label + " local truth")
                depths = tuple(int(row[k]) for k in TASKS)
                decision = row["decision"]
                vote = decision, int(row["group"]), row["reason"], int(row["rounds"]), depths
                bounds(vote, losses, label)
                if exact:
                    require(computed[fresh, ref][den] == vote, label + " exact audit")
                require(
                    duplicate.setdefault((fresh, ref, den), vote) == vote, label + " paired control"
                )
                candidate = sum(depths)
                reference = int(row["reference"])
                reuse = int(row["reuse"])
                paid = int(row["paid"])
                require(
                    candidate == int(row["candidate"])
                    and reuse == candidate - reference
                    and paid == candidate + reference,
                    label + " item charges",
                )
                bill_key = (fresh, ref, state.history, depths)
                require(charged.setdefault(bill_key, reuse) == reuse, label + " paired reuse")
                items = None
                if exact and fresh:
                    if depths not in samples:
                        samples[depths] = tuple(
                            frozenset(order[:d])
                            for order, d in zip(fresh_order, depths, strict=True)
                        )
                    items = samples[depths]
                ship = (truth if forced else decision) == "ship"
                cache[p].account(depths, reuse, ship, fresh, label, items)
                state.history = (depths,) if ship else state.history + (depths,)
                state.incumbent = j if ship else ref
                state.other_reference += ref != oracle[i]
                state.false_clear += decision == "ship" and truth == "block"
                state.false_block += decision == "block" and truth == "ship"
                state.paid += paid
                state.reuse += reuse
                require(not forced or state.incumbent == oracle[j], label + " forced reference")
        for p, state in states.items():
            bills.append(
                dict(
                    run=name,
                    rep=rep,
                    policy=p,
                    offers=offers,
                    census=N * len(steps),
                    **{k: getattr(state, k) for k in PATH_TOTALS},
                    final=steps[state.incumbent],
                    oracle_final=steps[oracle[-1]],
                )
            )
    return bills, blocks, streak


def effects(values):
    """Equal training-run weights and a fresh seeded bootstrap for each comparator."""
    n = len(values)
    stream = bounded(n, BOOTSTRAP_SEED)
    effects = [x[2] for x in values]
    means = [sum(effects[next(stream)] for _ in range(n)) / n for _ in range(10000)]
    q = quantiles(means, n=40, method="inclusive")

    def groups(column):
        return {
            name: fmean(row[2] for row in values if row[column] == name)
            for name in sorted({x[column] for x in values})
        }

    return dict(mean=fmean(effects), lo=q[0], hi=q[-1], by_size=groups(1), by_mixture=groups(0))


def summarize(runs, details=None):
    """Rebuild all policy totals and the predeclared materiality decision."""
    costs = {
        p: dict(
            paths=0,
            paid=0,
            reuse=0,
            false_clear=0,
            false_block=0,
            any_error=0,
            other_reference=0,
            wrong_final=0,
        )
        for p in POLICIES
    }
    live, forced = [], []
    blocks = longest = checkpoints = 0
    for mix, size, count, bills, rejected, streak in runs:
        paid = {p: 0 for p in POLICIES}
        blocks += rejected
        longest = max(longest, streak)
        checkpoints += count
        for row in bills:
            p = row["policy"]
            paid[p] += row["paid"]
            dest = costs[p]
            for key in PATH_TOTALS:
                dest[key] += row[key]
            dest["paths"] += 1
            dest["any_error"] += bool(row["false_clear"] or row["false_block"])
            dest["wrong_final"] += row["final"] != row["oracle_final"]
        live.append((mix, size, 1 - paid["shared"] / paid["fresh"]))
        forced.append((mix, size, 1 - paid["oracle_shared"] / paid["oracle_fresh"]))
        if details is not None:
            details.append(
                dict(
                    run=bills[0]["run"],
                    mixture=mix,
                    size=size,
                    steps=count,
                    blocks=rejected,
                    longest=streak,
                    live=live[-1][2],
                    forced=forced[-1][2],
                    **paid,
                )
            )
    primary, control = effects(live), effects(forced)
    material = (
        primary["lo"] > 0.05
        and control["lo"] > 0.05
        and min(primary["by_mixture"].values()) > 0
        and costs["shared"]["paid"] < REPS * checkpoints * N
        and all(40 * costs[p]["any_error"] < costs[p]["paths"] for p in POLICIES[:3])
    )
    return dict(
        runs=len(runs),
        checkpoints=checkpoints,
        offers=checkpoints - len(runs),
        oracle_blocks=blocks,
        longest_rejection_streak=longest,
        policies=costs,
        live=primary,
        forced=control,
        material=material,
    )


def verify(root=ROOT, *, exact=False, progress=None):
    root = Path(root)
    output = root / "decisions"
    runs, census, schedules, details = [], [], [], []
    with gzip.open(output / "offers.csv.gz", "rt", encoding="utf8", newline="") as source:
        rows = csv.DictReader(source)
        require(rows.fieldnames == HEADER, "unexpected offer schema")
        for name, mix, size, steps, hits, info in panels(root / "decision_inputs"):
            schedules.append(info)
            bills, blocks, streak = check_run(
                name, steps, hits, rows, exact=exact, reps=REPS, census=census
            )
            runs.append((mix, size, len(steps), bills, blocks, streak))
            if progress:
                progress(name)
        require(next(rows, None) is None, "extra offers")
    check_table(output / "paths.csv", (row for run in runs for row in run[3]))
    report = summarize(runs, details)
    check_table(output / "census.csv", census)
    check_table(output / "runs.csv", details)
    archived_schedule = json.loads(
        (output / "schedule.json").read_text(encoding="utf8"), object_pairs_hook=unique_fields
    )
    compare(schedules, archived_schedule, "schedule")
    recorded = json.loads(
        (output / "summary.json").read_text(encoding="utf8"), object_pairs_hook=unique_fields
    )
    compare(report, recorded, "summary")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT, help="results directory")
    parser.add_argument(
        "--exact", action="store_true", help="replay every order and stopping decision"
    )
    args = parser.parse_args()
    progress = (lambda name: print("Replayed", name, flush=True)) if args.exact else None
    result = verify(args.root, exact=args.exact, progress=progress)
    print(
        f"Verified {result['runs']} trajectories, {result['offers']} offers, "
        f"{result['oracle_blocks']} census blocks. Longest rejection streak "
        f"{result['longest_rejection_streak']}."
    )
    for key in ("live", "forced"):
        r = result[key]
        print(f"{key} saving {r['mean']:.2%}, descriptive interval {r['lo']:.2%} to {r['hi']:.2%}.")
    for name, r in result["policies"].items():
        print(
            f"{name} paid {r['paid']:,}, reused {r['reuse']:,}, "
            f"errors on {r['any_error']}/{r['paths']} paths, wrong final on {r['wrong_final']}."
        )
    print("Materiality criteria met." if result["material"] else "Materiality criteria unmet.")
    print(
        "Replayed all sampled decisions and fresh hits."
        if args.exact
        else "Checked stop bounds and fresh overlap bounds. Use --exact for full seeded replay."
    )


if __name__ == "__main__":
    main()
