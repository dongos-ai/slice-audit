"""Reprice the five ARC replacement candidates offline with Python 3.10+.

Check the deposited likelihoods, timed answer traces, seeded within-task
orders, purchase counts and paired clocks. With --exact, also reconstruct
all 320 decisions independently, including task and cell scheduling and
integer profile stopping. The original implementation is scripts/scale.py.
Use --draws to list the replacement, total work and erroneous votes in
each screen. Draws 0 through 2 were timed and are part of the same 32.
Checking resident weight bytes and regenerating scores requires the model files.
Recorded clocks and the supplied choice lengths cannot authenticate themselves.
"""

import argparse
from collections import deque
import csv
import gzip
from hashlib import sha256
from itertools import accumulate, groupby, pairwise
import json
from math import isfinite
from pathlib import Path
from statistics import median

import verify_arc as arc
from verify_trajectories import pcg_words, require, unique_fields
from verify_weights import digest, read, small_file, vector

ROOT = arc.ROOT / "results"
SHAPES = {
    "70m": (512, 6),
    "160m": (768, 12),
    "410m": (1024, 24),
    "1b": (2048, 16),
    "1.4b": (2048, 24),
}
SIZES = tuple(SHAPES)
METHODS = ("census", "uniform", "routed")
SCREEN = "size rep method seed decision questions choices rounds".split()
TIMED = set(
    "rep method seed seconds peak_bytes peak_kib decision reason questions choices batches predictions".split()
)
FIELDS = set(
    "size revision identity hardware versions state direct lengths likelihoods predictions runs".split()
)
VERSIONS = {"torch", "transformers", "lm_eval", "numpy"}


def pins():
    folder = arc.ROOT / "docs"
    path = folder / "scale.json"
    lines = (folder / "SCALE.sha256").read_text(encoding="ascii").splitlines()
    require(
        [line.split()[0] for line in lines if line.split()[-1] == "docs/scale.json"]
        == [sha256(small_file(path)).hexdigest()],
        "scale release lock",
    )
    manifest = read(path)
    require(tuple(manifest) == SIZES, "candidate order")
    return {size: manifest[size]["revision"] for size in SIZES}


def calibration(folder):
    panels, choices = arc.census(folder)
    meta = read(folder / "step143000.json")
    with arc.archive(folder / "step143000.npz", meta["answers_sha256"]) as z:
        truth = vector(z, "truth", "|u1", 1, len(choices))
    return panels[143000]["hits"], truth, choices, meta


def identity(data, size, revision, meta):
    require(
        set(data) == FIELDS
        and data["size"] == size
        and data["revision"] == revision
        and data["identity"] == arc.IDENTITY,
        f"{size} candidate or ARC identity",
    )
    versions = data["versions"]
    require(
        data["hardware"] == meta["device"]
        and set(versions) == VERSIONS
        and all(isinstance(x, str) and x.strip() for x in (data["hardware"], *versions.values()))
        and all(versions[k] == meta[k] for k in VERSIONS - {"numpy"}),
        f"{size} environment",
    )
    # Untied vocab embeddings, final normalization, then weights and biases
    # for attention, feed-forward projections and two norms per block.
    d, layers = SHAPES[size]
    elements = 2 * 50304 * d + 2 * d + layers * (12 * d * d + 13 * d)
    state = data["state"]
    require(
        type(state["parameters"]) is type(state["elements"]) is int
        and state["parameters"] == 4 + 12 * layers
        and state["elements"] == elements
        and digest(state["sha256"]),
        f"{size} parameter layout",
    )


def winner(values, lengths):
    require(
        isinstance(values, list)
        and len(values) == len(lengths)
        and all(type(v) is float and isfinite(v) and v <= 0 for v in values),
        "invalid choice likelihoods",
    )
    # max retains the earliest tied index.
    return max(range(len(values)), key=lambda j: values[j] / lengths[j])


def predictions(data, choices):
    lengths, scores, pred = (data[k] for k in ("lengths", "likelihoods", "predictions"))
    n = len(choices)
    require(
        all(isinstance(a, list) and len(a) == n for a in (lengths, scores, pred)), "census size"
    )
    for i, (row, values, p) in enumerate(zip(lengths, scores, pred, strict=True)):
        require(
            isinstance(row, list)
            and len(row) == choices[i]
            and all(type(x) is int and x > 0 for x in row),
            f"choice lengths at {i}",
        )
        require(type(p) is int and p == winner(values, row), f"normalized answer at {i}")
    require(isinstance(data["direct"], list) and len(data["direct"]) == 12, "direct sample")
    for j, sample in enumerate(data["direct"]):
        i = j * (n - 1) // 11
        require(
            set(sample) == {"id", "values"} and type(sample["id"]) is int and sample["id"] == i,
            "direct question ID",
        )
        direct = sample["values"]
        require(
            winner(direct, lengths[i]) == pred[i]
            and max(abs(a - b) for a, b in zip(scores[i], direct, strict=True)) <= 0.05,
            f"direct agreement at {i}",
        )
    return pred


def score(prior, current):
    def correct(bits):
        return tuple(sum(bits[a:b]) for a, b in pairwise(accumulate(arc.SIZES, initial=0)))

    old, new = correct(prior), correct(current)
    delta = tuple(b - a for a, b in zip(old, new, strict=True))
    slack = tuple(d + 3 * n // 100 for d, n in zip(delta, arc.SIZES, strict=True))
    return dict(
        correct=new, delta=delta, slack=slack, decision="ship" if min(slack) >= 0 else "block"
    )


def permutation(seed, task):
    """Both policies initially sample unsplit cell 1. Entropy is [seed, task, 1].

    For these one-word seeds the packed integer below unpacks in SeedSequence
    to those three 32-bit words. The final zero pads the four-word pool.
    """
    words = pcg_words(seed | (task << 32) | (1 << 64), 0)
    start = sum(arc.SIZES[:task])
    order = list(range(start, start + arc.SIZES[task]))
    for i in range(len(order) - 1, 0, -1):
        mask = (1 << i.bit_length()) - 1
        j = next(words) & mask
        while j > i:
            j = next(words) & mask
        order[i], order[j] = order[j], order[i]
    return order


def sequential(run, prior, current):
    """Verify the pilot, then each queried prefix within its chosen cell."""
    orders = [permutation(run["seed"], g) for g in range(2)]
    batches = run["batches"]
    require(batches[0] == orders[0][:64] + orders[1][:64], "paired pilot order")
    flips = [sum(prior[q] != current[q] for q in order[:64]) for order in orders]
    queues, limits = [], []
    for g, order in enumerate(orders):
        split = run["method"] == "routed" and 100 * flips[1 - g] <= 12 * 64
        cells = {0: deque(), 1: deque()} if split else {None: deque()}
        for q in order[64:]:
            cells[prior[q] if split else None].append(q)
        queues.append(cells)
        limits.append(sum(not prior[q] for q in order) + 3 * len(order) // 100 + 1)
    wrong, remaining = [0, 0], list(arc.SIZES)
    for i, batch in enumerate(batches):
        last = -1
        for g, chunk in groupby(batch, key=lambda q: int(q >= arc.SIZES[0])):
            part = list(chunk)
            require(g > last and wrong[g] + remaining[g] >= limits[g], "inactive or repeated task")
            last = g
            if i:
                cells = queues[g]
                queue = cells[None if None in cells else prior[part[0]]]
                expected = [queue.popleft() for _ in range(min(64, len(queue)))]
                require(part == expected, "task or cell prefix")
            remaining[g] -= len(part)
            wrong[g] += sum(not current[q] for q in part)
        forced = any(a >= b for a, b in zip(wrong, limits))
        require(not forced or i == len(batches) - 1, "continued after decisive count")
    if run["decision"] == "ship":
        require(not forced and run["reason"] == "all_clear", "invalid clearance")
    else:
        require(
            run["decision"] == "block"
            and run["reason"] in ("count", "profile")
            and (
                forced
                if run["reason"] == "count"
                else any(wrong[g] < limits[g] <= wrong[g] + remaining[g] for g in range(2))
            ),
            "invalid block",
        )


def trial(run, pred, choices, prior, current, verdict):
    batches = run["batches"]
    require(
        isinstance(batches, list) and batches and all(isinstance(b, list) and b for b in batches),
        "empty trial batch",
    )
    ids = [q for batch in batches for q in batch]
    n = len(choices)
    require(
        len(ids) <= n
        and all(type(q) is int and 0 <= q < n for q in ids)
        and len(set(ids)) == len(ids),
        "invalid or duplicated question",
    )
    require(
        run["questions"] == len(ids) and run["choices"] == sum(choices[q] for q in ids),
        "trial charges",
    )
    require(
        run["predictions"] == [pred[q] for q in ids]
        and all(type(x) is int for x in run["predictions"]),
        "trial answer mismatch",
    )
    if run["method"] == "census":
        require(
            batches == [list(range(n))]
            and run["decision"] == verdict
            and run["reason"] == "census",
            "timed census",
        )
    else:
        sequential(run, prior, current)


def seed(size, rep):
    return 156000 + 100 * SIZES.index(size) + rep


def timed(data, choices, prior, current, verdict):
    size = data["size"]
    schedule = [(r, m) for r in range(3) for m in METHODS[r:] + METHODS[:r]]
    runs = data["runs"]
    require(isinstance(runs, list) and len(runs) == len(schedule), f"{size} trial count")
    out = {}
    for row, (rep, method) in zip(runs, schedule, strict=True):
        require(
            set(row) == TIMED
            and (row["rep"], row["method"], row["seed"]) == (rep, method, seed(size, rep))
            and all(
                type(row[k]) is int
                for k in ("rep", "seed", "questions", "choices", "peak_bytes", "peak_kib")
            )
            and arc.positive(row["seconds"], row["peak_bytes"], row["peak_kib"]),
            f"{size} trial rotation, seed or clock",
        )
        trial(row, data["predictions"], choices, prior, current, verdict)
        out[rep, method] = row
    return out


def screens(path, trials, choices):
    prefix = list(accumulate(sorted(choices), initial=0))
    # Both tasks enter the pilot. Thereafter a round may focus on one.
    # Uniform exhausts one sequence per task. A split allows up to two
    # partial chunks per task, one at the end of each cell.
    a, b = arc.SIZES
    max_a, max_b = ((n + 63) // 64 for n in arc.SIZES)
    uniform = {
        (min(a, i * 64) + min(b, j * 64), r)
        for i in range(1, max_a + 1)
        for j in range(1, max_b + 1)
        for r in range(max(i, j), i + j)
    }
    max_rounds = max_a + max_b + 1
    records = {}
    with path.open(encoding="utf8", newline="") as f:
        rows = csv.reader(f, strict=True)
        require(next(rows, None) == SCREEN, "screen header")
        for size in SIZES:
            for rep in range(32):
                for method in METHODS[1:]:
                    raw = next(rows, [])
                    require(len(raw) == len(SCREEN), "missing or malformed screen")
                    row = dict(zip(SCREEN, raw, strict=True))
                    for field in ("rep", "seed", "questions", "choices", "rounds"):
                        row[field] = int(row[field])
                    key = size, rep, method
                    q, r = row["questions"], row["rounds"]
                    require(
                        (row["size"], row["rep"], row["method"]) == key
                        and row["seed"] == seed(size, rep)
                        and row["decision"] in ("ship", "block")
                        and 1 <= r <= max_rounds
                        and max(128 + r - 1, 64 * (r + 1) - 4 * 63) <= q <= 128 * r
                        and (method != "uniform" or (q, r) in uniform),
                        f"{key} screen order or rounds",
                    )
                    arc.check_charge(row, prefix)
                    if rep < 3:
                        live = trials[size][rep, method]
                        require(
                            r == len(live["batches"])
                            and all(
                                row[k] == live[k] for k in ("decision", "choices", "questions")
                            ),
                            f"{key} timed screen mismatch",
                        )
                    if q == len(choices):
                        require(
                            row["decision"] == trials[size][0, "census"]["decision"],
                            f"{key} disagreement after full census",
                        )
                    records[key] = row
        require(next(rows, None) is None, "extra screen rows")
    return records


def smallest(accepted):
    return next((size for size in SIZES if accepted[size] == "ship"), "2.8b")


def decisions(records, truth, method):
    """Price all candidates even after a pass. Only the first pass is selected."""
    require(
        set(truth) == set(SIZES) and all(v in ("ship", "block") for v in truth.values()),
        "invalid census outcomes",
    )
    draws = []
    for rep in range(32):
        candidates, votes = {}, {}
        for size in SIZES:
            row = records[size, rep, method]
            require(
                row["decision"] in ("ship", "block")
                and all(type(row[k]) is int and row[k] > 0 for k in ("questions", "choices")),
                f"{size} draw {rep} {method} invalid vote or bill",
            )
            candidates[size] = {k: row[k] for k in ("decision", "questions", "choices")}
            votes[size] = row["decision"]
        draws.append(
            dict(
                rep=rep,
                selected=smallest(votes),
                candidates=candidates,
                questions=sum(r["questions"] for r in candidates.values()),
                choices=sum(r["choices"] for r in candidates.values()),
                false_clear=[s for s in SIZES if votes[s] == "ship" and truth[s] == "block"],
                false_block=[s for s in SIZES if votes[s] == "block" and truth[s] == "ship"],
            )
        )
    baseline = smallest(truth)
    return dict(
        questions=sum(d["questions"] for d in draws),
        choices=sum(d["choices"] for d in draws),
        selected=[d["selected"] for d in draws],
        false_clear=sum(len(d["false_clear"]) for d in draws),
        false_block=sum(len(d["false_block"]) for d in draws),
        error_screens=sum(bool(d["false_clear"] or d["false_block"]) for d in draws),
        wrong_reps=[d["rep"] for d in draws if d["selected"] != baseline],
        draws=draws,
    )


def transcript(result):
    """Yield one line per draw and method. Model names identify erroneous votes."""
    yield f"Census selection {result['smallest']}. A 2.8b selection keeps the reference."
    yield "Draws 0-2 were timed. All bills cover five candidates. A dash means no such error."
    yield "Draw Method   Selected  Match   Questions  Choices  False passes / False blocks"
    for rep in range(32):
        for method in METHODS[1:]:
            draw = result["methods"][method]["draws"][rep]
            choice = "same" if draw["selected"] == result["smallest"] else "wrong"
            passes = ",".join(draw["false_clear"]) or "-"
            blocks = ",".join(draw["false_block"]) or "-"
            yield (
                f"{rep:4} {method:8} {draw['selected']:8}  {choice:5}  "
                f"{draw['questions']:9,}  {draw['choices']:7,}  {passes} / {blocks}"
            )


def timing(trials, sizes, method, base):
    """Sum all raw candidate clocks within a repetition before dividing."""

    def total(rep, arm):
        return sum(trials[size][rep, arm]["seconds"] for size in sizes)

    saved = [1 - total(rep, method) / total(rep, base) for rep in range(3)]
    return dict(savings=saved, median=median(saved), wins=sum(x > 0 for x in saved))


def mix_prices(records, trials):
    """Drop one candidate's measured charges without changing order, seed or risk."""
    rows = {}
    for omit in ("none", *SIZES):
        kept = [s for s in SIZES if s != omit]
        if not kept:
            # There is no timing ratio after removing the only candidate.
            continue
        def bills(method):
            return [sum(records[s, i, method]["questions"] for s in kept) for i in range(32)]
        u,r = bills("uniform"),bills("routed")
        rows[omit] = dict(
            uniform=sum(u), routed=sum(r),
            saved=sum(a>b for a,b in zip(u,r,strict=True)),
            tied=sum(a==b for a,b in zip(u,r,strict=True)),
            time=timing(trials,kept,"routed","uniform")["savings"],
        )
    return rows


def verify(root=ROOT, *, exact=False):
    folder = Path(root) / "scale"
    prior, truth, choices, meta = calibration(Path(root) / "arc")
    revisions = pins()
    trials, models, seen, responses = {}, {}, set(), {}
    lengths = versions = None
    for size in SIZES:
        with gzip.open(folder / f"{size}.json.gz", "rt", encoding="utf8") as f:
            doc = json.load(f, object_pairs_hook=unique_fields)
        identity(doc, size, revisions[size], meta)
        require(doc["state"]["sha256"] not in seen, "duplicate state digest")
        seen.add(doc["state"]["sha256"])
        pred = predictions(doc, choices)
        if lengths is not None:
            require(
                (lengths, versions) == (doc["lengths"], doc["versions"]), "candidate panel mismatch"
            )
        lengths, versions = doc["lengths"], doc["versions"]
        current = bytes(x == y for x, y in zip(pred, truth, strict=True))
        responses[size] = current
        models[size] = score(prior, current)
        trials[size] = timed(doc, choices, prior, current, models[size]["decision"])
    records = screens(folder / "screens.csv", trials, choices)
    if exact:
        from scripts.scale_schedule import compare, replay

        for size in SIZES:
            for rep in range(32):
                orders = [permutation(seed(size, rep), g) for g in range(2)]
                for method in METHODS[1:]:
                    compare(
                        records[size, rep, method],
                        trials[size].get((rep, method)),
                        replay(orders, prior, responses[size], method),
                        choices,
                    )
    outcomes = {s: models[s]["decision"] for s in SIZES}
    comparisons = (("routed", "uniform"), ("uniform", "census"), ("routed", "census"))
    times = {}
    for group in ("all", "ship", "block"):
        sizes = [s for s in SIZES if group == "all" or outcomes[s] == group]
        if sizes:
            times[group] = {f"{m}/{b}": timing(trials, sizes, m, b) for m, b in comparisons}
    return dict(
        reference=score(prior, prior)["correct"],
        models=models,
        smallest=smallest(outcomes),
        methods={m: decisions(records, outcomes, m) for m in METHODS[1:]},
        timing=times,
        composition=mix_prices(records,trials),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    parser.add_argument(
        "--exact", action="store_true", help="reconstruct all 320 decisions independently"
    )
    parser.add_argument(
        "--draws", action="store_true", help="show every selection, bill and erroneous vote"
    )
    args = parser.parse_args()
    result = verify(args.root, exact=args.exact)
    print(
        f"Challenge / Easy correct, 2.8b {result['reference']}. Smallest acceptable {result['smallest']}."
    )
    for size, row in result["models"].items():
        print(
            f"{size:5} {row['correct']}  change {row['delta']}  slack {row['slack']}  {row['decision']}"
        )
    for method, row in result["methods"].items():
        print(
            f"{method:7} {row['questions']:,} questions, {row['choices']:,} choices, "
            f"{row['false_clear']} false passes, {row['false_block']} false blocks, "
            f"{row['error_screens']}/32 screens with errors, wrong selection reps {row['wrong_reps']}"
        )
    for group, comparisons in result["timing"].items():
        print(
            group,
            "paired median savings",
            "  ".join(f"{k} {v['median']:+.2%} ({v['wins']}/3)" for k, v in comparisons.items()),
        )
    if args.draws:
        print("Post hoc. Remove prices only, preserving seeds and budgets. Fewer/equal/more questions.")
        for omit, d in result["composition"].items():
            print(omit,d["uniform"],d["routed"],d["saved"],d["tied"],32-d["saved"]-d["tied"],
                  *(f"{saving:+.2%}" for saving in d["time"]))
        for line in transcript(result):
            print(line)
    else:
        print("Use --draws to list every selection and five-candidate bill.")
    print("Timed answers match.")
    if args.exact:
        print("Replayed 320 seeded decisions, including schedules and profile stopping.")
    else:
        print("Use --exact for the independent seeded check.")


if __name__ == "__main__":
    main()
