"""Build an offline timing explorer from validated ARC results and load transcripts."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import numpy as np


ARMS = ("census", "fresh", "shared")
WARM = ("census", "uniform", "fixed", "routed")
QUESTIONS = 3548
STEPS = tuple(range(138000, 144000, 1000))
COUNTS = ("questions", "choices", "submissions", "loads", "reused", "unused")
CYCLES = 3
REPLAYS = 32


def check(ok, message):
    if not ok:
        raise ValueError(message)


def table(path):
    with path.open(newline="", encoding="utf8") as f:
        yield from csv.DictReader(f)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def work_row(row):
    values = {k: int(row[k]) for k in COUNTS}
    q = values["questions"]
    check(
        all(v >= 0 for v in values.values())
        and 6 <= values["loads"] <= values["submissions"] <= q <= len(STEPS) * QUESTIONS
        and 2 * q <= values["choices"] <= 8 * q
        and values["unused"] <= q,
        "invalid charge",
    )
    if row["policy"] == "census":
        check(
            q == len(STEPS) * QUESTIONS
            and values["loads"] == values["submissions"] == 6
            and not values["unused"]
            and not values["reused"]
            and row["decisions"] == row["truth"],
            "invalid census",
        )
    else:
        paired = q + values["reused"] - values["unused"]
        check(paired % 2 == 0 and 2 * values["reused"] <= paired, "invalid paired accounting")
    decisions, truth = (row[k].split() for k in ("decisions", "truth"))
    check(
        len(decisions) == len(truth) == 5 and set(decisions + truth) <= {"ship", "block"},
        "invalid verdicts",
    )
    for key, expected in (("false_clear", "block"), ("false_block", "ship")):
        values[key] = sum(t == expected and t != d for t, d in zip(truth, decisions, strict=True))
        check(int(row[key]) == values[key], "invalid decision error tally")
    return dict(values, decisions=decisions, truth=truth)


def events(folder, rep, arm, record, hashes):
    """Coalesce consecutive submissions at each resident checkpoint, preserving reloads."""
    base = folder / "runs" / f"{rep}-{arm}"
    meta = read(base.with_suffix(".json"))
    data = base.with_suffix(".npz").read_bytes()
    check(sha256(data).hexdigest() == meta["transcript_sha256"], "changed transcript")
    check(
        meta["policy"] == arm
        and meta["rep"] == rep
        and all(meta[k] == record[k] for k in COUNTS)
        and meta["decisions"].split() == record["decisions"]
        and all(meta[k] == record[k] for k in ("elapsed_s", "peak_bytes", "host_peak_kib")),
        "timing metadata disagrees with table",
    )
    path = []
    with np.load(BytesIO(data), allow_pickle=False) as z:
        check(sorted(z.files) == ["ids", "pred", "step", "width"], "unknown transcript schema")
        steps, widths = z["step"], z["width"]
        check(
            steps.shape == widths.shape == (record["submissions"],)
            and z["ids"].shape == z["pred"].shape == (record["questions"],)
            and steps.dtype == widths.dtype == np.int32
            and np.all(widths > 0)
            and sum(widths.tolist()) == record["questions"],
            "invalid request boundaries",
        )
        for step, count in zip(steps.tolist(), widths.tolist(), strict=True):
            if not path or path[-1]["step"] != step:
                path.append(dict(step=step, questions=0, submissions=0))
            path[-1]["questions"] += count
            path[-1]["submissions"] += 1
    check(
        len(meta["loaded"]) == len(meta["load_s"]) == len(path) == record["loads"]
        and isclose(sum(meta["load_s"]), record["model_s"]),
        "load time mismatch",
    )
    check(sorted({part["step"] for part in path}) == list(STEPS), "missing model")
    for part, (step, digest), seconds in zip(path, meta["loaded"], meta["load_s"], strict=True):
        check(
            step == part["step"]
            and len(digest) == 64
            and hashes.setdefault(step, digest) == digest,
            "inconsistent model sequence",
        )
        check(isfinite(seconds) and seconds > 0, "invalid load duration")
        part["seconds"] = seconds
    return path, meta["device"]


def paired(rows, metric, arm):
    savings = [1 - row["shared"][metric] / row[arm][metric] for row in rows]
    return dict(median_reduction=median(savings), wins=sum(x > 0 for x in savings), total=len(rows))


def payload(arc, chains):
    """Reject partial cycles and keep measured timings separate from replay-only work."""
    work = [{} for _ in range(REPLAYS)]
    for row in table(chains / "work.csv"):
        rep, arm = int(row["rep"]), row["policy"]
        check(0 <= rep < REPLAYS and arm in ARMS and arm not in work[rep], "invalid replay")
        work[rep][arm] = work_row(row)
    check(all(set(row) == set(ARMS) for row in work), "missing replay")
    check(
        all(
            r["census"] == work[0]["census"]
            and all(v["truth"] == r["census"]["truth"] for v in r.values())
            for r in work
        ),
        "inconsistent census",
    )
    timings = list(table(chains / "timings.csv"))
    check(len(timings) == len(ARMS) * CYCLES, "missing measured trial")
    hashes, devices = {}, set()
    for index, row in enumerate(timings):
        rep, position = divmod(index, len(ARMS))
        arm = ARMS[(rep + position) % 3]
        check(rep == int(row["rep"]) and arm == row["policy"], "changed timing order")
        observed = work[rep][arm]
        check(observed == work_row(row) and int(row["mismatches"]) == 0, "measured replay mismatch")
        observed.update({k: float(row[k]) for k in ("elapsed_s", "model_s", "questions_s")})
        observed.update({k: int(row[k]) for k in ("peak_bytes", "host_peak_kib")})
        elapsed = observed["elapsed_s"]
        check(
            isfinite(elapsed)
            and 0 < observed["model_s"] < elapsed
            and isclose(observed["questions"] / elapsed, observed["questions_s"])
            and observed["peak_bytes"] > 0
            and observed["host_peak_kib"] > 0,
            "invalid timing",
        )
        observed["path"], device = events(chains, rep, arm, observed, hashes)
        devices.add(device)
    check(len(devices) == 1 and len(set(hashes.values())) == 6, "different GPU or duplicated model")
    summary = read(chains / "summary.json")
    for metric in ("elapsed_s", "questions", "choices"):
        rows = work[:CYCLES] if metric == "elapsed_s" else work
        for arm in ("fresh", "census"):
            check(
                all(
                    isclose(v, summary[metric][arm][k])
                    for k, v in paired(rows, metric, arm).items()
                ),
                "paired summary mismatch",
            )
    warm = {}
    if (arc / "timing.csv").is_file():
        for row in table(arc / "timing.csv"):
            if int(row["step"]) != 143000:
                continue
            key = row["method"]
            check(
                key in WARM and key not in warm and int(row["reps"]) == CYCLES, "invalid warm trial"
            )
            values = {k: float(row[k]) for k in ("elapsed_s", "questions", "questions_s")}
            check(
                all(isfinite(x) and x > 0 for x in values.values())
                and values["questions"] <= QUESTIONS,
                "invalid warm measurement",
            )
            warm[key] = values
        check(
            set(warm) == set(WARM) and warm["census"]["questions"] == QUESTIONS,
            "incomplete warm results",
        )
    return dict(work=work, summary=summary, warm=warm, device=devices.pop())


def fraction(x):
    return f"{abs(x):.1%} {'less' if x > 0 else 'more'}" if x else "equal"


def figure(data):
    """Show each measured duration and its observed model-load component."""
    rows = data["work"][:CYCLES]
    peak = max(r["elapsed_s"] for row in rows for r in row.values())
    summary = data["summary"]["elapsed_s"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 568" role="img" aria-labelledby="title desc">',
        '<title id="title">Pythia-2.8B on ARC · Three measured cycles</title>',
        '<desc id="desc">Elapsed seconds for six checkpoints. Dark green is model load time. '
        "The remaining time includes tokenization, scoring and the audit.</desc>",
        '<rect width="1140" height="568" fill="#f6f7f3"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#112b2a">',
        '<text x="32" y="45" font-family="Georgia,serif" font-size="33">How much time goes into loading the model?</text>',
        '<text x="32" y="78" font-size="17" fill="#45625d">Pythia-2.8B · 138k to 143k · One GPU</text>',
        '<rect x="516" y="64" width="14" height="14" fill="#006e58"/><text x="538" y="77" font-size="16">Model loads</text>',
        '<rect x="680" y="64" width="14" height="14" fill="#92bbc5"/><text x="703" y="77" font-size="16">All other work</text>',
    ]
    for x, label in (
        (32, "Cycle"),
        (119, "Policy"),
        (883, "Elapsed"),
        (1004, "Scores"),
        (1108, "Loads"),
    ):
        anchor = "start" if x < 200 else "end"
        parts.append(
            f'<text x="{x}" y="119" text-anchor="{anchor}" font-size="16" fill="#45625d">{label}</text>'
        )
    for i, row in enumerate(rows):
        y = 153 + i * 115
        parts.append(
            f'<path d="M32 {y - 22}H1108" stroke="#cad7d1"/>'
            f'<text x="32" y="{y + 38}" font-size="25">{i}</text>'
        )
        for j, arm in enumerate(ARMS):
            r = row[arm]
            total = 560 * r["elapsed_s"] / peak
            load = 560 * r["model_s"] / peak
            top = y + j * 33
            parts.append(
                f'<text x="119" y="{top + 5}" font-size="18">{arm.title()}</text>'
                f'<rect x="216" y="{top - 11}" height="20" width="{total:.2f}" fill="#92bbc5"/>'
                f'<rect x="216" y="{top - 11}" height="20" width="{load:.2f}" fill="#006e58"/>'
            )
            for x, text in (
                (883, f"{r['elapsed_s']:.1f} s"),
                (1004, f"{r['questions']:,}"),
                (1108, r["loads"]),
            ):
                parts.append(
                    f'<text x="{x}" y="{top + 5}" text-anchor="end" font-size="17">{text}</text>'
                )
    fresh, census = (fraction(summary[a]["median_reduction"]) for a in ("fresh", "census"))
    parts.append(
        f'<text x="32" y="507" font-size="20" font-weight="bold">Shared order · Median paired time change · {fresh} vs fresh · {census} vs census</text>'
        '<text x="32" y="540" font-size="16" fill="#45625d">All nine trials include loading and file checks. The 32 replays include these three draws and add no timing evidence.</text>'
        "</g></svg>"
    )
    return "\n".join(parts) + "\n"


def write(arc, chains, output, figure_output=None):
    data = payload(arc, chains)
    template = Path(__file__).with_name("arc.html").read_text(encoding="utf-8-sig")
    check(template.count("__ARC_DATA__") == 1, "missing insertion point")
    body = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(template.replace("__ARC_DATA__", body), encoding="utf8", newline="\n")
    if figure_output is None:
        figure_output = chains / "figure.svg"
    figure_output.write_text(figure(data), encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arc", type=Path)
    parser.add_argument("chains", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure-output", type=Path, help="Write the plot separately from the measured transcripts.")
    args = parser.parse_args()
    write(args.arc, args.chains, args.output, args.figure_output)
