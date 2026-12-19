"""Embed compact, measured decision traces in a file:// viewer with no remote dependencies."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compact(record):
    timeline = []
    for r in range(1, record["rounds"] + 1):
        checks = [c for c in record["checks"] if c["round"] == r]
        kind = next(c["phase"] for c in checks if "added" in c)
        added = [0] * 8
        hits = [0] * 8
        actions = [""] * 8
        for c in checks:
            g = c["group"]
            if "added" in c:
                added[g] = c["added"]
                hits[g] = c["hits"]
            elif "action" in c:
                actions[g] = c["action"]
        timeline.append([kind, added, hits, actions])
    if sum(sum(t[1]) for t in timeline) != record["calls"]:
        raise ValueError("lost rows in timeline")
    return dict(steps=timeline, decision=record["outcome"])


def write(folder, dest):
    def read(name):
        with (folder / name).open(encoding="utf8") as f:
            return json.load(f)

    def csv_rows(name):
        with (folder / name).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    s = read("summary.json")
    examples = read("examples.json")
    groups = csv_rows("locales.csv")
    updates = csv_rows("updates.csv")
    missed = read("misses.json")
    if len(missed) != 1 or (missed[0]["candidate"], missed[0]["repeat"], missed[0]["locale"]) != (
        20,
        3,
        "ko-KR",
    ):
        raise ValueError(
            "This viewer describes the archived miss. Check the rerun comparison first."
        )
    miss = missed[0]
    miss["outcome"] = "ship"
    records = []
    for i, r in enumerate(updates):
        group = groups[i * 8 : i * 8 + 8]
        if any(int(g["candidate"]) != i for g in group):
            raise ValueError("wrong group order")
        records.append(
            dict(
                id=i,
                focus=r["focus"],
                regime=r["regime"],
                step=int(r["steps"]),
                net=float(r["net_change"]),
                loss=int(r["negative_flips"]),
                gain=int(r["positive_flips"]),
                fail=[int(a["lost"]) for a in group],
                truth=r["truth"],
                path=compact(examples[str(i)]),
            )
        )
    payload = dict(
        total=s["eligible"],
        pop=s["rows"],
        base=s["reference_accuracy"],
        sizes=[int(g["old_correct"]) for g in groups[:8]],
        rows=records,
        miss=compact(miss),
    )
    html = (ROOT / "scripts" / "viewer.html").read_text(encoding="utf8")
    dest.write_text(
        html.replace("__PANEL__", json.dumps(payload, allow_nan=False, separators=(",", ":"))),
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        write(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        write(ROOT / "results", ROOT / "index.html")
