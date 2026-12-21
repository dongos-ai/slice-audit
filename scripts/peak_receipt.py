"""Export just the known answers or deduce all peak verdicts with no source array.

The question ID within a task is its zero-based character position. A question
mark means the bit is absent. Omitted bits have no constraints whatsoever.
"""

import argparse
import json
from pathlib import Path


def _unique(pairs):
    """A standalone receipt must have one unambiguous answer table."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate receipt field")
    return fields


def deduce(document):
    """Use only the partial answers. Never infer information from their locations."""
    if (
        type(document) is not dict
        or set(document) != {"run", "steps", "tasks", "answers"}
        or type(document["run"]) is not str
        or not document["run"]
    ):
        raise ValueError("invalid receipt header")
    steps, tasks, data = (document[k] for k in ("steps", "tasks", "answers"))
    if (
        type(steps) is not list
        or not steps
        or any(type(x) is not int or x <= 0 for x in steps)
        or steps != sorted(set(steps))
        or type(data) is not list
        or len(data) != len(steps)
        or type(tasks) is not list
        or not tasks
        or any(type(t) is not str or not t for t in tasks)
        or len(set(tasks)) != len(tasks)
    ):
        raise ValueError("task and model identities required")
    verdicts = []
    low = high = widths = None
    paid = 0
    for i, row in enumerate(data):
        if (
            type(row) is not list
            or len(row) != len(tasks)
            or any(type(w) is not str or not w or set(w) - set("01?") for w in row)
        ):
            raise ValueError("invalid task evidence")
        size = list(map(len, row))
        yes = [w.count("1") for w in row]
        possible = [len(w) - w.count("0") for w in row]
        paid += sum(len(w) - w.count("?") for w in row)
        if i == 0:
            widths, low, high = size, yes, possible
            continue
        if widths != size:
            raise ValueError("item count changed")
        declines = [
            (lo - z, hi - y, 3 * n // 100)
            for lo, hi, z, y, n in zip(low, high, possible, yes, size, strict=True)
        ]
        if any(smallest > tolerance for smallest, _, tolerance in declines):
            verdicts.append("block")
        elif all(largest <= tolerance for _, largest, tolerance in declines):
            verdicts.append("ship")
            low = list(map(max, low, yes))
            high = list(map(max, high, possible))
        else:
            raise ValueError(f"both verdicts possible at step {steps[i]}")
    return paid, verdicts


def disclose(bits, positive, negative):
    """Choose actual IDs. Any set with these two counts would be sufficient."""
    remaining = [negative, positive]
    out = bytearray(b"?" * len(bits))
    for i, bit in enumerate(bits):
        if remaining[bit]:
            out[i] = 48 + bit
            remaining[bit] -= 1
    if remaining != [0, 0]:
        raise ValueError("not enough available answers")
    return out.decode("ascii")


def export(root, panel, run):
    # The check command intentionally imports no project modules.
    from itertools import pairwise
    import sys

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import verify_peaks as p

    v = p.v
    new = panel == "additional"
    folder = root / ("peak_inputs" if new else "decision_inputs")
    for name, _, _, steps, hits, _ in p.panel_runs(folder, p.NEW_MIXES if new else v.MIXTURES):
        if run is not None and name != run:
            continue
        result = p.read(root / "peaks" / panel / (name + ".json.gz"))["receipt"]
        scores = [[row.count(1, a, b) for a, b in pairwise(v.OFFSETS)] for row in hits]
        optimum = p.check(v.SIZES, scores, result)
        rows = [
            [
                disclose(row[a:b], yes, no)
                for (a, b), yes, no in zip(pairwise(v.OFFSETS), pos, neg, strict=True)
            ]
            for row, pos, neg in zip(hits, result["positive"], result["negative"], strict=True)
        ]
        document = dict(run=name, steps=list(steps), tasks=list(v.TASKS), answers=rows)
        cost, verdicts = deduce(document)
        chosen = [0] + [i for i, w in enumerate(verdicts, 1) if w == "ship"]
        if cost != optimum or chosen != result["accepted"]:
            raise ArithmeticError("cannot certify with exported answers")
        return document
    raise ValueError("unknown training run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True, dest="action")
    build = actions.add_parser("export", help="create a new file using the checked minimum")
    build.add_argument("file", type=Path)
    build.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    build.add_argument("--panel", choices=["development", "additional"], default="additional")
    build.add_argument("--run", help="full run name or omit for the first one")
    actions.add_parser("check", help="derive verdicts from partial answers alone").add_argument(
        "file", type=Path
    )
    args = parser.parse_args()
    if args.action == "export":
        doc = export(args.results, args.panel, args.run)
        with args.file.open("x", encoding="ascii", newline="") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    else:
        doc = json.loads(args.file.read_text(encoding="ascii"), object_pairs_hook=_unique)
    paid, decisions = deduce(doc)
    print("Forced verdicts given", paid, "answers on", doc["run"])
    for step, decision in zip(doc["steps"][1:], decisions, strict=True):
        print(step, decision)
    print(
        "Question marks carry no information. Source identity and optimality require the full archive."
    )


if __name__ == "__main__":
    main()
