"""Build first-failure certificate witnesses on both archived peak panels.

The constructor sees every answer, chooses prefixes offline and emits the
selected depths. The separate verify_order.py rederives the optima backward.
"""

import argparse
import gzip
from itertools import accumulate, pairwise
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.first_bits import solve as arbitrary
from scripts.forward_prefix import solve as ordered
from verify_peaks import NEW_MIXES, ORDER, SIZES, panel_runs, v


def disclosure(counts, sizes, order):
    """Encode all tasks through the first blocker, separately for each model."""
    high = list(counts[0])
    events = [["initial"] for _ in sizes]
    for row in counts[1:]:
        clear = []
        for j in order:
            if row[j] < high[j] - (3 * sizes[j]) // 100:
                failed = j
                break
            clear.append(j)
        else:
            failed = None
            high = [max(x, y) for x, y in zip(row, high, strict=True)]
        for j, stream in enumerate(events):
            if failed is None:
                stream.append("ship")
            elif j == failed:
                stream.append("fail")
            else:
                stream.append("clear" if j in clear else "skip")
    return events


def task(rows, events):
    n = len(rows[0])
    counts = [r.count(1) for r in rows]
    bits, pairs = arbitrary(n, counts, events)
    one, depths = ordered(rows, events, 1)
    grouped, batches = ordered(rows, events, 64)
    if not bits <= one <= grouped:
        raise ArithmeticError("non-nested proof prices")
    return dict(bits=pairs, single=depths, batches=batches)


def trajectory(steps, hits):
    spans = list(pairwise(accumulate(SIZES, initial=0)))
    counts = [[r.count(1, i, j) for i, j in spans] for r in hits]
    task_rows = [[r[i:j] for r in hits] for i, j in spans]
    main = disclosure(counts, SIZES, ORDER)
    reverse = disclosure(counts, SIZES, ORDER[::-1])
    packets = {"main": [], "reverse": []}
    for rows, events, alt in zip(task_rows, main, reverse, strict=True):
        primary = task(rows, events)
        packets["main"].append(primary)
        packets["reverse"].append(primary if events == alt else task(rows, alt))
    return dict(steps=steps, **packets)


def build(root, out):
    out.mkdir(exist_ok=False, parents=True)
    for panel, folder, mixtures in (
        ("development", "decision_inputs", v.MIXTURES),
        ("additional", "peak_inputs", NEW_MIXES),
    ):
        bundle = {}
        for name, _, _, steps, hits, _ in panel_runs(root / folder, mixtures):
            bundle[name] = trajectory(steps, hits)
            print(panel, name, len(steps), flush=True)
        data = json.dumps(bundle, separators=(",", ":"), sort_keys=True)
        with (out / (panel + ".json.gz")).open("xb") as dest:
            with gzip.GzipFile(fileobj=dest, mode="wb", filename="", mtime=0) as packet:
                packet.write((data + "\n").encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.results, args.out)
