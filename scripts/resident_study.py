"""Replay actual model requests, then count loads separately from switches."""

import argparse
from collections import OrderedDict
import gzip
from itertools import pairwise
import json
from pathlib import Path

import numpy as np

import verify_peaks as p
from scripts.peak_study import exercise

PANELS = {
    "development": ("decision_inputs", p.v.MIXTURES),
    "additional": ("peak_inputs", p.NEW_MIXES),
}


def loads(visits, slots, *, foresight):
    """Model of demand paging. A miss always admits the requesting model."""
    visits = tuple(visits)
    if type(slots) is not int or slots < 1 or type(foresight) is not bool:
        raise ValueError("expected positive slot count and explicit eviction rule")
    if any(type(i) is not int or i < 0 for i in visits) or any(a == b for a,b in pairwise(visits)):
        raise ValueError("invalid compressed trace")
    following = [len(visits)] * len(visits)
    if foresight:
        upcoming = {}
        for i in reversed(range(len(visits))):
            x = visits[i]
            following[i] = upcoming.get(x, len(visits))
            upcoming[x] = i

    cache = OrderedDict()
    paid = 0
    for x, future in zip(visits, following, strict=True):
        if x not in cache:
            paid += 1
            if len(cache) == slots:
                if foresight:
                    del cache[max(cache, key=cache.__getitem__)]
                else:
                    cache.popitem(last=False)
        cache[x] = future
        cache.move_to_end(x)
    return paid


def collect(root):
    panels = {}
    for panel, (source, mixes) in PANELS.items():
        group = panels[panel] = {}
        for name, _, _, steps, hits, _ in p.panel_runs(root/source, mixes):
            methods = group[name] = {}
            names = [str(s) for s in steps]
            ids = {label: i for i, label in enumerate(names)}
            matrix = np.frombuffer(b"".join(hits), dtype=np.bool_).reshape(len(names), -1)
            for method, target in (("lazy", "peaks"), ("record", "record")):
                labels = []
                actual = exercise(names, matrix, p.SIZES, method, p.ORDER, 64, visits=labels)
                stored = p.read(root/target/panel/(name+".json.gz"))["audits"]["main"][method]
                if p.plain(actual) != p.plain(stored):
                    raise ValueError("unmatched decisions or charges for " + name)
                trace = [ids[s] for s in labels]
                if len(trace) != sum(row["switches"] for row in actual)+1:
                    raise ValueError("wrong switch offsets")
                methods[method] = dict(visits=trace)
    limit = max(len(set(m["visits"])) for g in panels.values() for row in g.values()
                for m in row.values())
    for group in panels.values():
        for row in group.values():
            for m in row.values():
                path = m["visits"]
                for policy in ("lru","opt"):
                    m[policy] = [loads(path, k, foresight=policy=="opt") for k in range(1,limit+1)]
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = collect(args.root)
    raw = json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")
    with args.out.open("xb") as file:
        file.write(gzip.compress(raw, mtime=0))
    print(sum(map(len, data.values())), "verified response histories per method")
