"""Fit the permutation solely on the two pre-existing peak panels."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from src.task_order import fit_order
import verify_peaks as p


def fit(root):
    manifests = {}
    matrices = []
    for source, mixes in (("decision_inputs", p.v.MIXTURES), ("peak_inputs", p.NEW_MIXES)):
        for run, _, _, steps, data, _ in p.panel_runs(root / source, mixes):
            if run in manifests:
                raise ValueError("duplicate training identity")
            bits = b"".join(data)
            manifests[run] = dict(steps=list(steps), sha256=sha256(bits).hexdigest())
            matrices.append(np.frombuffer(bits, dtype=np.bool_).reshape((len(steps), -1)))
    plan = fit_order(p.SIZES, matrices, batch=64)
    if (plan.trajectories, plan.offers) != (35, 998):
        raise ValueError("unexpected training calendar")
    return dict(plan=asdict(plan), names=list(p.v.TASKS), sizes=list(p.SIZES), batch=64, runs=manifests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    fitted = fit(args.results)
    with args.destination.open("x", encoding="ascii", newline="\n") as stream:
        json.dump(fitted, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(fitted["plan"])
    for key in ("order", "greedy"):
        print(key, [fitted["names"][i] for i in fitted["plan"][key]])


if __name__ == "__main__":
    main()
