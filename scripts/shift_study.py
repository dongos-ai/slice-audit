"""Replay fixed Record permutations on a caller-specified panel of trajectories."""

from collections.abc import Mapping
import gzip
from itertools import pairwise
import json
from math import prod
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from scripts.peak_study import exercise
import verify_trajectories as v


TASKS = tuple(v.TASKS)
SIZES = tuple(v.TASKS.values())
SUITE = v.SUITE
BATCH = 64
MEMBERS = ("hits", "identity", "sizes", "steps", "tasks")


def _steps(values):
    if (
        type(values) not in (list, tuple)
        or len(values) < 2
        or any(type(i) is not int or i < 1 for i in values)
        or any(a >= b for a, b in pairwise(values))
    ):
        raise ValueError("expected at least two strictly increasing positive steps")
    return tuple(values)


def _orders(orders):
    if not isinstance(orders, Mapping) or not orders:
        raise ValueError("expected named task orders")
    frozen = {}
    for name, order in orders.items():
        if (
            type(name) is not str
            or not name.strip()
            or type(order) not in (list, tuple)
            or any(type(t) is not int for t in order)
            or sorted(order) != list(range(len(SIZES)))
        ):
            raise ValueError("invalid method name or task permutation")
        frozen[name] = tuple(order)
    return frozen


def _array(archive, key, shape):
    """Read exactly one primitive C-order NPY payload without object deserialization."""
    info = archive.getinfo(key + ".npy")
    with archive.open(info) as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError(f"unexpected NPY format for {key}")
        layout, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if layout != shape or fortran or f.tell() > 1024:
            raise ValueError(f"invalid layout for {key}")
        if key == "hits":
            valid = dtype.str == "|b1"
        elif key in ("steps", "sizes"):
            valid = dtype.str in ("<i4", "<i8")
        else:
            valid = (
                dtype.str.startswith("<U") and dtype.itemsize > 0 and info.file_size <= 1_000_000
            )
        if not valid or info.file_size != f.tell() + prod(shape) * dtype.itemsize:
            raise ValueError(f"invalid dtype or payload length for {key}")
        raw = f.read()
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def _load(path, steps):
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != [key + ".npy" for key in MEMBERS]:
            raise ValueError("unexpected trajectory members")
        if (
            _array(archive, "sizes", (len(SIZES),)).tolist() != list(SIZES)
            or _array(archive, "tasks", (len(TASKS),)).tolist() != list(TASKS)
            or _array(archive, "identity", ()).item() != SUITE
        ):
            raise ValueError("different task suite or item identity")
        if _array(archive, "steps", (len(steps),)).tolist() != list(steps):
            raise ValueError("trajectory steps disagree with the expected schedule")
        hits = _array(archive, "hits", (len(steps), sum(SIZES)))
        if hits.view(np.uint8).max() > 1:
            raise ValueError("invalid correctness bit")
    return hits


def run_one(path, orders, steps):
    """Check the complete expected step sequence before calling the Record scorer."""
    path = Path(path)
    frozen, expected = _orders(orders), _steps(steps)
    try:
        hits = _load(path, expected)
    except BadZipFile as exc:
        raise ValueError("invalid trajectory archive") from exc
    names = list(map(str, expected))
    audits = {
        name: exercise(names, hits, SIZES, "record", order, BATCH) for name, order in frozen.items()
    }
    decisions = {tuple(row["decision"] for row in rows) for rows in audits.values()}
    if len(decisions) != 1:
        raise ArithmeticError("different promotions across task orders")
    votes = decisions.pop()
    if len(votes) != len(expected) - 1 or any(vote not in ("ship", "block") for vote in votes):
        raise ArithmeticError("invalid or incomplete Record decisions")
    return dict(run=path.stem, steps=list(expected), audits=audits)


def produce(inputs, out, expected, orders):
    """Write one deterministic receipt per named trajectory into a new directory."""
    inputs, out = Path(inputs).resolve(strict=True), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out = out.resolve()
    if out.is_relative_to(inputs):
        raise ValueError("choose an output directory outside the input panel")
    if not isinstance(expected, Mapping) or not expected:
        raise ValueError("expected a nonempty trajectory schedule")
    schedules = {}
    for run, steps in expected.items():
        if type(run) is not str or not run.strip() or Path(run).name != run:
            raise ValueError("invalid run name")
        schedules[run] = _steps(steps)
    frozen = _orders(orders)
    files = sorted(p for p in inputs.iterdir() if p.name.lower().endswith(".npz"))
    if {p.name for p in files} != {run + ".npz" for run in schedules} or any(
        not p.is_file() for p in files
    ):
        raise ValueError("missing or unexpected trajectory")
    out.mkdir(parents=True, exist_ok=False)
    for path in files:
        record = run_one(path, frozen, schedules[path.stem])
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with (out / (path.stem + ".json.gz")).open("xb") as f:
            with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream:
                stream.write(encoded.encode("ascii"))


if __name__ == "__main__":
    import argparse
    from scripts.shift_inputs import design

    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("inputs", type=Path)
    cmd.add_argument("out", type=Path)
    args = cmd.parse_args()
    plan, expected = design()
    produce(args.inputs, args.out, expected, plan["orders"])
    print(f"Replayed {len(plan['orders'])} fixed orders on {len(expected)} smaller histories.")
