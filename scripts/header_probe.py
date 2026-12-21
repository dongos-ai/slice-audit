"""Measure Windows process commit during a metadata-only Safetensors read.

CPU only. Use a zero-filled, one-entry fixture so the cost of reading model
parameters is absent. Import torch and warm both interfaces before sampling.
"""

import argparse
import ctypes as ct
from ctypes.wintypes import DWORD
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def private_usage():
    class Counters(ct.Structure):
        _fields_ = [("cb", DWORD), ("faults", DWORD)] + [
            (k, ct.c_size_t)
            for k in ("peak", "ws", "pp", "p", "np", "n", "pages", "maxpages", "commit")
        ]

    record = Counters()
    record.cb = ct.sizeof(record)
    process = ct.windll.kernel32.GetCurrentProcess
    process.restype = ct.c_void_p
    if not ct.windll.psapi.GetProcessMemoryInfo(
        ct.c_void_p(process()), ct.byref(record), record.cb
    ):
        raise ct.WinError()
    return record.commit


def fixture(path, size):
    raw = json.dumps({"x": {"dtype": "U8", "shape": [size], "data_offsets": [0, size]}}).encode(
        "ascii"
    )
    raw += b" " * (-len(raw) % 8)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        f.truncate(8 + len(raw) + size)


def measure(path, size, backend):
    from safetensors import safe_open

    before = private_usage()
    if backend == "header":
        from src.streaming import table

        before = private_usage()
        _, fields = table(path)
        got = fields["x"]["shape"]
        inside = private_usage()
    else:
        with safe_open(path, framework=backend, device="cpu") as opened:
            got = opened.get_slice("x").get_shape()
            inside = private_usage()
    if got != [size]:
        raise ArithmeticError("header shape")
    return inside - before


def main():
    if os.name != "nt":
        raise SystemExit("The commit probe uses Windows process counters.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--with-header", action="store_true")
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)
    methods = ["pt", "numpy"] + (["header"] if args.with_header else [])
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("torch", "safetensors", "size_mib", "reader", "commit_change_bytes"))
    with TemporaryDirectory() as tmp:
        for mib in (1, 32, 128, 256):
            path = Path(tmp) / f"{mib}.safetensors"
            n = mib * 2**20
            fixture(path, n)
            for method in methods:
                commit = measure(path, n, method)
                if mib > 1:
                    out.writerow((torch.__version__, version("safetensors"), mib, method, commit))
            path.unlink()


if __name__ == "__main__":
    main()
