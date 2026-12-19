"""Rescore all public predictions and rerun each audit. NumPy only."""

import argparse
from pathlib import Path
from src.evaluate import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=Path("results/panel.npz"))
    p.add_argument("--out", type=Path, default=Path("rerun"))
    args = p.parse_args()
    summary = run(args.panel, args.out)
    print(summary["advantages"]["uniform_gate"])
