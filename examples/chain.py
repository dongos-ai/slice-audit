"""Replay one fixed chain through the installed callback API using archived scores."""

from pathlib import Path

import numpy as np
from sliceaudit.chain import audit_chain, replay_seed


def main():
    archive = Path(__file__).resolve().parents[1] / "results/chain_inputs/dolma1.7-no-code-1B-2.npz"
    with np.load(archive) as panel:
        sizes = panel["sizes"].tolist()
        checkpoints = list(map(str, panel["steps"]))
        hits = dict(zip(checkpoints, panel["hits"], strict=True))

    def score(checkpoint, ids):
        # Replace this lookup with inference on the requested rows only.
        # Preserve ID order. Here True means correct for either model.
        return hits[checkpoint][ids]

    # The models and all comparisons are fixed in advance. Use this public
    # seed to reproduce replay zero. Omit seeds for a new randomized audit.
    seed = replay_seed(archive.stem, 0)
    baseline = None
    for window in (1, 8):
        records = audit_chain(
            sizes,
            checkpoints,
            score,
            shared=True,
            seeds=[seed],
            lookahead_batches=window,
        )
        stops = [r.audit for r in records]
        if baseline is not None and stops != baseline:
            raise ArithmeticError("prefetch changed a stopping decision")
        baseline = stops
        print(
            f"{window} batch window | {len(records)} comparisons | "
            f"{sum(x.outcome == 'block' for x in stops)} blocks | "
            f"{sum(r.paid for r in records):,} paid scores | "
            f"{sum(r.unused_reference for r in records):,} unused | "
            f"{sum(r.model_loads for r in records):,} model loads"
        )


if __name__ == "__main__":
    main()
