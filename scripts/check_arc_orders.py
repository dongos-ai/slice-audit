"""Rebuild ARC purchases from stopping depths with a separate PCG64 implementation.

This checks the sampling and caching schedule, conditional on the observed depths.
The caller checks predictions against the census and verifies stopping decisions.
"""

from hashlib import sha256
from operator import index

import numpy as np

from verify_trajectories import pcg_words, require


def integer(x, minimum=1):
    try:
        value = index(x)
    except TypeError as exc:
        raise ValueError("expected an integer") from exc
    require(not isinstance(x, (bool, np.bool_)) and value >= minimum, "invalid order setting")
    return value


def orders(rep, marker, sizes):
    """Shuffle each task independently using the published seed text and global IDs."""
    material = f"chain-1/pythia-2.8b-arc/{rep}/{marker}".encode("utf8")
    seed = int.from_bytes(sha256(material).digest()[:16], "big")
    offset = 0
    for g, size in enumerate(sizes):
        ids = list(range(offset, offset + size))
        words = pcg_words(seed, g)
        # Reverse Fisher-Yates with rejection of masked indices above the endpoint.
        for i in range(size - 1, 0, -1):
            mask = (1 << i.bit_length()) - 1
            j = next(words) & mask
            while j > i:
                j = next(words) & mask
            ids[i], ids[j] = ids[j], ids[i]
        yield ids
        offset += size


def check_orders(arm, rep, sizes, keys, depths, raw, window=8, batch=64):
    """Reject any missing, reordered, duplicate or extra paid model/question submission.

    A whole window's misses are submitted in task order before the individual
    candidate batches. A retired task buys no subsequent windows. An interior
    model may answer its neighbor from any earlier purchase, even on fresh orders.
    """
    require(arm in ("census", "fresh", "shared"), "unknown ARC policy")
    rep, window, batch = integer(rep, 0), integer(window), integer(batch)
    sizes = tuple(integer(n) for n in sizes)
    require(sizes and sum(sizes) <= np.iinfo(np.int32).max, "invalid suite size")
    models = tuple(int(key) for key in keys)
    require(
        len(models) >= 2
        and len(set(models)) == len(models)
        and all(0 <= model <= np.iinfo(np.int32).max for model in models),
        "invalid model keys",
    )
    depths = [tuple(integer(d) for d in row) for row in depths]
    require(
        len(depths) == (0 if arm == "census" else len(models) - 1), "wrong number of depth rows"
    )
    for row in depths:
        require(
            len(row) == len(sizes)
            and all(d <= n and (d == n or d % batch == 0) for n, d in zip(sizes, row, strict=True)),
            "invalid task stopping depth",
        )
    types = {"step": np.int32, "width": np.int32, "ids": np.int32, "pred": np.uint8}
    require(
        set(raw) == set(types)
        and all(
            type(raw[k]) is np.ndarray and raw[k].ndim == 1 and raw[k].dtype == t
            for k, t in types.items()
        ),
        "incorrect ARC transcript schema",
    )
    require(
        len(raw["step"]) == len(raw["width"]) and len(raw["ids"]) == len(raw["pred"]),
        "misaligned ARC transcript",
    )
    purchased = {k: set() for k in models}
    part = cursor = 0

    def submit(model, items):
        nonlocal part, cursor
        if not items:
            return
        end = cursor + len(items)
        require(
            part < len(raw["step"])
            and raw["step"][part] == model
            and raw["width"][part] == len(items),
            f"wrong model or boundary at submission {part}",
        )
        require(
            raw["ids"][cursor:end].tolist() == items, f"wrong question order at submission {part}"
        )
        before = len(purchased[model])
        purchased[model].update(items)
        require(len(purchased[model]) == before + len(items), "duplicate model-question score")
        cursor = end
        part += 1

    if arm == "census":
        all_ids = list(range(sum(sizes)))
        for key in models:
            submit(key, all_ids)
    span = batch * window
    for edge, row in enumerate(depths):
        previous, current = models[edge : edge + 2]
        permutation = list(orders(rep, "all" if arm == "shared" else edge, sizes))
        for start in range(0, max(row), span):
            # At a window boundary all tasks with remaining draws are active.
            # Charge their entire missing window, even past the eventual stop.
            refs = [
                q
                for ids, depth in zip(permutation, row, strict=True)
                if start < depth
                for q in ids[start : start + span]
                if q not in purchased[previous]
            ]
            submit(previous, refs)
            for turn in range(start, min(start + span, max(row)), batch):
                ids = [
                    q
                    for order, depth in zip(permutation, row, strict=True)
                    for q in order[turn : min(turn + batch, depth)]
                ]
                require(purchased[previous].issuperset(ids), "missing reference score")
                submit(current, ids)
    require(part == len(raw["step"]) and cursor == len(raw["ids"]), "trailing submissions or IDs")
