"""Repeat the intervention panel on four references using a shared frozen prefix."""

import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load, verify
from src.design import PANEL
from src.evaluate import archive, write_csv
from src.gate import low_margin
from src.intent import BASE_SEED, configure, Encoder, Tail, reference, update, predict, sync


def run(cache, out):
    primary = archive(out / "panel.npz")
    t0 = time.perf_counter()
    verify(cache)
    data, labels = load(cache, final=True)
    train, test = data["train"], data["test"]
    for k, values in (("uid", test.ids), ("truth", test.label), ("language", test.language)):
        if not np.array_equal(primary[k], values):
            raise ValueError(f"data differ from original panel: {k}")
    configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    enc = Encoder(cache / "model", device)
    train_h = enc.cache(train)
    test_h = enc.cache(test)
    sync(device)
    times = dict(setup_s=time.perf_counter() - t0)
    references = []
    risks = []
    candidates = []
    log = []
    for index in range(1, 5):
        seed = BASE_SEED + index
        torch.manual_seed(seed)
        # Draw a new head. Every call to learn() copies its input, so the
        # pretrained layer used to start this reference has never been updated.
        initial = Tail(copy.deepcopy(enc.tail.block)).to(device)
        base, loss = reference(initial, train_h, train, seed)
        pred = predict(base, test_h)
        if not np.isfinite(pred).all():
            raise ArithmeticError("nonfinite reference scores")
        references.append(pred.argmax(1))
        risks.append(low_margin(pred))
        log.append(
            dict(
                parent=index,
                candidate=-1,
                seed=seed,
                steps=len(loss),
                mean_loss=float(loss.mean()),
                accuracy=float((references[-1] == test.label).mean()),
            )
        )
        guesses = []
        for cfg in PANEL:
            j = cfg["candidate"]
            domain = None
            if j >= 48:
                domain = np.array([name.split("_")[0] == cfg["focus"] for name in labels])[
                    train.label
                ]
            child_seed = cfg["seed"] + 2000 * index
            model, loss = update(
                base,
                train_h,
                train,
                child_seed,
                j % 8,
                cfg["share"],
                cfg["steps"],
                cfg["lr"],
                domain,
            )
            pred = predict(model, test_h)
            if not np.isfinite(pred).all():
                raise ArithmeticError("nonfinite candidate scores")
            guesses.append(pred.argmax(1))
            log.append(
                dict(
                    parent=index,
                    candidate=j,
                    seed=child_seed,
                    steps=len(loss),
                    mean_loss=float(loss.mean()),
                    accuracy=float((guesses[-1] == test.label).mean()),
                )
            )
        candidates.append(guesses)
        print(f"Reference {index} complete at {time.perf_counter() - t0:.1f}s", flush=True)
    times.update(
        total_s=time.perf_counter() - t0,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
    )
    (out / "parents_machine.json").write_text(json.dumps(times, indent=2) + "\n")
    write_csv(out / "parents_training.csv", log)
    np.savez_compressed(
        out / "parents.npz",
        reference=np.array(references, dtype="u1"),
        risk=np.array(risks),
        candidates=np.array(candidates, dtype="u1"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.cache, args.out)
