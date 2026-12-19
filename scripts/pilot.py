"""Exploration on train and dev only. Never request test examples here."""

import sys
from pathlib import Path
import time
import json

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load, verify, LANGS
from src.intent import configure, Encoder, reference, update, predict, sync


def main(folder):
    start = time.perf_counter()
    verify(folder)
    parts, _ = load(folder)
    train, dev = parts["train"], parts["dev"]
    configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = Encoder(folder / "model", device)
    print(device, enc.max_diff, "load", round(time.perf_counter() - start, 1), flush=True)
    train_h = enc.cache(train)
    dev_h = enc.cache(dev)
    sync(device)
    print("prefix cached", round(time.perf_counter() - start, 1), flush=True)
    base, _ = reference(enc.tail, train_h, train)
    pred = predict(base, dev_h)
    good = pred.argmax(1) == dev.label
    print(
        "reference",
        good.mean(),
        np.round([good[dev.language == i].mean() for i in range(8)], 3),
        "time",
        time.perf_counter() - start,
        flush=True,
    )
    table = []
    outputs = []
    for j, (share, steps, lr) in enumerate(
        [
            (0, 12, 5e-6),
            (0, 32, 1e-5),
            (0.5, 48, 2e-5),
            (0.9, 64, 4e-5),
            (0.98, 96, 6e-5),
            (0, 100, 3e-5),
        ]
    ):
        for i in [0, 4, 7]:
            model, _ = update(base, train_h, train, 4100 + 8 * j + i, i, share, steps, lr)
            p = predict(model, dev_h)
            correct = p.argmax(1) == dev.label
            outputs.append(correct)
            rates = [float((~correct[good & (dev.language == k)]).mean()) for k in range(8)]
            table.append(
                dict(share=share, steps=steps, lr=lr, focus=i, acc=correct.mean(), flips=rates)
            )
            print(
                j,
                LANGS[i],
                round(correct.mean() - good.mean(), 4),
                np.round(rates, 3),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    (folder / "pilot.json").write_text(json.dumps(table, indent=2))
    np.savez(
        folder / "pilot.npz", base=pred, good=good, correct=np.stack(outputs), group=dev.language
    )
    print("peak", torch.cuda.max_memory_allocated() if device.type == "cuda" else None)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
