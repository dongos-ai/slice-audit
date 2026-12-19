"""Generate actual model updates and a portable archive of discrete predictions."""

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load, verify, LANGS, training_masks
from src.design import PANEL
from src.intent import configure, Encoder, reference, update, predict, sync, WIDTH
from src.gate import low_margin


def risk_estimator(pilot, ref, lang):
    """Estimate negative-flip frequency from development runs in fixed margin bins."""
    data = np.load(pilot)
    dev_margin = -low_margin(data["base"])
    margin = -low_margin(ref)
    dev_good = data["good"]
    edges = np.quantile(dev_margin[dev_good], np.linspace(0, 1, 21)[1:-1])
    db = np.searchsorted(edges, dev_margin)
    b = np.searchsorted(edges, margin)
    risk = np.zeros(len(ref))
    for g in range(len(LANGS)):
        for h in range(len(edges) + 1):
            use = (data["group"] == g) & (db == h) & dev_good
            errors = ~data["correct"][:, use]
            risk[(lang == g) & (b == h)] = (1 + errors.sum()) / (2 + errors.size)
    return risk


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(cache, out):
    out.mkdir(exist_ok=True, parents=True)
    (cache / "weights").mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    verify(cache)
    data, labels = load(cache, final=True)
    train, test = data["train"], data["test"]
    fit, update_mask = training_masks(train.ids)
    times = {"input_s": time.perf_counter() - start}
    configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    enc = Encoder(cache / "model", device)
    sync(device)
    t = time.perf_counter()
    train_h = enc.cache(train)
    sync(device)
    times["cache_train_s"] = time.perf_counter() - t
    t = time.perf_counter()
    base, ref_losses = reference(enc.tail, train_h, train)
    sync(device)
    times["train_reference_s"] = time.perf_counter() - t
    torch.save(base.state_dict(), cache / "weights" / "reference.pt")
    t = time.perf_counter()
    test_h = enc.cache(test)
    ref = predict(base, test_h)
    times["cache_and_score_reference_s"] = time.perf_counter() - t
    ref_class = ref.argmax(1)
    ref_good = ref_class == test.label
    t = time.perf_counter()
    risk = risk_estimator(cache / "pilot.npz", ref, test.language)
    times["dev_risk_fit_s"] = time.perf_counter() - t
    print(
        f"Reference {ref_good.sum()}/{len(ref_good)} in {time.perf_counter() - start:.1f} seconds",
        flush=True,
    )
    classes = []
    trainlog = []
    all_losses = [
        dict(candidate=-1, batch=i, loss=float(value)) for i, value in enumerate(ref_losses)
    ]
    for row in PANEL:
        j = row["candidate"]
        dom = None
        if j >= 48:
            class_mask = np.array([name.split("_")[0] == row["focus"] for name in labels])
            dom = class_mask[train.label]
        t = time.perf_counter()
        updated, losses = update(
            base, train_h, train, row["seed"], j % 8, row["share"], row["steps"], row["lr"], dom
        )
        sync(device)
        elapsed = time.perf_counter() - t
        torch.save(updated.state_dict(), cache / "weights" / f"{j}.pt")
        t = time.perf_counter()
        candidate = predict(updated, test_h)
        inference = time.perf_counter() - t
        if not np.isfinite(candidate).all():
            raise ValueError(f"invalid logits on {j}")
        classes.append(candidate.argmax(1))
        trainlog.append({**row, "training_s": elapsed, "cached_eval_s": inference})
        all_losses.extend(
            dict(candidate=j, batch=i, loss=float(value)) for i, value in enumerate(losses)
        )
        print("update", j, "completed", flush=True)
    times["total_s"] = time.perf_counter() - start
    info = dict(
        python=platform.python_version(),
        system=platform.platform(),
        numpy=np.__version__,
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        memory_peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
        max_split_logit_input_difference=enc.max_diff,
        max_tokens=WIDTH,
        split_rows={key: len(s.ids) for key, s in data.items()},
        filtered_rows={key: s.removed for key, s in data.items()},
        fit=int(fit.sum()),
        updates=int(update_mask.sum()),
        timings=times,
    )
    (out / "machine.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    write_csv(out / "training.csv", trainlog)
    write_csv(out / "losses.csv", all_losses)
    # No raw text or upstream weights. Integer classes support independent rescoring.
    np.savez_compressed(
        out / "panel.npz",
        language=test.language.astype("u1"),
        uid=test.ids.astype("i4"),
        truth=test.label.astype("u1"),
        reference=ref_class.astype("u1"),
        risk=low_margin(ref),
        dev_risk=risk,
        candidates=np.asarray(classes, dtype="u1"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.cache, a.out)
