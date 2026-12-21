"""Screen a smaller replacement against a fully scored Pythia-2.8B incumbent.

Each process runs one export, an independent census, then the fixed 3x3
timing experiment. Record all measured decisions, including wrong ones.
"""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.arc import checked_predictions, peak_rss_kib, verify_sample
from scripts.artifacts import fetch
from scripts.scale_loader import load_scale
from scripts.scale_weights import ARCH, LOCK, fetch_scale, attest
from src import bounds, profile
from src.harness import LiveChoices, check_tokenization, direct, evaluate_question, local_model, suite
from src.session import AuditPlan

SIZES = tuple(ARCH)
TASKS = {"ARC-Challenge": 1172, "ARC-Easy": 2376}
POLICIES = ("census", "uniform", "routed")
N = sum(TASKS.values())


def rotate(rep):
    return POLICIES[rep:] + POLICIES[:rep]


def seed(size, rep):
    return 156000 + 100 * SIZES.index(size) + rep


def plan(method, reference):
    return AuditPlan(TASKS, reference, method=method, attempts=len(SIZES), batch=64)


def run_policy(reference, method, key, reader):
    if method == "census":
        wrong = reader(range(N))
        outcome = plan("uniform", reference).rule.vote(wrong)
        return outcome, "census", [list(range(N))]
    gate = plan(method, reference)

    def ask(ids):
        return dict(zip(ids, reader(ids), strict=True))

    result = gate.run(ask, seed=key)
    if result.decision == "unresolved" or result.completed != result.requested:
        raise RuntimeError("trial lacks a complete answer")
    return result.decision, result.reason, [list(map(int, batch)) for batch, _ in result.transcript]


def measured(lm, items, reference, gold, size, rep, method):
    import torch

    key = seed(size, rep)
    # Paired draws can visit identical states. Charge the first evaluation
    # of each state to its own trial, regardless of arm order (SCALE-CACHE.md).
    profile.decide.cache_clear()
    profile.support.cache_clear()
    profile.mass.cache_clear()
    bounds.small_tail.cache_clear()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    reader = LiveChoices(lm, items)
    decision, reason, batches = run_policy(reference, method, key, reader)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    ids = [idx for row in batches for idx in row]
    if (
        len(set(ids)) != len(ids)
        or len(ids) != reader.calls
        or not np.array_equal(reader.pred[ids], gold[ids])
        or reader.choices != sum(len(items[i].choices) for i in ids)
    ):
        raise ArithmeticError("charged scores do not reproduce the independent census")
    print("timed",size,rep,method,decision,reader.calls,reader.choices,round(elapsed,3),flush=True)
    return dict(rep=rep, method=method, seed=key, seconds=elapsed,
                peak_bytes=torch.cuda.max_memory_allocated(), peak_kib=peak_rss_kib(),
                decision=decision, reason=reason, questions=reader.calls, choices=reader.choices,
                batches=batches,predictions=reader.pred[ids].tolist())


def evaluate(cache, arc, size):
    import lm_eval
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("live reproduction requires the CUDA inference environment")
    fetch(cache, [f"{task}/test" for task in TASKS], offline=True)
    path = fetch_scale(cache,size, offline=True)
    items, sizes, groups, identity = suite(cache,"test")
    if dict(zip(groups, sizes, strict=True)) != TASKS or tuple(groups) != tuple(TASKS):
        raise ValueError("unexpected ARC panel")
    truth = np.array([item.label for item in items],dtype=np.uint8)
    counts = np.array([len(item.choices) for item in items],dtype=np.uint8)
    ref = checked_predictions(arc,143000,sizes,groups,identity,truth,counts)==truth
    lm = local_model(path, "cuda", loader=load_scale)
    if lm.model.training:
        raise ArithmeticError("model must be in evaluation mode")
    state = attest(path,lm)
    print("weights",size,state,flush=True)
    print("longest", check_tokenization(lm,items),flush=True)
    prediction, likelihoods, lengths, checks = [],[],[],[]
    selected = set(np.linspace(0,len(items)-1,12,dtype=int))
    for j,q in enumerate(items):
        winner,_,arr = evaluate_question(lm,q,j)
        prediction.append(int(winner))
        likelihoods.append(arr.tolist())
        lengths.append(list(map(len,q.choices)))
        if j in selected:
            extra = direct(lm,q)
            verify_sample(winner,arr,extra,q.choices)
            checks.append(dict(id=j,values=extra.tolist()))
    pred = np.array(prediction,dtype=np.uint8)
    print("independent census",size, int((pred==truth).sum()), flush=True)
    runs = [measured(lm,items,ref,pred,size,rep,method) for rep in range(3) for method in rotate(rep)]
    versions = dict(torch=str(torch.__version__),numpy=np.__version__,transformers=transformers.__version__,
                    lm_eval=lm_eval.__version__)
    return dict(size=size,revision=json.loads(LOCK.read_text())[size]["revision"],identity=identity,
                hardware=torch.cuda.get_device_name(),versions=versions,state=state,direct=checks,
                lengths=lengths,likelihoods=likelihoods,predictions=prediction,runs=runs)


def generate(cache, arc, out, size):
    out.mkdir(parents=True,exist_ok=True)
    dest = out / (size + ".json.gz")
    if dest.exists():
        raise FileExistsError(dest)
    data = evaluate(cache,arc,size)
    payload = json.dumps(data,separators=(",",":"),allow_nan=False).encode("utf8")
    with dest.open("xb") as f, gzip.GzipFile(fileobj=f,filename="",mode="wb",mtime=0) as g:
        g.write(payload)
    print("complete", json.dumps(dict(size=size,questions=sum(r["questions"] for r in data["runs"]),
          seconds=sum(r["seconds"] for r in data["runs"]))),flush=True)


def screens(arc, logs, output):
    """Rebuild all 320 candidate decisions, including every measured request."""
    with np.load(arc / "step143000.npz",allow_pickle=False) as z:
        truth, counts = z["truth"], z["choices"]
        reference = checked_predictions(arc,143000,tuple(TASKS.values()),tuple(TASKS),str(z["identity"]),truth,counts)==truth
    rows = []
    for size in SIZES:
        with gzip.open(logs / (size+".json.gz"),"rt",encoding="utf8") as f:
            data=json.load(f)
        pred=np.array(data["predictions"])
        if data["size"]!=size or data["revision"]!=json.loads(LOCK.read_text())[size]["revision"] or pred.shape!=(N,):
            raise ValueError("wrong prediction identity")
        wrong=pred!=truth
        trials=iter(data["runs"])
        for rep in range(32):
            methods = rotate(rep) if rep<3 else POLICIES[1:]
            current = {}
            for method in methods:
                key=seed(size,rep)
                vote, why, batches = run_policy(reference,method,key,lambda ids:wrong[list(ids)])
                ids=[i for batch in batches for i in batch]
                charges = int(counts[ids].sum())
                row=dict(size=size,rep=rep,method=method,seed=key,decision=vote,
                         questions=len(ids),choices=charges,rounds=len(batches))
                if rep<3:
                    timed=next(trials)
                    cmp=dict(**row,reason=why,batches=batches,predictions=pred[ids].tolist())
                    for key,value in cmp.items():
                        if key not in ("size","rounds") and timed[key]!=value:
                            raise ArithmeticError(f"wrong {key} in {size}, draw {rep}, {method}")
                current[method]=row
            rows.extend(current[m] for m in POLICIES[1:])
        if next(trials,None) is not None:
            raise ValueError("extra measured trial")
    with output.open("w",encoding="ascii",newline="") as f:
        grid=csv.DictWriter(f,rows[0],lineterminator="\n")
        grid.writeheader()
        grid.writerows(rows)
    print("Replayed all 45 timed request sequences and 320 sampled decisions.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_subparsers(dest="mode",required=True)
    live=mode.add_parser("live")
    live.add_argument("cache",type=Path)
    live.add_argument("arc",type=Path)
    live.add_argument("out",type=Path)
    live.add_argument("size",choices=SIZES)
    cpu=mode.add_parser("replay")
    cpu.add_argument("arc",type=Path)
    cpu.add_argument("logs",type=Path)
    cpu.add_argument("csv",type=Path)
    args=p.parse_args()
    if args.mode=="live":
        os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        generate(args.cache,args.arc,args.out,args.size)
    else:
        screens(args.arc,args.logs,args.csv)


if __name__=="__main__":
    main()
