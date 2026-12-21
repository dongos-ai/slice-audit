"""Reconstruct the shared-order error down to task-relative IDs and betting evidence."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.chains import csv_rows,write,TASKS
from src.chain import replay_seed
from src.difference import SCALE,audit_pair,bet_fraction,wealth_after


def replay(src,out):
    errors=[r for r in csv_rows(out/"decisions.csv") if r["decision"]!=r["truth"]]
    if len(errors)!=1 or errors[0]["policy"]!="shared" or errors[0]["decision"]!="ship":
        raise ValueError("archive no longer matches the documented example")
    row=errors[0]
    run=row["run"]
    with np.load(src/(run+".npz")) as z:
        edge=int(row["edge"])
        steps=z["steps"]
        pair=z["hits"][edge:edge+2]
        sizes=z["sizes"].tolist()
    if [int(row[k]) for k in ("ref","step")]!=steps[edge:edge+2].tolist():
        raise ValueError("changed pair")
    offsets=np.cumsum([0]+sizes)
    threshold=np.asarray(sizes)*3//100+1
    by_task=np.add.reduceat(pair.astype(np.int64),offsets[:-1],axis=1)
    bad=np.flatnonzero(by_task[0]-by_task[1]>=threshold)
    if len(bad)!=1:
        raise ValueError("expected one failing task")
    group=bad.item()
    seed=replay_seed(run,int(row["rep"]))
    batches=[]
    def ask(ids):
        batches.append(ids.copy())
        return pair[:,ids]
    den=40*(len(steps)-1)
    rec=audit_pair(sizes,ask,seed,den=den)
    if (rec.outcome,rec.reason,rec.rounds,rec.depths)!=(row["decision"],row["reason"],
        int(row["rounds"]),tuple(int(row[t]) for t in TASKS)):
        raise ArithmeticError("audit did not reproduce")
    ordered=[]
    trace=[]
    n=sizes[group]
    k=int(threshold[group])
    wealth=SCALE
    depth=m=h=0
    for i,ids in enumerate(batches,1):
        signed=[]
        for q in ids:
            task=int(np.searchsorted(offsets,q,side="right")-1)
            a,b=map(int,pair[:,q])
            ordered.append(dict(round=i,id=int(q),task=TASKS[task],row=int(q-offsets[task]),
                                reference_correct=a,candidate_correct=b))
            if task==group:
                signed.append(a-b)
        if not signed:
            continue
        fraction=bet_fraction(n,depth,m,h,k)
        wealth=wealth_after(wealth,n-depth,k-m,fraction,signed,1)
        m+=sum(signed)
        depth+=len(signed)
        h+=len(signed)-signed.count(0)
        trace.append(dict(round=i,task=TASKS[group],observed=depth,net_losses=m,
                          changes=h,stake_over_256=fraction,wealth_integer=wealth,
                          wealth_ratio=wealth/SCALE,required=den,unseen=n-depth,
                          full_net_losses=int(by_task[0,group]-by_task[1,group]),first_bad=k))
    if (wealth<den*SCALE or any(r["wealth_integer"]>=den*SCALE for r in trace[:-1])
        or depth!=rec.depths[group] or len(set(x["id"] for x in ordered))!=rec.calls):
        raise ArithmeticError("inconsistent miss explanation")
    write(out/"miss_order.csv",ordered)
    write(out/"miss_evidence.csv",trace)
    print("Reconstructed",run,"edge",edge,"seed",seed,trace[-1])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    replay(a.src,a.out)
