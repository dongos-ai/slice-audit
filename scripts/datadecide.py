"""Reduce DataDecide score archives to aligned correctness matrices without text."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import numpy as np

TASKS=("arc_challenge","arc_easy","boolq","csqa","openbookqa","piqa","socialiqa","winogrande")
SIZES=("750M","1B")
FILE=re.compile(r"([^/]+)/([^/]+)/seed-(\d+)/step-(\d+)\.tar\.gz")
SCORE="acc_per_char"


def unpack(buf,step):
    found={}
    with tarfile.open(fileobj=io.BytesIO(buf),mode="r|gz",bufsize=1<<20) as nested:
        for member in nested:
            task=Path(member.name).name.removesuffix("-predictions.jsonl")
            if task not in TASKS:
                continue
            if member.name!=f"step-{step}/{task}-predictions.jsonl" or not member.isfile() or task in found:
                raise ValueError("misplaced predictions")
            rows={}
            for line in nested.extractfile(member):
                ob=json.loads(line)
                mt=ob["metrics"]
                idx=ob["doc_id"]
                key=(idx,ob["native_id"],mt["correct_choice"])
                hit=mt[SCORE]
                if (idx in rows or hit not in (0,1) or ob["label"]!=key[-1]
                    or int(mt["predicted_index_per_char"]==key[-1])!=hit):
                    raise ValueError("ambiguous row or score")
                rows[idx]=key,bool(hit)
            found[task]=[rows[i] for i in range(len(rows))]
    if set(found)!=set(TASKS):
        raise ValueError(f"incomplete tasks {set(TASKS)-set(found)}")
    keys=[[key for key,hit in found[t]] for t in TASKS]
    digest=hashlib.sha256(json.dumps(keys,separators=(",",":")).encode()).hexdigest()
    return digest,[len(x) for x in keys],np.array([hit for t in TASKS for _,hit in found[t]],bool)


def reduce_model(path,out,mixture):
    runs={}
    expected=None
    with tarfile.open(path,"r|gz",bufsize=1<<20) as outer:
        for item in outer:
            if not item.isfile():
                continue
            match=FILE.fullmatch(item.name)
            if not match or match[1]!=mixture:
                raise ValueError(item.name)
            if match[2] not in SIZES:
                continue
            key=match[2],int(match[3])
            step=int(match[4])
            if step==0:
                continue
            if step in runs.setdefault(key,{}) or item.size>64<<20:
                raise ValueError("duplicate or oversized checkpoint")
            data=outer.extractfile(item).read()
            digest,sizes,hits=unpack(data,step)
            if expected is None:
                expected=digest
            if digest!=expected:
                raise ValueError("question alignment changed")
            runs[key][step]=hits
            if len(runs[key])%8==1:
                print(mixture,key,step,sizes,flush=True)
    rows=[]
    for (size,seed),checkpoints in sorted(runs.items()):
        steps=sorted(checkpoints)
        if len(steps)<2:
            raise ValueError("empty trajectory")
        hits=np.stack([checkpoints[s] for s in steps])
        name=f"{mixture}-{size}-{seed}.npz"
        np.savez_compressed(out/name,steps=steps,hits=hits,sizes=sizes,tasks=TASKS,identity=expected)
        rows.append(dict(mixture=mixture,size=size,seed=seed,steps=len(steps),first=steps[0],last=steps[-1],
                         items=hits.shape[1],identity=expected,file=name))
    if not rows:
        raise ValueError("empty panel")
    with (out/(mixture+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("mixes",nargs="+",choices=("c4","dclm-baseline","dolma1.7","fineweb-edu"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for mix in a.mixes:
        reduce_model(a.cache/"traces"/(mix+".tar.gz"),a.out,mix)
