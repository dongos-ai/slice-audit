"""Measure the one-visit peak policies on the same immutable answer arrays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from scripts.peak_study import exercise


def study(job):
    path,out=job
    with np.load(path,allow_pickle=False) as f:
        steps=list(map(int,f["steps"]))
        bits=f["hits"]
        sizes=tuple(map(int,f["sizes"]))
    primary=tuple(sorted(range(len(sizes)),key=sizes.__getitem__))
    names=list(map(str,steps))
    audits={}
    for key,order,batch in (("main",primary,64),("reverse",primary[::-1],64),("single",primary,1)):
        audits[key]={method:exercise(names,bits,sizes,method,order,batch)
                     for method in ("record","terminal")}
    data=dict(run=path.stem,steps=steps,audits=audits)
    encoded=json.dumps(data,separators=(",",":"),sort_keys=True,allow_nan=False).encode("ascii")
    dest=out/(path.stem+".json.gz")
    with dest.open("xb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as stream:
        stream.write(encoded)
    return (path.stem, *(sum(offer["paid"] for offer in group) for group in audits["main"].values()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=2,choices=range(1,5))
    args=p.parse_args()
    jobs=[(src,args.out) for src in sorted(args.inputs.glob("*.npz"))]
    if not jobs:
        p.error("no trajectories found")
    args.out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(study,jobs):
            print(*row,flush=True)


if __name__=="__main__":
    main()
