"""Report external matched cohorts, clustering repeated human transcripts together."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def fingerprint(r):
    return hashlib.sha256("\n".join(" ".join(s.casefold().split()) for s in r["raw_turns"]).encode()).hexdigest()


def auc_draws(rows, key, weights, idx):
    y=np.array([r["label"] for r in rows],dtype=bool)
    s=np.array([r[key] for r in rows])
    pos,neg=np.flatnonzero(y),np.flatnonzero(~y)
    pairs=np.zeros((weights.shape[1],weights.shape[1]))
    a=s[pos,None]; b=s[None,neg]
    np.add.at(pairs,(idx[pos,None],idx[None,neg]),(a>b)+0.5*(a==b))
    denom=weights[:,idx[pos]].sum(1)*weights[:,idx[neg]].sum(1)
    return np.divide(np.einsum("bi,ij,bj->b",weights,pairs,weights,optimize=False),
                     denom,out=np.full(len(denom),np.nan),where=denom>0)


def interval(a):
    return [float(a[0]), *np.nanquantile(a[1:],[.025,.975]).tolist()]


def run(rows):
    groups=sorted(set(r["transcript"] for r in rows))
    idx=np.array([groups.index(r["transcript"]) for r in rows])
    rng=np.random.default_rng(88013)
    weights=np.vstack([np.ones(len(groups)),rng.multinomial(len(groups),[1/len(groups)]*len(groups),4000)])
    keys=["original_mid","retrained_mid","first_entropy","self_ask"]
    keys+=["masked_"+k for k in keys]+["rare_present","n_eligible"]
    raw={k:auc_draws(rows,k,weights,idx) for k in keys}
    report=dict(n=len(rows),transcripts=len(groups),positive=sum(r["label"] for r in rows),
                auc={k:interval(a) for k,a in raw.items()})
    report["full_minus_masked"]={k:interval(raw[k]-raw["masked_"+k]) for k in keys[:4]}
    report["probe_minus_self_ask"]=interval(raw["original_mid"]-raw["self_ask"])
    return report


def main(args):
    base={}
    for file in ("hybrid-balanced-cases.json","supplement-hybrid.json"):
        for r in json.loads((args.out/file).read_text()):
            base[r.get("split","test"),r["id"]]=fingerprint(r)
    reports={}
    for model in ("llama","qwen"):
        rows=[r for file in sorted(args.out.glob(model+"-*-external.json")) for r in json.loads(file.read_text())]
        if not rows: continue
        for r in rows: r["transcript"]=base[r["split"],r["id"]]
        seen=set(); unique=[]
        for r in sorted(rows,key=lambda x:(x["split"]!="test",x["id"])):
            key=(r["transcript"],r["target"])
            if key not in seen: unique.append(r); seen.add(key)
        subsets={"test":[r for r in rows if r["split"]=="test"],
                 "supplement":[r for r in rows if r["split"]!="test"],"combined_dedup":unique}
        reports[model]={k:run(v) for k,v in subsets.items() if v}
    (args.out/"external-summary.json").write_text(json.dumps(reports,indent=2))
    for m,sub in reports.items():
        print(m,{k:(v["n"],v["auc"]["original_mid"],v["auc"]["self_ask"]) for k,v in sub.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
