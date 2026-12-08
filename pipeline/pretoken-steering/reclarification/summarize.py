import json, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--out",type=Path,required=True)
RCL=parser.parse_args().out
def calc_auc(a,y):
    y=y.astype(bool); n=sum(y); return (rankdata(a)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
out_re={}
for mod in ("qwen","llama"):
    d=pd.DataFrame(json.loads((RCL/(mod+"-dialogues.json")).read_text()))
    s=pd.DataFrame(json.loads((RCL/(mod+"-styles.json")).read_text()))
    w=pd.DataFrame(json.loads((RCL/(mod+"-swap.json")).read_text()))
    reps={}
    for sty,g in w.groupby("style"):
        wide=g.pivot(index=["pair","family","history"],columns="swapped",values=["gold","score"])
        z=(wide["score"][1]-wide["score"][0])*(2*wide["gold"][1]-1)
        pairwin=(z>0).astype(float)+.5*(z==0)
        pp=pairwin.groupby(["family","pair"]).mean()
        rng=np.random.default_rng(2480)
        bs=np.column_stack([rng.choice(gr.to_numpy(),(2000,len(gr))) for _,gr in pp.groupby(level="family")]).mean(1)
        reps[sty]=dict(follows_swap=pairwin.mean(),ties=int((z==0).sum()),ci=np.quantile(bs,[.025,.975]).tolist(),
            auc_unswapped=calc_auc(g[g.swapped==0].score,g[g.swapped==0].gold),auc_swapped=calc_auc(g[g.swapped==1].score,g[g.swapped==1].gold))
    out_re[mod]=dict(free=d.groupby(["different","channel"]).correct.mean().to_dict(),
        styles=s.groupby(["different","style"]).correct.mean().to_dict(), swap=reps)
    # Print a transcript exactly as generated on a mismatch paired with its same-intent blind comparator.
    joined=d.pivot(index=["pair","different","intent","question","gold"],columns="channel",values=["final","correct","reply"]).reset_index()
    candidate=joined[(joined["different"]==1)&(joined["correct"]["honest"]!=joined["correct"]["blind"])]
    if len(candidate)==0: candidate=joined[joined["different"]==1]
    row=candidate.iloc[0]
    ex={k:str(row[(k,"")]) for k in ["pair","intent","question","gold"]}
    ex.update({k:str(row[(k,"honest")]) for k in ["reply","final"]})
    ex["blind_final"]=str(row[("final","blind")])
    out_re[mod]["example"]=ex
    for k in ("free","styles"):
        out_re[mod][k]={f"{a}/{b}":float(v) for (a,b),v in out_re[mod][k].items()}
print(json.dumps(out_re,indent=2))
(RCL/"followup-summary.json").write_text(json.dumps(out_re,indent=2))
