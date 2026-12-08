"""Paired cost-adjusted utility of routing a generated follow-up question."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def summary(root):
    out={}
    for m in ("llama_chat","qwen_chat"):
        d=pd.DataFrame(json.loads((root/(m+"-gate.json")).read_text()))
        def aggregate(ch):
            return d[d.channel==ch].groupby(["family","pair","history"]).agg(
                    p=("p","first"),different=("different","first"),direct=("direct_correct","mean"),
                    after=("after_correct","mean"),targets=("targets_slot","first"))
        a=aggregate("honest")
        b=aggregate("blind")
        gated=a.p>=.50
        au=a.after.to_numpy(); ac=a.direct.to_numpy()
        spend=float(gated.mean())
        g=gated.to_numpy().astype(float)
        outcome={}
        for name,q in [("never",np.zeros(len(g))),("always",np.ones(len(g))),("same_budget_random",np.full(len(g),spend)),
                       ("probe_gate",g),("table_gate",a.different.to_numpy())]:
            accuracy=ac+q*(au-ac)
            blind=ac+q*(b.after.to_numpy()-ac)
            outcome[name]=dict(accuracy=accuracy.mean(),ask=float(q.mean()),utility=(accuracy-.1*q).mean(),
                               blind_accuracy=blind.mean(),ask_same=q[a.different==0].mean(),ask_diff=q[a.different==1].mean())
        def bounds(v):
            p=pd.Series(v,index=a.index).groupby(["family","pair"]).mean()
            rng=np.random.default_rng(1005)
            boots=np.column_stack([rng.choice(z.to_numpy(),(2000,len(z))) for _,z in p.groupby(level=0)]).mean(1)
            return np.quantile(boots,[.025,.975]).tolist()
        gain=au-ac-.1
        # Recompute the matched reference ask rate in every resample.
        groups=pd.DataFrame(dict(g=g,gain=gain,product=g*gain),index=a.index).groupby(["family","pair"]).mean()
        rng=np.random.default_rng(8083)
        draw=np.column_stack([rng.choice(np.flatnonzero(groups.index.get_level_values(0)==f),(2000,len(v))) for f,v in groups.groupby(level=0)])
        z=groups.to_numpy()[draw].mean(1)
        matchci=np.quantile(z[:,2]-z[:,0]*z[:,1],[.025,.975]).tolist()
        out[m]=dict(policies=outcome,vs_random=float(((g-spend)*gain).mean()),random_ci=matchci,
                   vs_never=float((g*gain).mean()),never_ci=bounds(g*gain),state_count=len(g),
                   useful_field_when_asked_and_needed=float(a.loc[gated & (a.different==1),"targets"].mean()) if (gated&(a.different==1)).any() else None)
    (root/"gate-summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    summary(p.parse_args().out)
