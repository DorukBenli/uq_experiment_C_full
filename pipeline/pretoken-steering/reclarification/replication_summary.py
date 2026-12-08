import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def summarize_replication(root):
    out={}
    for mod in ("llama_chat","qwen_chat"):
        z=json.loads((root/(mod+"-replication.json")).read_text())
        scores=pd.DataFrame(z["scores"])
        ds=pd.DataFrame(z["dialogues"])
        di={}
        for st,g in scores.groupby("style"):
            w=g.pivot(index=["family","pair","question"],columns="swapped",values=["p","label"])
            change=(w["p"][1]-w["p"][0])*(2*w["label"][1]-1)
            pairwin=((change>0).astype(float)+.5*(change==0)).groupby(["family","pair"]).mean()
            rng=np.random.default_rng(2480)
            boot=np.column_stack([rng.choice(v.to_numpy(),(2000,len(v))) for _,v in pairwin.groupby(level=0)]).mean(1)
            v=g[g.swapped==0]
            ispos=v.label.astype(bool)
            n=ispos.sum()
            auc=(rankdata(v.p)[ispos].sum()-n*(n+1)/2)/(n*(len(v)-n))
            di[st]=dict(swap_win=pairwin.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),original_auc=auc,
                         brier=float(((v.p-v.label)**2).mean()),ties=int((change==0).sum()))
        df=ds.groupby(["different","channel"]).agg(ask_rate=("asked","mean"),acc=("correct","mean"),distinguishing=("informative","mean"))
        ex=ds[(ds.asked)&(ds.different==1)&(ds.channel=="honest")].head(1)
        out[mod]=dict(revision=z["revision"],swap=di,dialogue={f"{a}/{b}":r.to_dict() for (a,b),r in df.iterrows()},
                      example=ex.iloc[0].to_dict() if len(ex) else None)
    (root/"replication-summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    summarize_replication(p.parse_args().out)
