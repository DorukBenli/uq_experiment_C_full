"""Readout-direction positive control before final normalization, before any output."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from run import ABC, Experiment, MODELS, batches

@torch.inference_mode()
def run(model,root):
    exp=Experiment(model)
    dirs=np.load(root/(model+"-directions.npz"))
    exp.direction=torch.from_numpy(dirs["direction"]).cuda()
    threshold=json.loads((root/(model+"-run.json")).read_text())["threshold"]
    norm=exp.lm.model.norm
    unembed=exp.lm.get_output_embeddings()
    codes=unembed.weight[exp.ids].float()
    axes=torch.nn.functional.normalize(codes-(codes.sum(0)-codes)/2,dim=-1)
    results=[]
    for panel,source in [("synthetic","prompts"),("frequency_control","equal-prompts"),("AmbigNQ","natural-prompts")]:
        rows=[json.loads(s) for s in (root/(source+".jsonl")).read_text().splitlines()]
        frame=pd.DataFrame([r for r in rows if r.get("split","test")=="test"])
        keep=set()
        for _,g in frame.groupby("family"):
            pairs=g.pair.drop_duplicates().tolist()
            keep.update(pairs[:len(pairs)//2])
        for batch in batches(frame[frame.pair.isin(keep)].to_dict("records")):
            cache={}
            def capture(_,args):
                cache["h"]=args[0][:,-1].detach().clone()
            hook=norm.register_forward_pre_hook(capture)
            try:
                baseline,rec=exp.forward([r["prompt"] for r in batch],"untouched")
            finally:
                hook.remove()
            h=cache["h"]
            target=torch.tensor([r["target"] for r in batch],device=h.device)
            gate=rec["projection"].to(h.device)>=threshold
            for arm,coef in [("untouched",0),("target_positive",.02),("target_negative",-.02),("target_gated",.02)]:
                dose=coef*h.float().norm(dim=-1)
                if arm=="target_gated":
                    dose=dose*gate
                edited=(h.float()+dose[:,None]*axes[target]).to(h.dtype)
                logits=unembed(norm(edited)).float()
                if arm=="untouched":
                    torch.testing.assert_close(logits,baseline,rtol=0,atol=0)
                probs=logits.softmax(-1)
                top=logits.argmax(-1).tolist()
                for i,r in enumerate(batch):
                    results.append(dict(panel=panel,model=model,pair=r["pair"],family=r["family"],amb=r["amb"],
                        rotation=r["rotation"],arm=arm,p_clarify=probs[i,exp.ids[r["target"]]].item(),
                        correct=int(top[i]==exp.ids[r["gold"]]),clarify=int(top[i]==exp.ids[r["target"]]),
                        gate=int(gate[i].item()),top=exp.tok.decode([top[i]])))
    pd.DataFrame(results).to_csv(root/(model+"-actuator.csv"),index=False)

def summarize(root):
    from analyze import draws,estimate
    frames=[pd.read_csv(root/(m+"-actuator.csv"),dtype={"pair":str}) for m in MODELS]
    out=[]
    for (panel,m,amb),bl in pd.concat(frames).groupby(["panel","model","amb"]):
        g=bl.groupby(["arm","pair"]).mean(numeric_only=True)
        raw=g.loc["untouched"]
        families=bl.drop_duplicates("pair").set_index("pair").loc[raw.index,"family"].to_numpy()
        boot=draws(families)
        for arm in ("untouched","target_positive","target_negative","target_gated"):
            vals=g.loc[arm].loc[raw.index]
            for metric in ("correct","p_clarify","clarify"):
                delta,lo,hi=estimate((vals[metric]-raw[metric]).to_numpy(),boot)
                out.append(dict(panel=panel,model=m,amb=amb,n=len(raw),arm=arm,metric=metric,
                        value=vals[metric].mean(),baseline=raw[metric].mean(),delta=delta,lo=lo,hi=hi))
    result=pd.DataFrame(out)
    result.to_csv(root/"actuator-summary.csv",index=False)
    print(result.query("arm=='target_gated' and metric=='correct'").round(4).to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=[*MODELS,"summary"])
    p.add_argument("--out",type=Path,default=Path.cwd())
    a=p.parse_args()
    summarize(a.out) if a.step=="summary" else run(a.step,a.out)
