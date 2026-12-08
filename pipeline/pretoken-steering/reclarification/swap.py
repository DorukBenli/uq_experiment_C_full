"""Test the frozen hidden-state readout after answer-slot swaps that preserve the bag of words."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from run import Reader,answer_prompt

def rewrite(s,swap,paraphrase):
    lines=s["history"].splitlines()
    rows=[r.split(", ") for r in lines[1:5]]
    by={}
    t=1+s["varied"]
    for i,r in enumerate(rows):
        by[(r[0].split("=")[1],r[t].split("=")[1])]=i
    # For each of the two groups, the inconsistent row has the minority answer.
    # Exchange it with the row of the opposite group with the same varied attribute
    # value. Group membership and every token count stay fixed.
    if swap:
        outs=[row[-1] for row in rows]
        counts=Counter(outs)
        assert sorted(counts.values())==[1,3]
        ix=outs.index(min(counts,key=counts.get))
        g,v=rows[ix][0].split("=")[1],rows[ix][t].split("=")[1]
        other=next(idx for (group,val),idx in by.items() if group!=g and val==v)
        rows[ix][-1],rows[other][-1]=rows[other][-1],rows[ix][-1]
    records="\n".join(", ".join(r) for r in rows)
    if not paraphrase:
        return "\n".join([lines[0],records,*lines[5:]])
    group=lines[-2].removeprefix("Assistant: Which ").removesuffix("?")
    selected=lines[-1].removeprefix("User: ").removesuffix(".")
    target=rows[0][-1].split("=")[0]
    return (f"Available entries:\n{records}\nCustomer: Please look up the {target} for my {s['family']}.\n"
            f"Agent: Can you specify the {group}?\nCustomer: My {group} is {selected}.")

@torch.inference_mode()
def main(m,root):
    states=json.loads((root/"states.json").read_text())
    data=np.load(root/(m+"-responses.npz"))
    val=np.array([s["split"]=="cal" for s in states])
    h=data["hidden"].astype(float); mu=h[val].mean(0); scale=((h[val]-mu)**2).sum(1).mean()**.5
    y=np.array([s["split_answer"] for s in states])
    lr=LogisticRegression(C=10,max_iter=500).fit((h[val]-mu)/scale,y[val])
    reader=Reader(m)
    rows=[]
    for phr in [False,True]:
        for swap in [False,True]:
            batch=[rewrite(s,swap,phr) for s in states if s["split"]=="test"]
            base=[rewrite(s,False,phr) for s in states if s["split"]=="test"]
            assert all(Counter(x.replace(",","").split())==Counter(b.replace(",","").split()) for x,b in zip(batch,base))
            if not phr and not swap:
                feat=h[~val]
            else:
                prompts=[answer_prompt(x,s["answers"]) for x,s in zip(batch,[s for s in states if s["split"]=="test"])]
                _,feat,_=reader.score(prompts,2,True)
            scores=lr.predict_proba((feat.astype(float)-mu)/scale)[:,1]
            for s,scr in zip([s for s in states if s["split"]=="test"],scores):
                rows.append(dict(model=m,pair=s["pair"],family=s["family"],history=s["history"],style="paraphrase" if phr else "original",
                                 swapped=int(swap),gold=s["split_answer"]^int(swap),score=scr))
    (root/(m+"-swap.json")).write_text(json.dumps(rows))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.model,a.out)
