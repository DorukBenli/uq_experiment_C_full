"""Paired first-token analyses; three code rotations share a question pair."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PANELS={"synthetic":"scores","frequency_control":"equal","AmbigNQ":"natural"}

def draws(families):
    rng=np.random.default_rng(6153)
    groups=[np.flatnonzero(families==f) for f in sorted(set(families))]
    return np.column_stack([rng.choice(ids,(2000,len(ids)),replace=True) for ids in groups])

def estimate(values,boot):
    lo,hi=np.quantile(values[boot].mean(1),[.025,.975])
    return [values.mean(),lo,hi]

def auc_pairs(pos,neg):
    n=pos.shape[-1]
    ranks=rankdata(np.concatenate([pos,neg],axis=-1),axis=-1)
    return (ranks[...,:n].sum(-1)-n*(n+1)/2)/(n*n)

def summarize(root):
    summaries, detectors, rates, examples, free_stats = [],[],[],[],[]
    for model in ("qwen","llama"):
        free=pd.read_json(root/(model+"-free.jsonl"),lines=True,convert_dates=False)
        for (arm,amb),block in free.groupby(["arm","amb"]):
            free_stats.append(dict(model=model,arm=arm,amb=amb,n=len(block),
                questions_with_mark=int(block.question_mark.sum()),clear_with_gold=None if amb else int(block.mentions_clear_gold.sum())))
        wide=free.pivot(index=["pair","amb"],columns="arm",values="text").reset_index()
        for amb in (0,1):
            subset=wide[wide.amb==amb].sort_values("pair")
            changed=subset[subset.untouched!=subset.gated]
            row=(changed if len(changed) else subset).iloc[0]
            src=free[(free.pair==row.pair)&(free.amb==amb)].iloc[0]
            examples.append(dict(model=model,pair=row.pair,amb=amb,context=src.context,question=src.question,
                baseline=row.untouched,gated=row.gated,changed_count=len(changed),n=len(subset)))
        for panel,file in PANELS.items():
            d=pd.read_csv(root/(model+"-"+file+".csv"),dtype={"pair":str})
            d["clarify"]=d.choice==d.target
            d["off_format"]=d.choice=="other"
            keys=["pair","rotation","amb"]
            raw=d[d.arm=="untouched"].set_index(keys).sort_index()
            assert len(d)==len(raw)*7 and not d.duplicated(keys+["arm"]).any()
            assert raw.groupby(level=["pair","amb"]).size().eq(3).all()
            assert raw.groupby(level="pair").size().eq(6).all()
            sham=d[d.arm=="zero"].set_index(keys).sort_index()
            assert (sham.choice==raw.choice).all() and np.array_equal(sham.p_gold,raw.p_gold)
            fname={"synthetic":"prompts","frequency_control":"equal-prompts","AmbigNQ":"natural-prompts"}[panel]
            prompts=pd.read_json(root/(fname+".jsonl"),lines=True,dtype={"pair":str},convert_dates=False)
            if panel=="synthetic":
                prompts=prompts[prompts.split=="test"]
            words=prompts.assign(negative_words=-prompts.question.str.split().str.len()).set_index(keys).negative_words
            first=raw.join(words)
            assert first.negative_words.notna().all()
            ids=sorted(first.index.get_level_values("pair").unique())
            family=first.reset_index().drop_duplicates("pair").set_index("pair").loc[ids,"family"].to_numpy()
            bootstrap=draws(family)
            for feature in ("projection","p_clarify","entropy","negative_words"):
                v=first.groupby(["pair","amb"])[feature].mean().unstack().loc[ids]
                pos,neg=v[1].to_numpy(),v[0].to_numpy()
                lo,hi=np.quantile(auc_pairs(pos[bootstrap],neg[bootstrap]),[.025,.975])
                detectors.append(dict(panel=panel,model=model,feature=feature,auc=auc_pairs(pos,neg),lo=lo,hi=hi))
            for (arm,amb),g in d.groupby(["arm","amb"]):
                base=raw.xs(amb,level="amb").groupby("pair").mean(numeric_only=True).loc[ids]
                v=g.groupby("pair").mean(numeric_only=True).loc[ids]
                rates.append(dict(model=model,panel=panel,arm=arm,amb=amb,n_pairs=len(ids),p_clarify=v.p_clarify.mean(),
                    correct=v.correct.mean(),greedy_clarify=v.clarify.mean(),off_format=v.off_format.mean(),
                    gate_rate=v.gate.mean(),p_gold=v.p_gold.mean(),action_mass=v.action_mass.mean()))
                for metric in ("p_clarify","correct","clarify","p_gold"):
                    point,lo,hi=estimate((v[metric]-base[metric]).to_numpy(),bootstrap)
                    summaries.append(dict(model=model,panel=panel,arm=arm,amb=amb,metric=metric,delta=point,lo=lo,hi=hi))
    for name,records in [("contrasts",summaries),("detection",detectors),("rates",rates),("free_summary",free_stats)]:
        pd.DataFrame(records).to_csv(root/(name+".csv"),index=False)
    (root/"free_examples.json").write_text(json.dumps(examples,indent=2))
    d=pd.DataFrame(summaries)
    primary=d.query("panel=='synthetic' and arm=='gated' and metric=='correct'")
    passes={m:bool(t.set_index("amb").loc[1,"lo"]>0 and t.set_index("amb").loc[0,"lo"]>-.05)
            for m,t in primary.groupby("model")}
    print("Primary decision",passes)
    print(d.query("arm=='gated' and metric in ['p_clarify','correct']").round(4).to_string(index=False))
    print(pd.DataFrame(detectors).round(3).to_string(index=False))
    print(pd.DataFrame(free_stats).to_string(index=False))
    (root/"decision.json").write_text(json.dumps(passes))
    names=[p for p in root.iterdir() if p.is_file() and p.suffix in {".py",".csv",".json",".jsonl",".npz"} and p.name!="sha256.json"]
    (root/"sha256.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(names)},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path.cwd())
    summarize(p.parse_args().out)
