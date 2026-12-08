"""Article-cluster bootstrap of controlled source edits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def weighted_auc(y,p,w):
    order=np.argsort(p,kind="stable")
    starts=np.flatnonzero(np.r_[True,np.diff(p[order])!=0])
    pos=np.add.reduceat((w*y)[:,order],starts,axis=1)
    neg=np.add.reduceat((w*(1-y))[:,order],starts,axis=1)
    return (pos*(neg.cumsum(axis=1)-0.5*neg)).sum(axis=1)/(pos.sum(axis=1)*neg.sum(axis=1))


def estimates(d,prob,label,policy,stratum):
    wide=d.pivot(index="uid",columns="condition",values=prob).reindex(columns=["C0","C1","C2","C3","C4"]).dropna()
    if wide.empty:
        return []
    ref=d.drop_duplicates("uid").set_index("uid").loc[wide.index]
    y=ref[label].astype(int).to_numpy()
    if len(set(y))<2:
        return []
    groups,ix=np.unique(ref.group,return_inverse=True)
    m=len(groups)
    rng=np.random.default_rng(260612)
    weights=np.vstack([np.ones(m),rng.multinomial(m,np.full(m,1/m),size=2000)])[:,ix]
    def mean(v,mask):
        return (weights[:,mask]@v[mask])/weights[:,mask].sum(axis=1)
    all_rows=np.ones(len(y),dtype=bool)
    stats={}
    with np.errstate(invalid="ignore",divide="ignore"):
        for k in wide:
            p=wide[k].to_numpy()
            for value in (0,1):
                stats[k+"_mean"+str(value)]=mean(p,y==value)
            stats[k+"_G"]=stats[k+"_mean1"]-stats[k+"_mean0"]
            stats[k+"_AUROC"]=weighted_auc(y,p,weights)
            stats[k+"_Brier"]=mean((p-y)**2,all_rows)
        for v in ("0","1"):
            stats["H1_Y"+v]=stats["C2_mean"+v]-stats["C3_mean"+v]
            stats["H3_Y"+v]=stats["C1_mean"+v]-stats["C0_mean"+v]
        stats["H2"]=stats["C2_G"]
        stats["H2_minus_half_C0"]=stats["C2_G"]-0.5*stats["C0_G"]
        stats["H3_G"]=stats["C1_G"]-stats["C0_G"]
        stats["H4"]=mean((wide.C4-wide.C0).to_numpy(),all_rows)
    result=[]
    for metric,values in stats.items():
        finite=values[1:][np.isfinite(values[1:])]
        lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan]*2
        result.append(dict(model=ref.model.iloc[0],label=label,head=policy,stratum=stratum,n=len(y),
                           correct=int(y.sum()),articles=m,metric=metric,estimate=values[0],
                           lo=lo,hi=hi,valid_draws=len(finite)))
    return result


def analyze(out):
    frame=pd.concat([pd.read_csv(out/f"{model}-scores.csv") for model in ("qwen","llama")],ignore_index=True)
    assert not frame.duplicated(["model","uid","condition"]).any()
    frame.to_csv(out/"scores.csv",index=False)
    all_edits=pd.read_json(out/"edits.jsonl",lines=True,convert_dates=False)
    attempts=all_edits[all_edits.condition=="C0"]
    complete=frame.groupby(["model","uid"]).size().eq(5).groupby(level=0).sum()
    counts=all_edits.groupby(["model","condition"]).valid.agg(["sum","count"])
    failures=all_edits.explode("reasons").groupby(["model","condition","reasons"]).size()
    failures.rename("n").to_csv(out/"exclusions.csv")
    summary=[]
    for model,d in frame.groupby("model"):
        for label in ("exact","containment"):
            med=d.drop_duplicates("uid")["closed_"+label].median()
            for head in ("intact_strength","intact_strength_fixed","mixed_strength","mixed_strength_fixed"):
                for name,sub in [("all",d),("low",d[d["closed_"+label]<med]),("high",d[d["closed_"+label]>=med])]:
                    summary.extend(estimates(sub,head+"_"+label,label,head,name))
    results=pd.DataFrame(summary,columns=["model","label","head","stratum","n","correct","articles","metric","estimate","lo","hi","valid_draws"])
    results.to_csv(out/"summary.csv",index=False)
    primary=results.query("label=='exact' and head=='intact_strength' and stratum=='all'")
    table=primary[primary.metric.isin(["C0_G","H1_Y1","H1_Y0","H2","H2_minus_half_C0","H3_Y1","H3_Y0","H3_G","H4"])]
    conclusion=[]
    for model in ("qwen","llama"):
        s=table[table.model==model].set_index("metric")
        if s.empty:
            conclusion.append("inconclusive")
            continue
        h4=s.loc["H4"]
        passed=(s.loc["H1_Y0","lo"]>0 and s.loc["H1_Y1","lo"]>0 and s.loc["C0_G","estimate"]>0
                and s.loc["H2_minus_half_C0","estimate"]<0 and h4.lo<=0<=h4.hi)
        conclusion.append("met" if passed else ("control failed" if not h4.lo<=0<=h4.hi else "not met"))
    msg="; ".join(f"{model}: {decision}" for model,decision in zip(("Qwen","Llama"),conclusion))
    mismatch=attempts[~attempts.exact & attempts.containment].groupby("model").size()
    report=["# Q26. Does a frozen verifier follow an edited passage?","",
       "The same closed-book answers were scored against five versions of their designated SQuAD excerpts. Logistic coefficients were frozen. The primary estimate uses exact-match grades, recomputed signed retrieval margins and questions with five mechanically valid conditions.","",
       f"Decision against the prespecified two-checkpoint rule: {msg}.","",
       "## Cohort and primary estimates","",f"Complete five-condition questions per checkpoint: {complete.to_dict()}.",
       f"Exact mismatches passing containment among the original 512 per checkpoint: {mismatch.to_dict()}.","",
       table.round(4).to_markdown(index=False) if len(table) else "The primary contrasts could not be estimated.","",
       "H1 is support minus contradiction within each grade. H2 is the correctness gap under support. H3 is sentence deletion minus original. H4 is the unrelated entity edit minus original. Intervals use 2,000 whole-article resamples of the retained cohort. The valid-draw column records replicates with defined metrics.","",
       "## Valid edit counts","",counts.to_markdown(),"",
       "## Interpretation","",
       "The gap between answer classes is observational. A failed exact match can be a correct paraphrase. Edited passages can retain implicit evidence, and replacing a span may produce awkward text. Conditioning on a valid same-type control selects particular questions, answer types and articles. Confidence strata describe this selected sample. An interval spanning zero for the control is compatible with multiple effect sizes. See the independent API audit for a diagnostic of intended relations and fluency."]
    (out/"report.md").write_text("\n".join(report)+"\n",encoding="utf8")
    print(msg)
    print(table[["model","n","correct","articles","metric","estimate","lo","hi","valid_draws"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    analyze(parser.parse_args().out)
