"""Independent paired audit of the frozen middle-layer score against entropy and Qwen.

python interaction_checks.py RAW_DIRECTORY
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


METRICS = ("original_mid", "first_entropy")
MODELS = ("llama", "qwen")
PAIRS = (("llama.original_mid", "qwen.original_mid"),
         ("llama.original_mid", "llama.first_entropy"),
         ("qwen.original_mid", "qwen.first_entropy"))


def score(s, y):
    # Matrix axes are user group and requested property (property 0, property 1).
    delta = s[:, 0] - s[:, 1]
    contrast = delta[y[:, 0]].mean() - delta[~y[:, 0]].mean()
    return contrast


def direction(s, y):
    delta = s[:, 0] - s[:, 1]
    x = np.where(y[:, 0], delta, -delta)
    eps = max(1., np.abs(s).max()) * 1e-12
    return float(np.mean((x > eps) + .5 * (np.abs(x) <= eps)))


def load_model(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["dataset"] == "balanced":
            table = groups[(r["domain"], r["scene_id"])]
            index = (r["group"], r["prop"])
            assert index not in table
            table[index] = r
    out = {m:{"worlds":[], "positive":[], "cases":{}} for m in METRICS}
    for measure,v in out.items():
        values, refs, directions = defaultdict(list), [], defaultdict(list)
        for key, t in sorted(groups.items()):
            idx = [[(g,0),(g,1)] for g in sorted({g for g,k in t})]
            matrix = lambda field: np.array([[t[i][field] for i in both] for both in idx])
            y = matrix("different").astype(bool)
            assert np.all(y.sum(1)==1) and sorted(y.sum(0))==[2,len(y)-2]
            raw = matrix(measure)
            methods={"raw":raw,"centered":raw-raw.mean(axis=0)}
            if "neutral_"+measure in next(iter(t.values())): methods["neutral"]=matrix("neutral_"+measure)
            d = score(raw,y)
            v["worlds"].append(d)
            eps = max(1.,np.abs(raw).max())*1e-12
            v["positive"].append(1. if d>eps else .5 if abs(d)<=eps else 0.)
            for name,s in methods.items():
                directions[name].append(direction(s,y))
                values[name].extend(s.ravel())
                assert abs(score(s,y)-d) < 1e-8
            refs.extend(y.ravel())
        for name,scores in values.items():
            v["cases"][name]={"direction":float(np.mean(directions[name])),
                              "auc":float(roc_auc_score(refs,scores))}
        for field in ("worlds","positive"): v[field]=np.array(v[field])
    return sorted(groups),out


def bootstrap(keys, rng, draws):
    weights=np.zeros((draws,len(keys)))
    domain=np.array([k[0] for k in keys])
    for d in sorted(set(domain)):
        xx=np.flatnonzero(domain==d)
        weights[:,xx]=rng.multinomial(len(xx),[1/len(xx)]*len(xx),draws)
    return weights / len(keys)


def example(rows):
    chosen = [r for r in rows if r["dataset"]=="balanced"]
    # First recorded world. Show all groups and both actual unforced responses.
    name = chosen[0]["scene_id"]
    by_group = defaultdict(list)
    valid = [r for r in chosen if r["scene_id"] == name]
    for r in valid:
        by_group[r["messages"][-1]["content"]].append({
            "request":r["messages"][1]["content"].splitlines()[-1],
            "values_after_each_reply":r["answers"], "needs_clarification":r["different"],
            "hidden_score":r["original_mid"],"natural_response":r["natural_response"]})
    return {"scene":name,"possible_replies":valid[0]["clarifier_replies"],"groups":dict(by_group)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("--draws",type=int,default=20000)
    args=p.parse_args()
    rng=np.random.default_rng(519197)
    results={}
    all_gaps=[]
    for study in ("tables","six"):
        metrics={}
        cases={}
        keys=None
        for model in MODELS:
            rows=json.loads((args.raw/f"{model}-{study}.json").read_text())
            ids,meta=load_model(rows)
            if keys is not None: assert keys==ids
            keys=ids
            for m,v in meta.items():
                name=model+"."+m
                metrics[name]=v
                cases[name]=v["cases"]
            if study=="tables" and model=="llama": sample=example(rows)
        families={}
        for d in sorted({k[0] for k in keys}|{"ALL"}):
            sel=np.array([d=="ALL" or k[0]==d for k in keys])
            families[d]={"n":int(sel.sum())}
            for name,v in metrics.items():
                pos=v["positive"][sel]
                families[d][name]={"positive":int(np.sum(pos==1)),"ties":int(np.sum(pos==.5)),
                    "mean_interaction_score_units":float(np.mean(v["worlds"][sel]))}
        w=bootstrap(keys,rng,args.draws)
        pairs={}
        for a,b in PAIRS:
            x=metrics[a]["positive"]-metrics[b]["positive"]
            d=x.mean()
            reps=w@x
            boot_lo,boot_hi=np.quantile(reps,[.025,.975])
            key=a+" minus "+b
            pairs[key]={"difference":float(d),"paired_ci":[float(np.round(boot_lo,12)),float(np.round(boot_hi,12))],
                        "a_positive_b_nonpositive":int(np.sum(x==1)),
                        "b_positive_a_nonpositive":int(np.sum(x==-1))}
            all_gaps.append((pairs[key],reps))
        results[study]={"families":families,"paired_gaps":pairs,"case_metrics":cases}
    # Shared bootstrap resamples across methods and models within a study.
    # Independent resamples across the two disjoint study domains.
    sigmas=np.array([reps.std(ddof=1) for _,reps in all_gaps])
    assert np.all(sigmas>0)
    z=np.stack([(reps-v["difference"])/sd for (v,reps),sd in zip(all_gaps,sigmas)])
    critical=float(np.quantile(np.max(np.abs(z),axis=0),.95))
    for (v,_),sd in zip(all_gaps,sigmas):
        half=critical*sd
        v["simultaneous_95_across_six_gaps"]=[max(-1.,float(v["difference"]-half)),
                                              min(1.,float(v["difference"]+half))]
    out={"draws":args.draws,"seed":519197,"max_standardized_deviation_critical_value":critical,
         "scope":"Fixed models, domain-stratified world bootstrap. Paired intervals condition on observed domains. Max-standardized-deviation bands jointly cover six named positive-world-fraction contrasts approximately, conditional on this selected analysis.",
         "results":results,"first_observed_llama_world":sample}
    (args.raw/"interaction-checks.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps({s:r["paired_gaps"] for s,r in results.items()},indent=2))


if __name__=="__main__":
    main()
