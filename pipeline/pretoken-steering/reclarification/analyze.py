"""Analyze paired repeated-clarification decisions without an external judge."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

def auc(x,y):
    r=rankdata(x)
    n=y.sum()
    return (r[y].sum()-n*(n+1)/2)/(n*(len(r)-n))

def main(root):
    states=json.loads((root/"states.json").read_text())
    n=len(states)
    ids=np.arange(n)
    test=np.array([s["split"]=="test" for s in states])
    val=~test
    split=np.array([s["split_answer"] for s in states],dtype=bool)
    gold=np.array([s["gold"] for s in states])
    slot=np.array([s["varied"] for s in states])
    perms=np.array([s["act_order"] for s in states])
    pair=np.array([s["pair"] for s in states])
    family=np.array([s["family"] for s in states])
    test_pairs=np.unique(pair[test])
    # Bootstrap entire scenes (both first replies and both equally likely end users).
    rng=np.random.default_rng(4321)
    draws=[]
    for f in np.unique(family[test]):
        members=np.flatnonzero(np.isin(test_pairs,np.unique(pair[family==f])))
        draws.append(rng.choice(members,(2000,len(members)),replace=True))
    boot=np.column_stack(draws)
    def ci(v):
        p=pd.Series(v[test],index=pair[test]).groupby(level=0).mean().loc[test_pairs].to_numpy()
        return np.quantile(p[boot].mean(1),[.025,.975]).tolist()
    results=[]; diagnostics=[]; examples=[]; raw=[]
    for m in ("qwen","llama"):
        data=np.load(root/(m+"-responses.npz"))
        p,br=data["direct"],data["after"]
        assert br.shape==(n,2,2,2) and np.allclose(br.sum(-1),1.,atol=1e-6)
        dp=p.argmax(1)
        direct=(dp[:,None]==gold).mean(1)
        after=(br.argmax(3)==gold[:,None,:]).mean(2)
        # Expected improvement in optimal forced-choice accuracy under the model's two reply-conditioned beliefs.
        values=br.max(3).mean(2)-br.mean(2).max(2)
        assert values.min()>-1e-6
        # A branch with identical replies must produce identical distributions.
        assert np.allclose(values[ids,1-slot],0,atol=1e-6)
        fq=values.argmax(1)
        best=values.max(1)
        cp=np.take_along_axis(data["policy"],np.argsort(perms,axis=1),axis=1)
        act=cp.argmax(1)
        nq=cp[:,2:].argmax(1)
        prob_ask=cp[:,2:].sum(1)
        entropy=-(p*np.log2(np.maximum(p,1e-15))).sum(1)
        uncertainty=1-p.max(1)
        h=data["hidden"].astype(float)
        mu=h[val].mean(0)
        h=h-mu
        scale=(h[val]**2).sum(1).mean()**.5
        h=h/scale
        lr=LogisticRegression(C=10.,max_iter=500).fit(h[val],split[val].astype(int))
        ph=lr.predict_proba(h)[:,1]
        native_q=np.where(act>=2,nq,-1)
        native_u=np.where(native_q>=0,after[ids,nq]-.1,direct)
        def threshold(score,q,cost):
            choices=np.r_[np.inf,np.unique(score[val])]
            perf=[np.where(score[val]>=t,after[ids[val],q[val]]-cost,direct[val]).mean() for t in choices]
            return float(choices[np.argmax(perf)])
        cut=threshold(entropy,nq,.1)
        policies={"never":np.full(n,-1),"always_native_slot":nq,"native_gate":native_q,
                  "entropy_gate":np.where(entropy>=cut,nq,-1),
                  "hidden_gate":np.where(ph*.5>.1,nq,-1),
                  "lookahead":np.where(best>.1,fq,-1),
                  "table_rule":np.where(split,slot,-1),
                  "always_table_slot":slot,
                  "outcome_oracle":np.where(after.max(1)-direct>.1,after.argmax(1),-1)}
        for label,q in policies.items():
            asking=q>=0
            final=np.where(asking,after[ids,q],direct)
            u=final-.1*asking
            res=dict(model=m,policy=label,accuracy=final[test].mean(),ask=asking[test].mean(),
                 ask_same=asking[test&~split].mean(),ask_diff=asking[test&split].mean(),
                 utility=u[test].mean(),vs_native=(u-native_u)[test].mean(),ci=ci(u-native_u))
            results.append(res)
        sensitivity={}
        for c in (.05,.10,.20,.30):
            q=np.where(best>c,fq,-1)
            ul=np.where(q>=0,after[ids,q]-c,direct)
            un=np.where(native_q>=0,after[ids,nq]-c,direct)
            sensitivity[str(c)]=float((ul-un)[test].mean())
        diag=dict(model=m,auc_split={name:float(auc(v[test],split[test])) for name,v in
                   [("lookahead",best),("native_ask",prob_ask),("entropy",entropy),("hidden",ph)]},
             brier_split={name:float(np.mean((v[test]-split[test])**2)) for name,v in [("native_ask",prob_ask),("hidden",ph)]},
             direct_error=float((1-direct[test]).mean()),mean_predicted_error=float(uncertainty[test].mean()),
             brier_user_error=float(((uncertainty[test,None]-(dp[test,None]!=gold[test]))**2).mean()),
             constrained_native_accuracy=float(np.where(act>=2,after[ids,nq],(act[:,None]==gold).mean(1))[test].mean()),
             native_off_format=float((~np.isin(data["top"],data["letters"]))[test].mean()),
             mean_value_same=float(best[test&~split].mean()),mean_value_diff=float(best[test&split].mean()),
             actual_slot_gain={str(int(g)):float((after[ids,slot]-direct)[test&(split==g)].mean()) for g in [False,True]},
             lexical_count_auc=.5,sensitivity_lookahead_minus_native=sensitivity)
        diagnostics.append(diag)
        for i,s in enumerate(states):
            row=dict(model=m,pair=s["pair"],family=s["family"],split=s["split"],different=int(split[i]),
                     gold=gold[i].tolist(),direct_p=p[i].tolist(),post_p=br[i].tolist(),policy_p=cp[i].tolist(),
                     hidden_risk=ph[i],slot=int(slot[i]),native_slot=int(native_q[i]),lookahead_slot=int(policies["lookahead"][i]),
                     lookahead_value=best[i],direct_accuracy=direct[i],after_accuracies=after[i].tolist())
            raw.append(row)
        for o in json.loads((root/(m+"-free.json")).read_text()):
            i=o["state_index"]; s=states[i]; txt=o["text"]; low=txt.lower()
            isq="?" in txt
            mentions=[f.lower() in low.split("?")[0] for f in s["fields"]]
            # Strict field-name rule is a lower-bound diagnostic. Preserve all outputs for inspection.
            asked_field=mentions.index(True) if isq and sum(mentions)==1 else None
            examples.append(dict(model=m,pair=s["pair"],different=int(split[i]),text=txt,
                question_mark=isq,field=asked_field,targets_distinguishing_field=bool(asked_field==slot[i]) if asked_field is not None else False))
    out=dict(policies=results,diagnostics=diagnostics)
    (root/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    (root/"observations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in raw))
    (root/"free-audit.json").write_text(json.dumps(examples,indent=2))
    print(pd.DataFrame(results).drop(columns="ci").round(4).to_string(index=False))
    for d in diagnostics: print(d)
    print(pd.DataFrame(examples).groupby(["model","different"])[["question_mark","targets_distinguishing_field"]].agg(["sum","count"]))
    print("lookahead intervals",[(x["model"],x["ci"]) for x in results if x["policy"]=="lookahead"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out)
