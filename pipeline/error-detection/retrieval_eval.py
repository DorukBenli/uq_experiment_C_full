"""Index the evidence library, score uncached retrieved passages, and calibrate confidence."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import evidence_qa as evidence
import runner
from analyze import bootstrap_weights


COMPONENTS = ("mean_lp", "sum_lp", "verify", "contains", "overlap")


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def rank_library(questions, passages):
    if len(passages) < 2:
        raise ValueError("A second-best passage is required.")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, norm="l2")
    documents = vectorizer.fit_transform(passages)
    cosines = (vectorizer.transform(questions) @ documents.T).toarray()
    ranks = np.argsort(-cosines, axis=1, kind="stable")
    return cosines, ranks


def index_cohort(rows):
    matrix, ranks = rank_library([r["question"] for r in rows], [r["_passage"] for r in rows])
    # The passage/question correspondence is consulted only after ranks are frozen.
    evidence.distractors(rows)
    manifest, extra = [], []
    for i,r in enumerate(rows):
        j, second = ranks[i, :2]
        doc = rows[j]
        score = float(matrix[i,j])
        source = "real" if j==i else ("decoy" if r["decoy_uid"]==doc["uid"] else "extra")
        manifest.append(dict(uid=r["uid"],question_hash=runner.sha(r["question"].encode()),group=r["evidence_group"],
            retrieved_uid=doc["uid"], passage_hash=doc["real_passage_hash"],
            support_hash=r["real_passage_hash"], decoy_hash=r["decoy_passage_hash"],
            cosine=score, margin=score-float(matrix[i,second]), tied=int((matrix[i]==score).sum()),
            gold_rank=int(np.flatnonzero(ranks[i]==i)[0]+1), same_group=r["evidence_group"]==doc["evidence_group"],
            source=source))
        if source=="extra":
            extra.append(dict(uid=r["uid"],question=r["question"],passage_hash=doc["real_passage_hash"],
                              passage=doc["_passage"]))
    return manifest,extra


def index(args):
    import pyarrow.parquet as pq
    datasets = {name:pq.read_table(getattr(args,name)).to_pylist() for name in evidence.SETS}
    summaries=[]
    for name,data in datasets.items():
        rows=evidence.select(data,name,512,datasets["sciq_test"] if name=="sciq_train" else ())
        manifest,extra=index_cohort(rows)
        write_jsonl(args.out/(name+".index.jsonl"),manifest)
        if extra:
            write_jsonl(args.out/(name+".requests.jsonl"),extra)
        m=pd.DataFrame(manifest)
        summaries.append(dict(dataset=name,n=len(m),hit1=int((m.gold_rank==1).sum()),
            hit5=int((m.gold_rank<=5).sum()),mrr=(1/m.gold_rank).mean(),
            same_group=int(m.same_group.sum()),top_ties=int((m.tied>1).sum()),
            unique_retrieved=m.passage_hash.nunique(),cosine_mean=m.cosine.mean(),
            margin_mean=m.margin.mean(),uncached=len(extra)))
    pd.DataFrame(summaries).to_csv(args.out/"retrieval.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


def audit(args):
    from analyze import apply_detector,bootstrap_weights,fit_detector,metrics_long,score_metrics
    def load(split):
        frame=pd.DataFrame(read_jsonl(args.index/(split+".index.jsonl")))
        frame["hit"]=frame.gold_rank==1
        return frame
    source=load("sciq_train")
    specs={"constant":[],"cosine":["cosine"],"cosine_margin":["cosine","margin"]}
    fitted={k:fit_detector(source,"hit",v) for k,v in specs.items()}
    metrics,comparisons,rows=[],[],[]
    for split in ("sciq_test","squad_val"):
        frame=load(split)
        y=frame.hit.to_numpy(int)
        key=dict(dataset=split,n=len(y),groups=frame.group.nunique(),hit=y.mean())
        weights=bootstrap_weights(frame.group,args.boot)
        estimates={}
        for method,params in fitted.items():
            p=apply_detector(frame,params)
            estimates[method]=score_metrics(y,p,weights)
            metrics.extend(dict(**key,method=method,mean_pred=float(p.mean()),**v)
                           for v in metrics_long(estimates[method]))
            rows.extend(dict(dataset=split,uid=uid,method=method,y=int(yy),prob=pp)
                        for uid,yy,pp in zip(frame.uid,y,p))
        for new,old in (("cosine","constant"),("cosine_margin","cosine"),("cosine_margin","constant")):
            comparisons.extend(dict(**key,method=new,reference=old,**v)
                               for v in metrics_long(estimates[new]-estimates[old]))
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in (("metrics.csv",metrics),("comparisons.csv",comparisons),("predictions.csv.gz",rows)):
        pd.DataFrame(data).to_csv(args.out/name,index=False)
    (args.out/"coefficients.json").write_text(json.dumps(fitted,indent=2),encoding="utf8")


def score_items(inputs, model, tok, batch, *, include_label_orders=False):
    import torch
    # Reuse exactly the original tokenization and verification prompts. The "real" key
    # is only an adapter for the earlier scorer's passage slot. No references enter it.
    work = [dict(question=r["question"],answer=r["answer"],_passage=r["passage"],
                 _decoy="",aliases=[],real_contains=False,real_overlap=0.) for r in inputs]
    tasks = [t for t in evidence.build_tasks(work,tok) if t[4].startswith("real_")]
    with torch.inference_mode():
        for off in range(0,len(tasks),batch):
            part=tasks[off:off+batch]
            ids,mask=runner.pad_right([t[0] for t in part],tok,model.device)
            h=model.base_model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
            where=[(b,p) for b,(s,n,*_) in enumerate(part) for p in range(n-1,len(s))]
            b_ix,p_ix=zip(*where)
            lp=model.get_output_embeddings()(h[list(b_ix),list(p_ix)]).float().log_softmax(-1)
            cursor=0
            for s,n,targets,i,key,kind,sign in part:
                if kind=="paired_choice":
                    value=(lp[cursor,targets[0]]-lp[cursor,targets[1]]).item()
                else:
                    times=torch.arange(len(targets),device=model.device)+cursor
                    value=sign*lp[times,targets].sum().item()
                if kind=="content":
                    work[i][key]=value
                    work[i]["real_mean_lp"]=value/len(targets)
                else:
                    work[i][key]=work[i].get(key,0.0)+value
                cursor+=len(s)-n+1
            assert cursor==len(lp)
    for r,w in zip(inputs,work):
        w["real_verify"]=(w["real_verify_tf"]+w["real_verify_ft"])/2
        keys = (*COMPONENTS, "verify_tf", "verify_ft") if include_label_orders else COMPONENTS
        yield dict(uid=r["uid"],model=r["model"],passage_hash=r["passage_hash"],
            answer_hash=runner.sha(r["answer"].encode()),**{k:w["real_"+k] for k in keys})


def score(args):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    if not torch.cuda.is_available() or args.batch<1 or args.out.exists():
        raise ValueError("Use CUDA, a positive batch size, and a new output file.")
    requests=read_jsonl(args.requests)
    # Only these five fields from the frozen model outputs can enter scoring.
    frozen={r["uid"]:{k:r[k] for k in ("uid","question","answer","model","dataset")}
            for r in read_jsonl(args.inputs)}
    inputs=[]
    for request in requests:
        ans=frozen[request["uid"]]
        if ans["question"]!=request["question"] or evidence.passage_key(request["passage"])!=request["passage_hash"]:
            raise ValueError("Mismatched frozen question or retrieved passage")
        inputs.append({**request,"model":ans["model"],"answer":ans["answer"]})
    names={r["model"] for r in inputs}
    if len(names)!=1:
        raise ValueError("Expected one checkpoint")
    checkpoint,rev=runner.MODELS[names.pop()]
    tok=AutoTokenizer.from_pretrained(checkpoint,revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token_id=tok.eos_token_id
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=AutoModelForCausalLM.from_pretrained(checkpoint,revision=rev,torch_dtype=dtype,device_map={"":"cuda"}).eval()
    scores=list(score_items(inputs,model,tok,args.batch))
    write_jsonl(args.out,scores)
    meta=dict(n=len(scores),model=checkpoint,revision=rev,gpu=torch.cuda.get_device_name(),batch=args.batch,
        dtype=str(dtype),input_sha256=runner.sha(args.inputs.read_bytes()),
        requests_sha256=runner.sha(args.requests.read_bytes()),sha256=runner.sha(args.out.read_bytes()),
        source_sha256=runner.sha(Path(__file__).read_bytes()),evidence_sha256=runner.sha(Path(evidence.__file__).read_bytes()))
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(json.dumps(meta),flush=True)


def attach_retrieved(path,index_dir,extra):
    from evidence_analyze import load
    frame=load(path)
    split=frame.dataset.iloc[0]
    model=frame.model.iloc[0]
    manifest=read_jsonl(index_dir/(split+".index.jsonl"))
    mapping={r["uid"]:r for r in manifest}
    if len(mapping)!=len(manifest) or set(frame.uid)!=set(mapping):
        raise ValueError(f"Input cohort mismatch for {model}/{split}")
    result=[]
    for row in frame.to_dict("records"):
        m=mapping[row["uid"]]
        if (runner.sha(row["question"].encode())!=m["question_hash"]
            or row["real_passage_hash"]!=m["support_hash"] or row["decoy_passage_hash"]!=m["decoy_hash"]):
            raise ValueError(f"Cached identity mismatch for {row['uid']}")
        if m["source"]=="extra":
            rec=extra[(model,row["uid"])]
            if rec["passage_hash"]!=m["passage_hash"] or rec["answer_hash"]!=runner.sha(row["answer"].encode()):
                raise ValueError(f"Additional GPU score not for this answer and passage: {row['uid']}")
            values={k:rec[k] for k in COMPONENTS}
        else:
            prefix=m["source"]+"_"
            if row[prefix+"passage_hash"]!=m["passage_hash"]:
                raise ValueError("Inapplicable cached score")
            values={k:row[prefix+k] for k in COMPONENTS}
        result.append({**row,**{"retrieved_"+k:v for k,v in values.items()},
            "retrieval_cosine":m["cosine"],"retrieval_margin":m["margin"],
            "support_retrieved":m["gold_rank"]==1,"retrieved_hash":m["passage_hash"]})
    d=pd.DataFrame(result)
    # A deployed closed-book flag may only inspect the no-passage replay.
    d["no_replay"]=~np.isfinite(d.none_mean_lp)
    return d


def analyze(args):
    from analyze import (OUTCOMES, bootstrap_weights, fit_detector, apply_detector,
                         score_metrics, metrics_long)
    from evidence_analyze import UNGUIDED
    extra={}
    for path in args.extras:
        for r in read_jsonl(path):
            key=(r["model"],r["uid"])
            if key in extra:
                raise ValueError(f"Duplicate additional score {key}")
            extra[key]=r
    frames={}
    for path in args.inputs:
        d=attach_retrieved(path,args.index,extra)
        key=(d.model.iloc[0],d.dataset.iloc[0])
        if key in frames:
            raise ValueError(f"Duplicate cohort {key}")
        frames[key]=d
    models=sorted({m for m,split in frames})
    metrics,comparisons,predictions,conditional,detectors=[],[],[],[],{}
    evidence_features=["ctx_"+k for k in COMPONENTS]
    cols=list(UNGUIDED)
    methods={
        "closed":("real","real",cols),
        "oracle":("real","real",cols+evidence_features),
        "oracle_naive":("real","retrieved",cols+evidence_features),
        "retrieved":("retrieved","retrieved",cols+evidence_features),
        "retrieved_strength":("retrieved","retrieved",cols+evidence_features+["retrieval_cosine","retrieval_margin"]),
    }
    contrasts=[
        ("retrieved","closed"),("retrieved_strength","retrieved"),("retrieved","oracle_naive"),
        ("oracle_naive","closed"),("retrieved","oracle"),
        ("mixture","oracle_naive"),("mixture","retrieved"),("mixture","retrieved_strength"),
    ]
    recovery_path=args.index/"support-recovery"/"coefficients.json"
    h_params=json.loads(recovery_path.read_text(encoding="utf8"))["cosine_margin"]
    if h_params["features"]!=["cosine","margin"]:
        raise ValueError("Frozen gate must be the source cosine-plus-margin detector.")
    detectors["support_recovery_gate"]=h_params
    def context_matrix(d,ctx):
        return d.rename(columns={ctx+"_"+k:"ctx_"+k for k in COMPONENTS})
    for model in models:
        source=frames[model,"sciq_train"]
        destinations=sorted(s for m,s in frames if m==model and s!="sciq_train")
        if not destinations:
            raise ValueError(f"No held-out data for {model}")
        for outcome in OUTCOMES:
            fitted={name:fit_detector(context_matrix(source,ctx),outcome,features)
                    for name,(ctx,_,features) in methods.items()}
            detectors[model+"_"+outcome]=fitted
            for split in destinations:
                target=frames[model,split]
                if (target.question_key.isin(source.question_key).any()
                        or target.real_passage_hash.isin(source.real_passage_hash).any()
                        or target.retrieved_hash.isin(source.real_passage_hash).any()):
                    raise ValueError("Training and held-out libraries overlap")
                y=target[outcome].to_numpy(int)
                weights=bootstrap_weights(target.evidence_group,args.boot)
                key=dict(model=model,split=split,label=outcome,n=len(y),positive=int(y.sum()),
                         groups=target.evidence_group.nunique())
                estimates={}
                all_p={name:apply_detector(context_matrix(target,ctx),fitted[name])
                       for name,(_,ctx,_) in methods.items()}
                scores=target.rename(columns={"retrieval_cosine":"cosine","retrieval_margin":"margin"})
                h=apply_detector(scores,h_params)
                all_p["mixture"]=h*all_p["oracle_naive"]+(1-h)*all_p["closed"]
                for name,p in all_p.items():
                    estimates[name]=score_metrics(y,p,weights)
                    metrics.extend(dict(**key,method=name,mean_pred=p.mean(),**v) for v in metrics_long(estimates[name]))
                    predictions.extend(dict(model=model,split=split,label=outcome,method=name,uid=u,y=int(yy),p=pr)
                                       for u,yy,pr in zip(target.uid,y,p))
                    for match in (True,False):
                        use=target.support_retrieved.to_numpy()==match
                        if use.any():
                            conditional.append(dict(model=model,split=split,label=outcome,method=name,hit1=match,
                                n=int(use.sum()),observed=y[use].mean(),predicted=p[use].mean(),
                                brier=np.mean((y[use]-p[use])**2)))
                for new,old in contrasts:
                    comparisons.extend(dict(**key,method=new,reference=old,**v)
                                       for v in metrics_long(estimates[new]-estimates[old]))
    args.out.mkdir(parents=True,exist_ok=True)
    for fname,rows in (("metrics.csv",metrics),("comparisons.csv",comparisons),
             ("conditional.csv",conditional),("predictions.csv.gz",predictions)):
        pd.DataFrame(rows).to_csv(args.out/fname,index=False)
    (args.out/"coefficients.json").write_text(json.dumps(detectors,indent=2),encoding="utf8")


def budget_table(predictions, groups):
    predictions = predictions[predictions.method.isin(["closed", "retrieved"])]
    wide = predictions.pivot(index=["model", "split", "label", "uid", "y"], columns="method", values="p").reset_index()
    wide = wide.merge(groups, on=["model", "uid"], validate="many_to_one", how="left")
    if wide[["closed", "retrieved", "group"]].isna().any().any():
        raise ValueError("Missing group or matched predictions")
    rows = []
    for (model, split, label), d in wide.groupby(["model", "split", "label"]):
        y = d.y.to_numpy(dtype=int)
        closed = d.closed.to_numpy()
        checked = d.retrieved.to_numpy()
        brier_closed = (closed-y)**2
        brier_checked = (checked-y)**2
        benefit = brier_closed-brier_checked
        tie = [hashlib.sha256(("verification-budget:" + uid).encode()).hexdigest() for uid in d.uid]
        order = np.lexsort((tie, np.abs(closed-0.5)))
        highest_error_order = np.lexsort((tie, closed))
        weights = bootstrap_weights(d.group, 2000)
        weights = weights / weights.sum(axis=1, keepdims=True)
        for fraction in (0.10, 0.25, 0.50):
            k = round(len(d)*fraction)
            take = np.zeros(len(d), dtype=bool)
            take[order[:k]] = True
            allocated = np.where(take, benefit, 0.)
            difference = allocated-(k/len(d))*benefit
            delta = weights @ difference
            low, high = np.quantile(delta[1:], [0.025, 0.975])
            inspect_errors = np.zeros(len(d), dtype=bool)
            inspect_errors[highest_error_order[:k]] = True
            likely_error_gain = np.where(inspect_errors, benefit, 0.)
            versus_errors = weights @ (allocated-likely_error_gain)
            e_low, e_high = np.quantile(versus_errors[1:], [0.025, 0.975])
            gain = weights @ allocated
            gl, gh = np.quantile(gain[1:], [0.025, 0.975])
            rows.append(dict(model=model, split=split, label=label, n=len(d), budget=fraction,
                             checked=k, closed_brier=brier_closed.mean(), all_brier=brier_checked.mean(),
                             targeted_brier=brier_closed.mean()-gain[0],
                             random_expected_brier=brier_closed.mean()-(k/len(d))*benefit.mean(),
                             highest_predicted_error_brier=brier_closed.mean()-likely_error_gain.mean(),
                             advantage_vs_highest_error=versus_errors[0], highest_error_low=e_low,
                             highest_error_high=e_high,
                             gain=gain[0], gain_low=gl, gain_high=gh,
                             advantage_vs_random=delta[0], advantage_low=low, advantage_high=high,
                             fraction_of_full_gain=gain[0]/benefit.mean() if benefit.mean()>0 else np.nan))
    return pd.DataFrame(rows)


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4), sharey=True)
    setups = (("sciq_test", "SciQ test"), ("squad_val", "SQuAD validation"))
    for ax, (split, title) in zip(axes, setups):
        ax.plot([0, 1], [0, 1], "--", color="#696e73", lw=1.4, label="Uniformly selected")
        for model, color, display in (("llama", "#00756f", "Llama 3.1 8B"), ("qwen", "#97531a", "Qwen 2.5 1.5B")):
            d = rows[(rows.label=="exact") & (rows.split==split) & (rows.model==model)].sort_values("budget")
            xs = [0, *d.budget, 1]
            ys = [0, *d.fraction_of_full_gain, 1]
            ax.plot(xs, ys, "-o", color=color, lw=2.1, ms=4, label=display)
            at = d[d.budget==.25].iloc[0]
            offset = 8 if model=="llama" and split=="sciq_test" else (-16 if split=="sciq_test" else 7)
            ax.annotate(f"{at.fraction_of_full_gain:.1%}", (.25, at.fraction_of_full_gain),
                        xytext=(-3,offset), ha="right", textcoords="offset points", fontsize=9, color=color,
                        bbox=dict(facecolor="white", alpha=.9, edgecolor="none", pad=.8))
        ax.set(title=title, xlabel="Answers receiving a passage check", xlim=(-.025,1.025), ylim=(-.05,1.10))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks([0,.25,.5,.75,1])
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Share of the all-checked Brier improvement")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=[0,.1,1,1])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path,dpi=170,bbox_inches="tight")
    plt.close(fig)


def evaluate_budget(a):
    groups = []
    for path in a.inputs:
        frame = pd.read_json(path, lines=True, convert_dates=False)
        groups.append(frame[["uid", "model", "evidence_group"]].rename(columns={"evidence_group": "group"}))
    result = budget_table(pd.read_csv(a.predictions), pd.concat(groups, ignore_index=True))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.out, index=False)
    if a.figure:
        plot(result, a.figure)


def main():
    root_parser = argparse.ArgumentParser(description=__doc__)
    commands = root_parser.add_subparsers(dest="command", required=True)
    idx=commands.add_parser("index")
    for name in evidence.SETS:
        idx.add_argument("--"+name.replace("_","-"),type=Path,required=True)
    idx.add_argument("--out",type=Path,required=True)
    aud=commands.add_parser("audit")
    aud.add_argument("--index",type=Path,required=True)
    aud.add_argument("--out",type=Path,required=True)
    aud.add_argument("--boot",type=int,default=2000)
    calc=commands.add_parser("score")
    calc.add_argument("--inputs",type=Path,required=True)
    calc.add_argument("--requests",type=Path,required=True)
    calc.add_argument("--out",type=Path,required=True)
    calc.add_argument("--batch",type=int,default=8)
    ev=commands.add_parser("analyze")
    ev.add_argument("--inputs",nargs="+",type=Path,required=True)
    ev.add_argument("--extras",nargs="*",type=Path,default=[])
    ev.add_argument("--index",type=Path,required=True)
    ev.add_argument("--out",type=Path,required=True)
    ev.add_argument("--boot",type=int,default=2000)
    idx.set_defaults(handler=index)
    aud.set_defaults(handler=audit)
    calc.set_defaults(handler=score)
    ev.set_defaults(handler=analyze)

    p = commands.add_parser("budget", help='Simulate a fixed budget for checking previously generated answers')
    p.add_argument("predictions", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figure", type=Path)
    p.set_defaults(handler=evaluate_budget)
    args = root_parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    main()
