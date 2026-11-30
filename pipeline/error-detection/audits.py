"""Sensitivity checks, selective policies and reference-label audits for generated answers."""
import argparse
import csv
import gzip
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from analyze import (B, FRESH_FITS, OUTCOMES, SEED, bootstrap_weights, canon, fresh_frame,
                     metrics_long, score_metrics)
from evidence_analyze import load as evidence_frame


def nonlinear_predict(src, dst, label, method):
    features = FRESH_FITS[method]
    x = src[features].astype(float)
    med = x.median().fillna(0.)
    if src[label].nunique()!=2:
        return np.full(len(dst), src[label].mean())
    classifier = HistGradientBoostingClassifier(loss="log_loss", learning_rate=.05, max_iter=100,
        max_depth=2, min_samples_leaf=24, l2_regularization=1., max_bins=64, early_stopping=False,
        random_state=SEED)
    with threadpool_limits(limits=1):
        classifier.fit(x.fillna(med), src[label].astype(int))
        return classifier.predict_proba(dst[features].astype(float).fillna(med))[:,1]


def evaluate_nonlinear(args):
    frames = [fresh_frame(p) for p in args.inputs]
    results = []
    for m in sorted({df.model.iloc[0] for df in frames}):
        by_model = [df for df in frames if df.model.iloc[0]==m]
        by_set = {df.dataset.iloc[0]:df for df in by_model}
        if len(by_model)!=2 or set(by_set)!={"nq","wq"}:
            raise ValueError(f"Supply exactly one source and target for {m}")
        src, target = by_set["nq"], by_set["wq"]
        excluded = target.loc[target.question_key.isin(src.question_key), "swap_block"]
        dst = target.loc[~target.swap_block.isin(excluded)]
        weights = bootstrap_weights(dst.swap_block, args.boot)
        for label in OUTCOMES:
            matrices = {}
            for name in ("strong", "augmented"):
                p = nonlinear_predict(src,dst,label,name)
                matrices[name] = score_metrics(dst[label].to_numpy(int), p, weights)
            matrices["augmented_minus_strong"] = matrices["augmented"] - matrices["strong"]
            for name, matrix in matrices.items():
                results.extend(dict(model=m,label=label,method=name,source_n=len(src),n=len(dst),
                    positive=int(dst[label].sum()),blocks=dst.swap_block.nunique(),**entry)
                    for entry in metrics_long(matrix))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out,index=False)


def visible(answer):
    return " ".join(unicodedata.normalize("NFKC",answer).casefold().split())


def within_auc(y,p,w):
    order=np.argsort(-p,kind="stable")
    cut=np.flatnonzero(np.r_[True,p[order][1:]!=p[order][:-1]])
    ww=w[:,order]
    pos=np.add.reduceat(ww*y[order],cut,axis=1)
    neg=np.add.reduceat(ww*(1-y[order]),cut,axis=1)
    numer=((pos.cumsum(1)-.5*pos)*neg).sum(1)
    pairs=pos.sum(1)*neg.sum(1)
    return numer,pairs


def summarize(parts):
    numer=sum(a for a,_ in parts)
    pairs=sum(b for _,b in parts)
    macro_sum=np.zeros(len(numer))
    informative=np.zeros(len(numer))
    for a,b in parts:
        macro_sum+=np.divide(a,b,out=np.zeros_like(a),where=b>0)
        informative+=b>0
    return dict(pair_weighted=np.divide(numer,pairs,out=np.full(len(numer),np.nan),where=pairs>0),
                equal_form=np.divide(macro_sum,informative,out=np.full(len(numer),np.nan),where=informative>0))


def evaluate_identical(args):
    preds=pd.read_csv(args.results/"predictions.csv.gz").query("split=='nq_to_wq' and label=='exact'")
    rows, group_rows, counts=[], [], []
    for path in args.wq:
        d=fresh_frame(path)
        if not d.dataset.eq("wq").all():
            raise ValueError("Supply held-out WebQuestions rows only.")
        model=d.model.iloc[0]
        prob=preds[preds.model==model]
        d=d[d.uid.isin(prob.uid)].reset_index(drop=True)
        y=d.exact.to_numpy(int)
        forms=d.answer.fillna("").map(visible)
        groups={}
        for form,ix in forms.groupby(forms,sort=True).indices.items():
            correct=int(y[ix].sum())
            if form and 0<correct<len(ix):
                groups[form]=ix
        pairs_by_form={k:int(y[ix].sum()*(1-y[ix]).sum()) for k,ix in groups.items()}
        largest=max(groups,key=pairs_by_form.get) if groups else None
        methods=[m for m in ["strong","augmented","strong_sae","augmented_sae"] if m in set(prob.method)]
        comparisons=[("augmented","strong"),("strong_sae","strong"),("augmented_sae","augmented"),
                     ("augmented_sae","strong_sae")]
        weights=bootstrap_weights(d.swap_block,B)
        scans={}
        for method in methods:
            pp=prob[prob.method==method].set_index("uid").loc[d.uid].p.to_numpy()
            scans[method]={form:within_auc(y[ix],pp[ix],weights[:,ix]) for form,ix in groups.items()}
        for form,ix in groups.items():
            row=dict(model=model,form=form,n=len(ix),correct=int(y[ix].sum()),errors=int((1-y[ix]).sum()),
                     pairs=pairs_by_form[form])
            for method in methods:
                a,b=scans[method][form]
                row[method]=a[0]/b[0]
            group_rows.append(row)
        for sample,subset in [("all",list(groups)),("without_largest",[k for k in groups if k!=largest])]:
            n_pairs=sum(pairs_by_form[f] for f in subset)
            meta=dict(model=model,sample=sample,all_questions=len(d),all_nonempty_forms=int(forms[forms!=""].nunique()),
                      informative_forms=len(subset),informative_rows=sum(len(groups[f]) for f in subset),
                      correct=sum(int(y[groups[f]].sum()) for f in subset),pairs=n_pairs,largest_form=largest,
                      largest_pair_share=pairs_by_form[largest]/sum(pairs_by_form.values()) if groups else np.nan)
            meta["errors"]=meta["informative_rows"]-meta["correct"]
            counts.append(meta)
            if not subset:
                continue
            evaluations={m:summarize([scans[m][f] for f in subset]) for m in methods}
            for added,base in comparisons:
                if added in methods and base in methods:
                    evaluations[added+" minus "+base]={k:evaluations[added][k]-evaluations[base][k]
                                                       for k in evaluations[added]}
            for method,estimators in evaluations.items():
                for estimand,values in estimators.items():
                    valid=values[1:][np.isfinite(values[1:])]
                    lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
                    rows.append(dict(**meta,method=method,estimand=estimand,value=values[0],lo=lo,hi=hi,
                                     valid_boot=len(valid)))
    for file,records in [("same_answer_counts",counts),("same_answer_groups",group_rows),("same_answer",rows)]:
        pd.DataFrame(records).to_csv(args.results/(file+".csv"),index=False)


def evaluate_overlap(args):
    fresh=args.mode=="fresh"
    inputs=[(fresh_frame if fresh else evidence_frame)(p) for p in args.inputs]
    predictions=pd.read_csv(args.results/"predictions.csv.gz")
    hits, summary, effects=[], [], []
    for model in sorted({d.model.iloc[0] for d in inputs}):
        ds={d.dataset.iloc[0]:d for d in inputs if d.model.iloc[0]==model}
        src=ds.pop("nq" if fresh else "sciq_train")
        vec=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),norm="l2",sublinear_tf=True)
        source=vec.fit_transform(src.question_key)
        for name,dst in ds.items():
            split="nq_to_wq" if fresh else name
            prob=predictions.query("split==@split and model==@model")
            d=dst[dst.uid.isin(prob.uid)].reset_index(drop=True)
            sim=(vec.transform(d.question_key)@source.T).toarray()
            best=sim.argmax(axis=1)
            close=sim[np.arange(len(best)),best]>=.90
            group="swap_block" if fresh else "evidence_group"
            removed=d[group].isin(d.loc[close,group])
            summary.append(dict(model=model,split=split,evaluated_n=len(d),surface_close=int(close.sum()),
                                excluded_n=int(removed.sum()),remaining_n=int((~removed).sum())))
            for i in np.flatnonzero(close):
                ref=src.iloc[best[i]]
                hits.append(dict(model=model,split=split,uid=d.iloc[i].uid,question=d.iloc[i].question,
                    src_uid=ref.uid,src_question=ref.question,cosine=sim[i,best[i]]))
            if not close.any() or removed.all():
                continue
            keep=d.loc[~removed]
            weights=bootstrap_weights(keep[group],B)
            for label in OUTCOMES:
                methods=("strong","augmented") if fresh else ("actual","actual_decoy")
                matrices=[]
                for method in methods:
                    dp=prob[(prob.label==label)&(prob.method==method)].set_index("uid").loc[keep.uid]
                    matrices.append(score_metrics(dp.y.to_numpy(),dp.p.to_numpy(),weights))
                effects.extend(dict(model=model,split=split,label=label,n=len(keep),positive=int(keep[label].sum()),
                    method=methods[1],reference=methods[0],**entry) for entry in metrics_long(matrices[1]-matrices[0]))
    pd.DataFrame(summary).to_csv(args.results/"near_overlap.csv",index=False)
    pd.DataFrame(hits,columns=["model","split","uid","question","src_uid","src_question","cosine"]).to_csv(
        args.results/"near_overlap_examples.csv",index=False)
    if effects:
        pd.DataFrame(effects).to_csv(args.results/"near_overlap_contrasts.csv",index=False)


FRESH_METHODS = ("base", "strong", "augmented", "strong_sae", "augmented_sae")
EVIDENCE_METHODS = ("unguided", "lexical", "actual", "actual_decoy")
RETRIEVED_METHODS = ("closed", "retrieved", "retrieved_strength", "mixture")
THRESHOLDS = (0.50, 0.80, 0.90)


def write_audit(predictions, groups, methods, out):
    frames = pd.read_csv(predictions)
    frames = frames[(frames.label == "exact") & frames.method.isin(methods) & (frames.split != "nq_4fold")]
    if frames.empty:
        raise ValueError(f"No destination predictions in {predictions}")
    frames = frames.merge(groups, on=["uid", "model"], validate="many_to_one")
    policies, bins = [], []
    for (model, split, method), block in frames.groupby(["model", "split", "method"]):
        p = block.p.to_numpy(dtype=float)
        y = block.y.to_numpy(dtype=int)
        weights = bootstrap_weights(block.group.to_numpy(), 2000)
        expected = 1 - p
        error = 1 - y
        ident = {"model": model, "split": split, "method": method, "n": len(y)}
        for threshold in THRESHOLDS:
            take = p >= threshold
            denom = weights[:, take].sum(axis=1)
            observed = (weights[:, take] * error[take]).sum(axis=1)
            risk = np.divide(observed, denom, out=np.full(len(denom), np.nan), where=denom>0)
            lo, hi = (np.nanpercentile(risk[1:], [2.5, 97.5]) if np.isfinite(risk[1:]).any()
                      else (np.nan, np.nan))
            policies.append(dict(**ident, threshold=threshold, accepted=int(take.sum()),
                                 errors=int(error[take].sum()), coverage=take.mean(), risk=risk[0],
                                 risk_low=lo, risk_high=hi, valid_boot=int(np.isfinite(risk[1:]).sum()),
                                 expected_risk=expected[take].mean() if take.any() else np.nan))
        idx = np.minimum((10*p).astype(int), 9)
        for j in range(10):
            take = idx == j
            if take.any():
                bins.append(dict(**ident, lower=j/10, upper=(j+1)/10, count=int(take.sum()),
                                 mean_probability=p[take].mean(), observed_fraction_correct=y[take].mean()))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(policies).to_csv(out/"thresholds.csv", index=False)
    pd.DataFrame(bins).to_csv(out/"reliability-bins.csv", index=False)


def evaluate_policy(args):
    group = "swap_block" if args.study == "fresh" else "evidence_group"
    frames = []
    for path in args.inputs:
        data = pd.read_json(path, lines=True, convert_dates=False)
        frames.append(data[["uid", "model", group]].rename(columns={group:"group"}))
    methods = {"fresh": FRESH_METHODS, "evidence": EVIDENCE_METHODS, "retrieved": RETRIEVED_METHODS}[args.study]
    write_audit(args.predictions, pd.concat(frames, ignore_index=True), methods, args.out)


REFERENCE_DRAW_SEED = "wq-reference-audit-95823"
TEXT_FIELDS = ("blind_id", "question", "answer", "aliases")


def digest(*values):
    return hashlib.sha256("\t".join((REFERENCE_DRAW_SEED, *values)).encode("utf8")).hexdigest()


def draw_references(args):
    eligible = None
    if args.eligible:
        with gzip.open(args.eligible, "rt", encoding="utf8", newline="") as file:
            eligible = {(r["model"], r["uid"]) for r in csv.DictReader(file) if r["split"] == "nq_to_wq"}
    by_model = {}
    for path in args.jsonl:
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["dataset"] != "wq" or row["exact"]:
                continue
            model = row["model"]
            if eligible is not None and (model, row["uid"]) not in eligible:
                continue
            cohort = by_model.setdefault(model, {})
            if row["uid"] in cohort:
                raise ValueError(f"Repeated {model}/{row['uid']}")
            cohort[row["uid"]] = row
    if len(by_model) != 3 or any(len(items) < 10 for items in by_model.values()):
        raise ValueError("Require three generators and ten or more WebQuestions mismatches for each.")
    blind, key = [], []
    for model, cohort in by_model.items():
        chosen = sorted(cohort, key=lambda uid: digest("selection", model, uid))[:10]
        for uid in chosen:
            row = cohort[uid]
            blind_id = digest("mask", model, uid)[:10]
            blind.append(dict(blind_id=blind_id, question=row["question"], answer=row["answer"],
                              aliases=json.dumps(row["aliases"], ensure_ascii=False)))
            key.append(dict(blind_id=blind_id, model=model, uid=uid))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, fields, records in [("blinded.tsv", TEXT_FIELDS, blind), ("key.tsv", ("blind_id","model","uid"), key)]:
        with (args.output/name).open("w", encoding="utf8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(sorted(records, key=lambda r: r["blind_id"]))


def reference_counts(paths, predictions, output):
    records = []
    for path in paths:
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["dataset"] == "wq":
                count = len({normalized for s in row["aliases"] if (normalized := canon(s,articles=True))})
                records.append(dict(model=row["model"],uid=row["uid"],references=count))
    ref = pd.DataFrame(records)
    if ref.duplicated(["model","uid"]).any() or not (ref.references >= 1).all():
        raise ValueError("Expected unique questions per model and at least one normalized reference.")
    scores = pd.read_csv(predictions)
    target = scores[(scores.split=="nq_to_wq") & (scores.label=="exact") & scores.method.isin(["strong","augmented"])]
    target = target.pivot(index=["model","uid","y"], columns="method", values="p").reset_index()
    frame = target.merge(ref, validate="one_to_one", on=["model","uid"],how="left")
    if frame.empty or frame[["strong","augmented","references"]].isna().any().any():
        raise ValueError("Missing held-out questions or scores.")
    output_rows = []
    for model, rows in frame.groupby("model"):
        for name, subset in [("all", rows), ("one",rows[rows.references==1]), ("multiple", rows[rows.references>1])]:
            auc = {method: roc_auc_score(subset.y,subset[method]) if subset.y.nunique()==2 else float("nan")
                   for method in ["strong","augmented"]}
            output_rows.append(dict(model=model,reference_count=name,questions=len(subset),
                                    strict_positive=int(subset.y.sum()),**auc,delta=auc["augmented"]-auc["strong"]))
    pd.DataFrame(output_rows).to_csv(output,index=False)


def analyze_references(args):
    reference_counts(args.jsonl,args.predictions,args.out)


def main():
    root_parser = argparse.ArgumentParser(description=__doc__)
    commands = root_parser.add_subparsers(dest="command", required=True)
    parser = commands.add_parser("nonlinear", help='Frozen shallow boosting sensitivity on the same NQ-to-WebQuestions cohorts')
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--boot", type=int, default=B)
    parser.set_defaults(handler=evaluate_nonlinear)

    parser = commands.add_parser("identical", help='Conditional ranking on different held-out questions eliciting the same normalized response')
    parser.add_argument("wq",type=Path,nargs="+")
    parser.add_argument("--results",type=Path,required=True)
    parser.set_defaults(handler=evaluate_identical)

    parser = commands.add_parser("overlap", help='Sensitivity to near-duplicate source questions using a label-blind frozen surface-similarity rule')
    parser.add_argument("mode",choices=["fresh","evidence"])
    parser.add_argument("inputs",type=Path,nargs="+")
    parser.add_argument("--results",type=Path,required=True)
    parser.set_defaults(handler=evaluate_overlap)

    parser = commands.add_parser("policy", help='Evaluate fixed acceptance thresholds without tuning on the destination')
    parser.add_argument("study", choices=["fresh", "evidence", "retrieved"])
    parser.add_argument("predictions", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(handler=evaluate_policy)

    parser = commands.add_parser("draw", help='Draw ten strict WebQuestions mismatches per generator, hiding its identity and scores')
    parser.add_argument("jsonl", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eligible", type=Path, help="Held-out predictions CSV.gz, using only split, model and UID")
    parser.set_defaults(handler=draw_references)

    p = commands.add_parser("references", help='Summarize held-out WebQuestions strict-match AUROC by the number of distinct reference strings')
    p.add_argument("jsonl",nargs="+",type=Path)
    p.add_argument("--predictions",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.set_defaults(handler=analyze_references)
    args = root_parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    main()
