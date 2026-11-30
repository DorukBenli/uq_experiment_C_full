"""Evaluate confidence about a model's own answer. Run 'archive' or 'fresh'."""
import argparse
import hashlib
import json
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


B = 2000
SEED = 734092
OUTCOMES = ("exact", "containment")
METRICS = ("auroc", "brier", "risk50", "aurc")
FLAGS = ["empty", "capped", "unclean"]
ARCH_BASE = FLAGS + ["n_tokens", "gen_mean_lp", "gen_min_lp"]
ARCH_AGREE = ["greedy_agreement", "draw_entropy"]
ARCH_FITS = {"format": FLAGS + ["n_tokens"], "sample_only": ARCH_AGREE, "base": ARCH_BASE, "agreement": ARCH_BASE + ARCH_AGREE,
             "stop": ARCH_BASE + ["stop_logodds"], "agreement_stop": ARCH_BASE + ARCH_AGREE + ["stop_logodds"]}
ARCH_DIFFS = [("base", "format"), ("agreement", "base"), ("stop", "base"), ("agreement_stop", "agreement")]
BASE = ARCH_BASE + ["gen_mean_entropy", "no_replay"]
VERIFY = BASE + ["verify"]
CONTENT = ["lift_nl_content", "lift_bar_content"]
PRINT = ["own_nl_printed", "own_bar_printed", "lift_nl_printed", "lift_bar_printed"]
LITERAL = ["own_nl_literal", "own_bar_literal", "lift_nl_literal", "lift_bar_literal"]
FRESH_FITS = {"prevalence": [], "format": FLAGS + ["n_tokens","no_replay"], "verify_only": ["verify"],
              "base": BASE, "verified": VERIFY,
              "strong": VERIFY + CONTENT, "augmented": VERIFY + CONTENT + PRINT,
              "literal": VERIFY + CONTENT + LITERAL, "base_boundary": BASE + PRINT}
FRESH_DIFFS = [("augmented", "strong"), ("literal", "strong"), ("augmented", "literal"),
               ("strong", "verified"), ("verified", "base"), ("base", "format"), ("base_boundary", "base")]


def canon(value, articles=False):
    text = str(value).casefold().translate(str.maketrans("", "", string.punctuation))
    if articles:
        text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def fold_ids(keys, nfold):
    groups = np.unique(keys)
    groups = sorted(groups, key=lambda x: hashlib.sha256(("uq-error-v1:" + str(x)).encode()).digest())
    mapping = {k: i % nfold for i, k in enumerate(groups)}
    return np.asarray([mapping[k] for k in keys])


def bootstrap_weights(blocks, n_boot):
    values, indices = np.unique(blocks, return_inverse=True)
    weights = np.random.default_rng(SEED).multinomial(len(values), np.full(len(values), 1/len(values)), size=n_boot)
    return np.vstack([np.ones(len(indices), dtype=np.int32), weights[:, indices].astype(np.int32)])


def score_metrics(y, p, weights, probability=True):
    """Expected risk under random tie ordering, analytically integrated over all k."""
    if not np.isfinite(p).all() or not len(p):
        raise ValueError("Scores must be finite for every included item.")
    order = np.argsort(-p, kind="stable")
    starts = np.flatnonzero(np.r_[True, p[order][1:] != p[order][:-1]])
    maxn = weights.sum(1).max()
    harmonic = np.r_[0.0, np.cumsum(1.0 / np.arange(1, maxn+1))]
    answers = y[order].astype(int)
    result = []
    for off in range(0, len(weights), 128):
        w = weights[off:off+128, order]
        wgroup = np.add.reduceat(w, starts, axis=1)
        positive = np.add.reduceat(w * answers, starts, axis=1)
        errors = wgroup - positive
        frac_error = np.divide(errors, wgroup, out=np.zeros_like(errors, dtype=float), where=wgroup>0)
        end = wgroup.cumsum(1)
        prior = end - wgroup
        prior_errors = errors.cumsum(1) - errors
        n = end[:, -1]
        pos = positive.sum(1)
        auc_num = ((prior - prior_errors + positive/2) * errors).sum(1)
        auc = np.divide(auc_num, pos*(n-pos), out=np.full(len(n), np.nan), where=(pos>0)&(n>pos))
        brier = (w * (answers-p[order])**2).sum(1)/n if probability else np.full(len(n), np.nan)
        k = .5*n[:, None]
        risk = (np.clip(k-prior, 0, wgroup) * frac_error).sum(1)/(0.5*n)
        aurc = (errors + (prior_errors-prior*frac_error) * (harmonic[end]-harmonic[prior])).sum(1)/n
        result.append(np.column_stack((auc, brier, risk, aurc)))
    return np.concatenate(result)


def fit_detector(train, y, features):
    target = train[y].to_numpy(dtype=int)
    if not features or len(np.unique(target)) != 2:
        return {"features": [], "constant_probability": float(np.mean(target))}
    X = train[features].astype(float)
    med = X.median().fillna(0.)
    scaler = StandardScaler().fit(X.fillna(med))
    fit = LogisticRegression(C=1., solver="lbfgs", max_iter=1000)
    fit.fit(scaler.transform(X.fillna(med)), target)
    params = dict(features=features, median=med.tolist(), mean=scaler.mean_.tolist(),
                  scale=scaler.scale_.tolist(), coef=fit.coef_[0].tolist(), intercept=float(fit.intercept_[0]))
    # Verify the portable transforms against the original sklearn objects before saving.
    expected = fit.predict_proba(scaler.transform(X.fillna(med)))[:, 1]
    np.testing.assert_allclose(apply_detector(train, params), expected, atol=1e-12, rtol=1e-12)
    return params


def apply_detector(rows, detector):
    if "constant_probability" in detector:
        return np.full(len(rows), detector["constant_probability"])
    x = rows[detector["features"]].to_numpy(dtype=float)
    x = np.where(np.isnan(x), np.asarray(detector["median"]), x)
    standardized = (x-np.asarray(detector["mean"]))/np.asarray(detector["scale"])
    return expit(standardized @ np.asarray(detector["coef"]) + detector["intercept"])


def fit_predict(train, test, y, features):
    return apply_detector(test, fit_detector(train, y, features))


def archive_frame(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for r in record["rows"]:
        g = r["greedy"]
        terms = g["content_logprobs"]
        draws = [canon(s["text"], True) for s in r["draws"]]
        assert len(draws)==4
        agree = np.mean([bool(canon(g["text"], True)) and s == canon(g["text"], True) for s in draws])
        counts = np.fromiter(Counter(draws).values(), dtype=float)/4
        prob = g["stop_prob"]
        rows.append({"question_key": canon(r["question"]), "uid": "nq:"+str(r["index"]),
                     "exact": g["exact"], "containment": g["containment"], "empty": g["empty"],
                     "capped": g["termination"]=="cap", "unclean": not g["clean_boundary"],
                     "n_tokens": g["pre_boundary_tokens"], "gen_mean_lp": np.mean(terms) if terms else np.nan,
                     "gen_min_lp": min(terms, default=np.nan), "greedy_agreement": agree,
                     "draw_entropy": -(counts*np.log(counts)).sum()/np.log(4),
                     "stop_logodds": np.log(np.clip(prob,1e-7,1-1e-7)/np.clip(1-prob,1e-7,1)) if prob is not None else np.nan})
    return record["metadata"]["model"], pd.DataFrame(rows)


def fresh_features(df):
    """Derive features from a runner row, including at inference without reference labels."""
    df = df.copy()
    df["unclean"] = ~df.clean.astype(bool)
    df["no_replay"] = ~df.replay_ok.astype(bool)
    for fmt in ("nl","bar"):
        for key, field in [("content", "mean_lp"), ("printed", "printed"), ("literal", "literal")]:
            df["lift_"+fmt+"_"+key] = df["own_"+fmt+"_"+field] - df["swap_"+fmt+"_"+field]
    return df


def fresh_frame(path):
    df = pd.read_json(path, lines=True, convert_dates=False, precise_float=True)
    if df.empty or df.uid.duplicated().any() or df.model.nunique()!=1 or df.dataset.nunique()!=1:
        raise ValueError(f"Expected single-model, single-dataset unique records in {path}")
    df["question_key"] = df.question.map(canon)
    if df.question_key.duplicated().any():
        raise ValueError("Duplicate normalized questions within cohort")
    df = fresh_features(df)
    if df.swap_block.isna().any():
        raise ValueError("Missing swap-block ID")
    partners = df.set_index("uid").swap_block
    if (df.swapped_uid.map(partners) != df.swap_block).any() or (df.uid==df.swapped_uid).any():
        raise ValueError("Unexpected counterfactual assignment")
    return df


def metrics_long(matrix):
    rows = []
    for j, key in enumerate(METRICS):
        if not np.isfinite(matrix[0, j]):
            continue
        boot = matrix[1:, j]
        lo, hi = np.nanquantile(boot, [.025, .975])
        rows.append(dict(metric=key, value=matrix[0,j], lo=lo, hi=hi, valid_boot=int(np.isfinite(boot).sum())))
    return rows


def evaluate(train, test, splits, fit_spec, diffs, model, split_name, block_col, results, n_boot):
    test = test.reset_index(drop=True)
    if not len(test) or any(not len(tr) or not len(ev) for tr, ev in splits):
        raise ValueError(f"Insufficient held-out examples or source training folds for {model}/{split_name}")
    weights = bootstrap_weights(test[block_col], n_boot)
    for label in OUTCOMES:
        y = test[label].to_numpy(dtype=int)
        meta = dict(model=model, split=split_name, label=label, n=len(y), positive=int(y.sum()),
                    errors=int(len(y)-y.sum()), blocks=int(test[block_col].nunique()), source_n=len(train),
                    source_positive=int(train[label].sum()), fit_n_min=min(len(tr) for tr, _ in splits),
                    fit_n_max=max(len(tr) for tr, _ in splits), accepted_mass_50=len(y)/2)
        estimates = {}
        for name, features in fit_spec.items():
            p = np.full(len(test), np.nan)
            for tr, ev in splits:
                p[ev] = fit_predict(train.iloc[tr], test.iloc[ev], label, features)
            matrix = score_metrics(y, p, weights)
            estimates[name] = matrix
            results["metrics"].extend(dict(**meta, method=name, predicted_mean=p.mean(), **item)
                                      for item in metrics_long(matrix))
            results["predictions"].extend(dict(model=model,split=split_name,label=label,method=name,uid=uid,
                                             y=int(yy),p=pp) for uid,yy,pp in zip(test.uid,y,p))
        for new, base in diffs:
            results["contrasts"].extend(dict(**meta, method=new, reference=base, **item)
                                        for item in metrics_long(estimates[new]-estimates[base]))
        if "own_bar_literal" in test:
            for name in ["verify", "gen_mean_lp", "own_nl_literal", "own_nl_printed",
                         "own_bar_literal", "own_bar_start", "own_bar_printed", "lift_bar_printed"]:
                p = test[name].to_numpy(dtype=float)
                mask = np.isfinite(p)
                if not mask.any():
                    continue
                raw_weights = bootstrap_weights(test.loc[mask,block_col], n_boot)
                matrix = score_metrics(y[mask], p[mask], raw_weights, probability=False)
                results["raw"].extend(dict(model=model,split=split_name,label=label,method=name,all_n=len(y),
                                           n=int(mask.sum()),positive=int(y[mask].sum()),**item) for item in metrics_long(matrix))
            raw_pair = ["own_bar_literal", "own_bar_printed"]
            mask = np.isfinite(test[raw_pair].to_numpy(dtype=float)).all(axis=1)
            if mask.any():
                raw_weights = bootstrap_weights(test.loc[mask,block_col], n_boot)
                raw = [score_metrics(y[mask], test.loc[mask,k].to_numpy(float), raw_weights, False) for k in raw_pair]
                results["raw_contrasts"].extend(dict(model=model,split=split_name,label=label,method=raw_pair[1],
                    reference=raw_pair[0],all_n=len(y),n=int(mask.sum()),positive=int(y[mask].sum()),**item)
                    for item in metrics_long(raw[1]-raw[0]))


def checkpoint_contrasts(results, target_frames, n_boot):
    """Paired fixed-checkpoint inference on shared WQ questions and control blocks."""
    if len(target_frames)<2:
        return
    # A question outside the intersection may be a control to another selected item.
    # Close the intersection under every model's control permutation before resampling.
    shared = set.intersection(*(set(d.uid) for d in target_frames.values()))
    while True:
        before = len(shared)
        for d in target_frames.values():
            broken = d.loc[~d.uid.isin(shared), "swap_block"].unique()
            shared.difference_update(d.loc[d.swap_block.isin(broken), "uid"])
        if len(shared)==before:
            break
    if not shared:
        return
    uids = sorted(shared)
    parents = {v:v for v in uids}

    def representative(v):
        while parents[v]!=v:
            parents[v] = parents[parents[v]]
            v = parents[v]
        return v

    for d in target_frames.values():
        for u,v in zip(d.uid, d.swapped_uid):
            if u in shared:
                parents[representative(v)] = representative(u)
    group = [representative(u) for u in uids]
    weights = bootstrap_weights(group,n_boot)
    preds = pd.DataFrame(results["predictions"])
    preds = preds.query("split == 'nq_to_wq'")
    for lab in OUTCOMES:
        gain = {}
        for model in sorted(target_frames):
            d = preds[(preds.model==model)&(preds.label==lab)]
            paired = []
            for method in ("strong","augmented"):
                records = d[d.method==method].set_index("uid").loc[uids]
                paired.append(score_metrics(records.y.to_numpy(), records.p.to_numpy(), weights))
            gain[model] = paired[1]-paired[0]
        contrasts = {"fixed_checkpoint_mean": np.mean(list(gain.values()),axis=0)}
        for i,m in enumerate(gain):
            for n in list(gain)[i+1:]:
                contrasts[m+"_minus_"+n] = gain[m]-gain[n]
        for contrast, matrix in contrasts.items():
            results["checkpoint_contrasts"].extend(dict(contrast=contrast,label=lab,n=len(shared),blocks=len(set(group)),
                model_count=len(gain),**item) for item in metrics_long(matrix))


def run_archive(args, results):
    record = dict(archive_frame(p) for p in args.inputs)
    if len(record)!=2:
        raise ValueError("Supply archives for exactly two checkpoints")
    for model, dst in record.items():
        src = next(df for name,df in record.items() if name!=model)
        if set(src.question_key) != set(dst.question_key):
            raise ValueError("Both archives must share the same questions")
        src = src.sort_values("question_key").reset_index(drop=True)
        dst = dst.sort_values("question_key").reset_index(drop=True)
        fold = fold_ids(dst.question_key, 2)
        splits = [(np.flatnonzero(fold!=i),np.flatnonzero(fold==i)) for i in range(2)]
        evaluate(src,dst,splits,ARCH_FITS,ARCH_DIFFS,model,"other_checkpoint_2fold",
                 "question_key",results,args.boot)


def attach_sae(frames, paths, sae_paths, results):
    """Merge standalone Llama SAE replays only when every source uid agrees."""
    matched = set()
    cols = ["own_two","swap_two","own_eight","swap_eight"]
    for path in sae_paths:
        side = pd.read_json(path, lines=True, convert_dates=False, precise_float=True)
        if not {"uid",*cols}.issubset(side.columns) or side.uid.duplicated().any():
            raise ValueError(f"Incomplete SAE columns or duplicate uid in {path}")
        eligible = [(i,d) for i,d in enumerate(frames) if d.model.iloc[0]=="llama" and set(d.uid)==set(side.uid)]
        if len(eligible)!=1:
            raise ValueError(f"SAE rows must exactly match one Llama cohort in {path}")
        i, df = eligible[0]
        dataset = df.dataset.iloc[0]
        if dataset in matched or not side.uid.str.startswith(str(dataset)+":").all():
            raise ValueError(f"Ambiguous SAE cohort for {path}")
        matched.add(dataset)
        meta_path = path.parent/"llama-sae.meta.json"
        verified = False
        if meta_path.exists():
            items=json.loads(meta_path.read_text(encoding="utf-8"))["results"]
            pair=[r for r in items if r["output"]==path.name]
            if len(pair)!=1 or pair[0]["output_sha256"]!=hashlib.sha256(path.read_bytes()).hexdigest() or (
                    pair[0]["source_sha256"]!=hashlib.sha256(paths[i].read_bytes()).hexdigest()):
                raise ValueError(f"SAE checksum mismatch in {path}")
            verified = True
        frames[i] = df.merge(side[["uid",*cols]],on="uid",how="left",validate="one_to_one")
        results["sae_coverage"].append(dict(dataset=dataset,n=len(df),scored=side[cols].notna().all(axis=1).sum(),
                                            checksums_verified=verified))
    if matched!={"nq","wq"}:
        raise ValueError("Supply SAE replays for both NQ and WQ.")


def run_fresh(args, results):
    all_frames = [fresh_frame(p) for p in args.inputs]
    if args.sae:
        attach_sae(all_frames,args.inputs,args.sae,results)
    target_frames = {}
    for model in sorted({d.model.iloc[0] for d in all_frames}):
        model_frames = [d for d in all_frames if d.model.iloc[0]==model]
        cohorts = {d.dataset.iloc[0]:d for d in model_frames}
        if len(model_frames) != len(cohorts):
            raise ValueError(f"Duplicate inputs for {model} and the same benchmark")
        if set(cohorts)!= {"nq","wq"}:
            raise ValueError(f"Need NQ and WQ for {model}, found {list(cohorts)}")
        src, dst = cohorts["nq"], cohorts["wq"]
        exact_overlap = dst.question_key.isin(src.question_key)
        overlap = dst.loc[exact_overlap, "swap_block"].unique()
        excluded = dst.swap_block.isin(overlap)
        results["overlap"].append(dict(model=model, source_n=len(src), initial_target_n=len(dst),
            exact_question_overlap=int(exact_overlap.sum()), excluded_blocks=len(overlap),
            excluded_n=int(excluded.sum()), excluded_uids="|".join(dst.loc[excluded, "uid"].astype(str))))
        src = src.reset_index(drop=True)
        dst = dst[~excluded].reset_index(drop=True)
        target_frames[model] = dst
        fit_spec, diffs = dict(FRESH_FITS), list(FRESH_DIFFS)
        if all({"own_two","swap_two","own_eight","swap_eight"}.issubset(d.columns) for d in [src,dst]):
            for d in [src,dst]:
                for k in ("two","eight"):
                    d["lift_"+k] = d["own_"+k] - d["swap_"+k]
            sae = ["own_two", "lift_two", "own_eight", "lift_eight"]
            fit_spec["strong_sae"] = fit_spec["strong"] + sae
            fit_spec["augmented_sae"] = fit_spec["augmented"] + sae
            diffs.extend([("strong_sae","strong"), ("augmented_sae","augmented"), ("augmented_sae","strong_sae")])
        train = np.arange(len(src))
        evaluate(src,dst,[(train,np.arange(len(dst)))],fit_spec,diffs,model,"nq_to_wq","swap_block",results,args.boot)
        export_heldout(src, dst, model, results, args.out)
        fold = fold_ids(src.swap_block, 4)
        splits = [(train[fold!=i],train[fold==i]) for i in range(4)]
        evaluate(src,src,splits,fit_spec,diffs,model,"nq_4fold","swap_block",results,args.boot)
    checkpoint_contrasts(results, target_frames, args.boot)


def export_heldout(src, dst, model, results, out):
    """Write the NQ-only fits and validate roundtrip inference on the held-out predictions."""
    stored = {label:{name:fit_detector(src,label,FRESH_FITS[name]) for name in ("strong","augmented")}
              for label in OUTCOMES}
    bundle = dict(schema="answer-error-v1", checkpoint=model, source_dataset="nq", source_n=len(src),
                  source_uids_sha256=hashlib.sha256("\n".join(src.uid).encode()).hexdigest(), outcomes=stored)
    path = out / (model+"-detectors.json")
    path.write_text(json.dumps(bundle, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    restored = json.loads(path.read_text(encoding="utf-8"))
    predictions = pd.DataFrame(results["predictions"])
    evaluated = predictions[(predictions.model==model) & (predictions.split=="nq_to_wq")]
    for label, methods in restored["outcomes"].items():
        for method, params in methods.items():
            reference = evaluated[(evaluated.label==label)&(evaluated.method==method)].set_index("uid").p
            np.testing.assert_allclose(apply_detector(dst,params),reference.loc[dst.uid],rtol=1e-12,atol=1e-12)


def evaluate_answers(args):
    args.out.mkdir(parents=True,exist_ok=True)
    results = {key: [] for key in ("metrics","contrasts","raw","predictions","overlap",
                                   "raw_contrasts","checkpoint_contrasts","sae_coverage")}
    (run_archive if args.mode=="archive" else run_fresh)(args,results)
    for key, rows in results.items():
        if rows:
            name = key+(".csv.gz" if key=="predictions" else ".csv")
            pd.DataFrame(rows).to_csv(args.out/name,index=False)


def predict_errors(args):
    spec = json.loads(args.detector.read_text(encoding="utf-8"))
    if spec["schema"] != "answer-error-v1":
        args.parser.error("Unrecognized detector format")
    data = pd.read_json(args.rows, lines=True, convert_dates=False, precise_float=True)
    if data.empty or not data.model.eq(spec["checkpoint"]).all():
        args.parser.error("Every input row must come from the checkpoint named in the detector.")
    if data.uid.duplicated().any():
        args.parser.error("Each input row needs a distinct uid.")
    score = apply_detector(fresh_features(data), spec["outcomes"][args.label][args.method])
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite predicted probabilities")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(uid=data.uid, model=spec["checkpoint"], label=args.label, method=args.method,
                      p_correct=score, p_error=1-score)).to_csv(args.out, index=False)


def main():
    root_parser = argparse.ArgumentParser(description=__doc__)
    commands = root_parser.add_subparsers(dest="command", required=True)
    for mode in ("archive", "fresh"):
        p = commands.add_parser(mode, help=f"Evaluate the {mode} answer cohorts")
        p.add_argument("inputs", type=Path,nargs="+")
        p.add_argument("--out", type=Path,required=True)
        p.add_argument("--boot", type=int,default=B)
        p.add_argument("--sae", type=Path,nargs=2,metavar=("LLAMA_NQ","LLAMA_WQ"),
                       help="Optional Llama NQ and WQ SAE replay sidecars for fresh analysis")
        p.set_defaults(handler=evaluate_answers, mode=mode)

    parser = commands.add_parser("predict", help='Apply a fitted detector to saved answer rows')
    parser.add_argument("detector", type=Path, help="Checkpoint-specific *-detectors.json from fresh evaluation")
    parser.add_argument("rows", type=Path, help="JSONL runner output. Reference aliases and outcome labels are optional.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--label", choices=["exact", "containment"], default="exact")
    parser.add_argument("--method", choices=["strong", "augmented"], default="strong")
    parser.set_defaults(handler=predict_errors, parser=parser)
    args = root_parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    main()
