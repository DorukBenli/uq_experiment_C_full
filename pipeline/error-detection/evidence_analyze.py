"""Source-only calibrated evidence audit on SciQ-test and SQuAD-validation answers."""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from analyze import B, OUTCOMES, bootstrap_weights, evaluate, metrics_long, score_metrics


BASE = ["n_tokens","gen_mean_lp","gen_mean_entropy","empty","capped","unclean","no_replay"]
UNGUIDED = BASE + ["none_mean_lp","none_sum_lp","none_verify"]
LEXICAL = UNGUIDED + ["real_contains","real_overlap"]
ACTUAL = LEXICAL + ["real_mean_lp","real_sum_lp","real_verify"]
COMPONENTS = ["mean_lp","sum_lp","verify","contains","overlap"]
FITS = {"prevalence": [], "generation": BASE, "unguided": UNGUIDED, "lexical": LEXICAL,
        "actual": ACTUAL, "actual_decoy": ACTUAL + ["lift_"+k for k in COMPONENTS]}
DIFFS = [("actual_decoy","actual"), ("actual","unguided"), ("actual","lexical"),
         ("lexical","unguided"), ("unguided","generation")]


def load(path):
    d = pd.read_json(path, lines=True, convert_dates=False, precise_float=True)
    if d.empty or d.uid.duplicated().any() or d.model.nunique()!=1 or d.dataset.nunique()!=1:
        raise ValueError(f"Expected records for a single model and dataset in {path}")
    for k in ("evidence_group","decoy_uid","real_passage_hash","decoy_passage_hash"):
        if d[k].isna().any():
            raise ValueError(f"Missing {k}")
    if (d.real_passage_hash==d.decoy_passage_hash).any() or (d.evidence_group==d.decoy_group).any():
        raise ValueError("Actual and unrelated evidence must be distinct.")
    d["question_key"] = d.question.map(
        lambda q: " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC",q).casefold())))
    d["unclean"] = ~d.clean.astype(bool)
    d["no_replay"] = ~d.replay_ok.astype(bool)
    for k in COMPONENTS:
        d["lift_"+k] = d["real_"+k].astype(float) - d["decoy_"+k].astype(float)
    assert not any("reference" in f for columns in FITS.values() for f in columns)
    return d


def evidence_metrics(src,d,model,split,results,n_boot):
    question_match = d.question_key.isin(src.question_key)
    passage_match = d.real_passage_hash.isin(src.real_passage_hash)
    donor_match = d.decoy_passage_hash.isin(src.real_passage_hash)
    blocks = d.loc[question_match|passage_match|donor_match, "evidence_group"].unique()
    mask = d.evidence_group.isin(blocks)
    results["overlap"].append(dict(model=model,split=split,source_n=len(src),initial_target_n=len(d),
        exact_question_overlap=int(question_match.sum()),real_passage_overlap=int(passage_match.sum()),
        decoy_passage_overlap=int(donor_match.sum()),excluded_groups=len(blocks),excluded_n=int(mask.sum()),
        excluded_uids="|".join(d.loc[mask,"uid"].astype(str))))
    test = d.loc[~mask].reset_index(drop=True)
    if not len(test) or test.evidence_group.nunique()<2:
        raise ValueError(f"Insufficient independent support groups after overlap removal for {model}/{split}")
    evaluate(src,test,[(np.arange(len(src)),np.arange(len(test)))],FITS,DIFFS,model,split,
             "evidence_group",results,n_boot)
    for label in OUTCOMES:
        y = test[label].to_numpy(int)
        for col in ("none_verify","real_contains","real_verify","lift_verify"):
            score = test[col].to_numpy(float)
            use = np.isfinite(score)
            if use.any():
                weights = bootstrap_weights(test.loc[use,"evidence_group"],n_boot)
                perf = score_metrics(y[use],score[use],weights,False)
                results["raw"].extend(dict(model=model,split=split,label=label,method=col,n=int(use.sum()),
                    positive=int(y[use].sum()),all_n=len(test),**m) for m in metrics_long(perf))
    results["coverage"].append(dict(model=model,split=split,n=len(test),groups=test.evidence_group.nunique(),
        decoy_groups=test.decoy_group.nunique(),empty=int(test["empty"].sum()),capped=int(test.capped.sum()),
        replay_ok=int(test.replay_ok.sum()),real_truncated=int(test.real_truncated.sum()),
        decoy_truncated=int(test.decoy_truncated.sum()),real_contains=float(test.real_contains.mean()),
        decoy_contains=float(test.decoy_contains.mean())))


def evaluate_passages(args):
    frames=[load(path) for path in args.inputs]
    results={k:[] for k in ("metrics","contrasts","predictions","overlap","coverage","raw")}
    for m in sorted({d.model.iloc[0] for d in frames}):
        model_frames=[d for d in frames if d.model.iloc[0]==m]
        cohorts={d.dataset.iloc[0]:d for d in model_frames}
        if len(model_frames)!=len(cohorts):
            raise ValueError(f"Duplicate inputs for {m} and the same benchmark")
        src=cohorts.pop("sciq_train")
        if not cohorts or not set(cohorts).issubset({"sciq_test","squad_val"}):
            raise ValueError("Need SciQ-train and at least one predeclared destination dataset")
        for split,d in cohorts.items():
            evidence_metrics(src,d,m,split,results,args.boot)
    args.out.mkdir(parents=True,exist_ok=True)
    for key,rows in results.items():
        if rows:
            name=key+(".csv.gz" if key=="predictions" else ".csv")
            pd.DataFrame(rows).to_csv(args.out/name,index=False)


def read_boolq_cohort(source):
    rows = pd.DataFrame(json.loads(source.read_text(encoding="utf8"))["rows"])
    assert not rows.duplicated(["pair", "index", "context", "candidate"]).any()
    conditions = {}
    for name, data in rows.groupby("context"):
        index = ["pair", "index", "true"]
        likelihood = data.pivot(index=index, columns="candidate", values="answer_logp").sort_index()
        features = data.pivot(index=index, columns="candidate", values="top10").reindex(likelihood.index)
        assert likelihood.shape == features.shape == (256, 2)
        assert set(likelihood.columns) == {0, 1} and np.isfinite(likelihood.values).all()
        margin = (likelihood[1] - likelihood[0]).to_numpy()
        chosen = (margin > 0).astype(int)
        oriented = 2 * chosen - 1
        return_frame = likelihood.index.to_frame(index=False)
        return_frame["margin"] = margin
        return_frame["chosen"] = chosen
        return_frame["correct"] = return_frame.true.to_numpy() == chosen
        return_frame["sae_support"] = oriented * (features[1] - features[0]).to_numpy()
        conditions[name] = return_frame
    assert set(conditions) == {"passage", "question_only"}
    for name, current in conditions.items():
        other = conditions["question_only" if name == "passage" else "passage"]
        assert current[["index", "pair", "true"]].equals(other[["index", "pair", "true"]])
        current["alternative_support"] = (2 * current.chosen - 1) * other.margin
        current["agree"] = current.chosen == other.chosen
    return conditions


def boolq_metrics(truth, scores):
    npos = truth.sum()
    nneg = len(truth) - npos
    auc = (rankdata(scores)[truth].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    count = len(truth) // 2
    threshold = np.sort(scores)[-count]
    accepted, tied = scores > threshold, scores == threshold
    errors = (~truth[accepted]).sum() + (count - accepted.sum()) * (~truth[tied]).mean()
    return np.array([auc, ((truth - scores) ** 2).mean(), errors / count])


def evaluate_boolq(data, folds):
    truth = data.correct.to_numpy(bool)
    base = np.stack([abs(data.margin), data.chosen], axis=1)
    inputs = [base, np.column_stack([base, data.sae_support]),
              np.column_stack([base, data.alternative_support])]
    predictions = np.zeros((len(truth), len(inputs)))
    for j, x in enumerate(inputs):
        for f in range(4):
            test = folds == f
            scaler = StandardScaler().fit(x[~test])
            mod = LogisticRegression(C=1., solver="lbfgs", max_iter=200)
            mod.fit(scaler.transform(x[~test]), truth[~test])
            predictions[test, j] = mod.predict_proba(scaler.transform(x[test]))[:, 1]
    return np.asarray([boolq_metrics(truth, p) for p in predictions.T]), predictions


def run_boolq(source, out, repetitions):
    out.mkdir(exist_ok=True, parents=True)
    conditions = read_boolq_cohort(source)
    pairs = np.sort(conditions["passage"].pair.unique())
    assert len(pairs) == 128 and (conditions["passage"].groupby("pair").size() == 2).all()
    rng = np.random.default_rng(58231)
    partitions = np.array_split(rng.permutation(pairs), 4)
    fold_map = {p: j for j, ids in enumerate(partitions) for p in ids}
    indices = conditions["passage"].groupby("pair", sort=True).indices
    boot_idx = []
    for _ in range(repetitions):
        drawn = np.concatenate([rng.choice(v, len(v), replace=True) for v in partitions])
        boot_idx.append(np.concatenate([indices[p] for p in drawn]))
    score_names = ["margin", "margin_plus_sae", "margin_plus_other_context"]
    metrics_names = ["correctness_auroc", "brier", "risk_at_half"]
    summary, strata, predictions_out = [], [], []
    for name, data in conditions.items():
        folds = data.pair.map(fold_map).to_numpy()
        points, pred = evaluate_boolq(data, folds)
        for j, label in enumerate(score_names):
            data[label + "_oof_pcorrect"] = pred[:, j]
        predictions_out.append(data.assign(context=name, fold=folds))
        for g, group in [("all",data),("agree",data[data.agree]),("disagree",data[~data.agree])]:
            strata.append(dict(context=name, subgroup=g, n=len(group), errors=int((~group.correct).sum()),
                               risk=float((~group.correct).mean()), tied_decisions=int((group.margin==0).sum())))
        samples = np.stack([evaluate_boolq(data.iloc[i], folds[i])[0] for i in boot_idx])
        for j, spec in enumerate(score_names):
            for k, key in enumerate(metrics_names):
                lo, hi = np.quantile(samples[:, j, k], [0.025, 0.975])
                delta = samples[:, j, k] - samples[:, 0, k]
                dlo, dhi = np.quantile(delta, [0.025, 0.975])
                summary.append(dict(context=name, model=spec, metric=key, estimate=points[j,k],
                                    lo=lo, hi=hi, delta=points[j,k]-points[0,k], delta_lo=dlo, delta_hi=dhi))
    pd.DataFrame(summary).to_csv(out/"metrics.csv", index=False)
    pd.DataFrame(strata).to_csv(out/"agreement.csv", index=False)
    pd.concat(predictions_out,ignore_index=True).to_csv(out/"oof.csv", index=False)


def analyze_boolq(args):
    run_boolq(args.source,args.out,args.boot)


def main():
    root_parser = argparse.ArgumentParser(description=__doc__)
    commands = root_parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("passages", help='Source-only calibrated evidence audit on SciQ-test and SQuAD-validation answers')
    p.add_argument("inputs",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--boot",default=B,type=int)
    p.set_defaults(handler=evaluate_passages)

    p = commands.add_parser("boolq", help='Evaluate constrained binary-answer error detection on the archived BoolQ measurements')
    here = Path(__file__).resolve().parent / "evidence"
    p.add_argument("--source",type=Path,default=here.parents[1]/"termination"/"experiments"/"binary-transfer"/"outputs"/"boolq-transfer.json")
    p.add_argument("--out",type=Path,default=here/"outputs")
    p.add_argument("--boot",type=int,default=1000)
    p.set_defaults(handler=analyze_boolq)

    # Accept the original single-command invocation as well.
    argv = sys.argv[1:]
    if argv and argv[0] not in (*commands.choices, "-h", "--help"):
        argv = ["passages", *argv]
    args = root_parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    main()
