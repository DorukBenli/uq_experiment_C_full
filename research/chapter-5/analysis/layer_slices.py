"""Localize layer effects using frozen pre-reply predictions only.

The primary endpoint remains benefit. A separate descriptive outcome asks
whether each ranking recovers answer disagreement. Never use the answer
labels or masks as an input. Restrict by mask, source binding and agreement
only after the pre-reply predictions have been saved.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

import evaluation

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["E3_L8", "E3", "E3_L24", "E3_last", "outputs", "combined",
           "difference", "ambiguity", "entropy", "p_ask"]


def auxiliary_auc(part, y, n_boot):
    ids = pd.factorize(part.family, sort=True)[0]
    n = int(ids.max()) + 1
    boot = evaluation._draws(n, n_boot if n>1 else 0, 20261226)
    by_method = {}
    for method in METHODS:
        rank = evaluation._Ranking(part[method].to_numpy())
        idx = rank.order
        series = np.concatenate([rank.auc(batch[:,ids[idx]], y[idx], 1-y[idx])
                                 for batch in np.array_split(boot,max(1,(len(boot)+31)//32))])
        by_method[method]=series
    return by_method


def describe(name, sub, n_boot):
    if not len(sub):
        return []
    rows = []
    for task,target in [("benefit",sub.helps),("different_answers",1-sub.same.astype(int))]:
        if target.nunique()<2:
            continue
        estimates = auxiliary_auc(sub, target.to_numpy(dtype=float), n_boot)
        for method, values in estimates.items():
            entry = dict(slice=name, outcome=task, states=len(sub), positive=int(target.sum()),
                         families=sub.family.nunique(), method=method)
            for tag, val in [("auc",values),("minus_E3",values-estimates["E3"]),
                             ("minus_outputs",values-estimates["outputs"]),
                             ("minus_entropy",values-estimates["entropy"])]:
                info = evaluation._summary(val)
                entry[tag] = info["point"]
                entry[tag+"_lo"],entry[tag+"_hi"] = info["ci95"]
                entry[tag+"_draws"] = info["valid_boot"]
            rows.append(entry)
    return rows


def paired(part, root, n_boot):
    """Within question and year pair, compare averaged AB/BA with AA/BB."""
    data = root / "build/provenance.jsonl"
    index = {}
    with data.open(encoding="utf8") as source:
        for row in map(json.loads,source):
            if row["source"]=="situated":
                index[row["id"]] = row["meta"]["pair_id"]
    frame = part.copy()
    frame["pair"] = frame.case.map(index)
    if frame.pair.isna().any():
        raise ValueError("Missing year pair")
    features = [*METHODS, "helps","gain","reply_gain","direct_accuracy","clarified_accuracy"]
    aggreg = []
    for mask, rows in frame.groupby("evidence"):
        grouping = ["family","pair","same"]
        if not rows.groupby(grouping).size().eq(2).all():
            raise ValueError("Need both assignments for each answer relation")
        scores = rows.groupby(grouping)[features].mean()
        diff = scores.xs(False,level="same") - scores.xs(True,level="same")
        family = diff.groupby(level="family").mean()
        draws = evaluation._draws(len(family),n_boot,20261226)
        estimates = draws @ family.to_numpy() / draws.sum(axis=1,keepdims=True)
        for j,k in enumerate(features):
            interval = evaluation._summary(estimates[:,j])
            aggreg.append(dict(evidence=mask,quantity=k,pairs=len(diff),families=len(family),
                          different_minus_same=interval["point"],lo=interval["ci95"][0],hi=interval["ci95"][1],
                          pairs_equal=int(np.isclose(diff[k],0,atol=1e-12,rtol=0).sum())))
        if mask!="both" and not np.allclose(diff[METHODS].to_numpy(),0,rtol=0,atol=1e-6):
            raise ValueError("Hidden rows leaked into a prediction")
    return aggreg


def analyze(queue, member, root=ROOT, n_boot=1000):
    path = root / "runs" / ("fits" if queue=="development" else queue) / member
    frame = pd.read_parquet(path / "predictions.parquet")
    records = []
    for section, part in frame.groupby("section"):
        visible = part[part.evidence.isin(["both","closed"])]
        slices = {"visible":visible, "visible_same":visible[visible.same],
                  "visible_different":visible[~visible.same]}
        if section == "temporal":
            slices["visible_source"] = visible[visible.binding=="source"]
            slices["visible_artificial"] = visible[visible.binding!="source"]
            for mask in ["left","right","hidden"]:
                slices[mask] = part[part.evidence==mask]
            comparisons = paired(part, root, n_boot)
            pd.DataFrame(comparisons).to_csv(path / "binding-deltas.csv", index=False)
        for name, subset in slices.items():
            records.extend(dict(reader=member,section=section,**r)
                           for r in describe(name,subset,n_boot))
    result = pd.DataFrame(records)
    result.to_csv(path / "layer-slices.csv", index=False)
    keep = result.method.eq("E3_L24") & result.slice.isin(["visible","visible_source"])
    print(member, queue, "Layer 24, family intervals")
    print(result.loc[keep,["section","slice","outcome","auc","auc_lo","auc_hi",
                           "minus_E3","minus_E3_lo","minus_E3_hi"]].round(4).to_string(index=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue")
    parser.add_argument("reader", choices=["llama","qwen"])
    args = parser.parse_args()
    analyze(args.queue, args.reader)
