"""Score frozen within-topic allocations on historical and new ClariQ outputs.

No fitting or feature selection. Old saved decisions are kept for a common
historical comparison, even if new BF16 inferences occasionally differ.
"""
from pathlib import Path
import argparse
import sys
import json
import numpy as np
import pandas as pd

from primary import ROOT, save, load
import replay
from evaluation import evaluate_replay, allocate_half, matched_allocation


def frame_for(member, historical, root=ROOT):
    folder = root/"runs/replay"/member
    pre, post, ask, frozen = [load(folder/f"{stage}.json") for stage in
                              ("pre","post","ask","allocation")]
    cache = root/"cache"
    rows = replay.build(cache)
    assert len(frozen) == len(rows) == 450
    ids = [r["id"] for r in rows]
    topics = [r["topic_id"] for r in rows]
    fresh = {k:dict(pre=pre[k]["choice"],post=post[k]["choice"]) for k in ids}
    # Confirm unblinded analysis did not change the pre-reply choices.
    scores = np.asarray([pre[k]["E3"] for k in ids])
    expected = allocate_half(scores,topics)
    np.testing.assert_allclose(expected,[frozen[k] for k in ids],atol=1e-10)
    previous = replay.references(member,cache) if historical else None
    target = replay.targets(cache)
    controls = ("E3","entropy","p_ask","balanced","original_mid")
    cases = []
    for k,topic in zip(ids,topics):
        row = previous[k] if historical else fresh[k]
        cases.append(dict(trial=k, topic_id=topic, E3=pre[k]["E3"], allocated=frozen[k],
            entropy=row["goal_entropy"] if historical else pre[k]["entropy"],
            p_ask=row["ask_probability"] if historical else ask[k]["mean"]["ASK"],
            balanced=row["probe_balanced_mid"] if historical else pre[k]["retrained_mid"],
            original_mid=pre[k]["original_mid"],
            pre=int(row["pre"]==target[k]), post=int(row["post"]==target[k])))
    notes = {}
    if historical:
        notes = replay.compare_choices(member,fresh,cache)
        notes.update(balanced_correlation=float(np.corrcoef(
            [pre[k]["retrained_mid"] for k in ids],[previous[k]["probe_balanced_mid"] for k in ids])[0,1]),
            token_count_mismatch={stage:sum(source[k]["orders"][0]["tokens"]!=
                                           previous[k]["prompt_tokens"][stage] for k in ids)
                                  for stage,source in [("pre",pre),("post",post),("ask",ask)]})
    return pd.DataFrame(cases),list(controls),notes


def score(member, historical=False, root=ROOT):
    group = "archived" if historical else "fresh"
    folder = root/"runs/replay"/member
    data, methods, notes = frame_for(member,historical,root)
    results = evaluate_replay(data,methods,n_boot=2000)
    results["checks"] = notes
    for method in methods:
        weight = allocate_half(data[method],data.topic_id)
        data[f"allocation_{method}"] = weight
        fixed = float(np.sum(weight*(1-data.pre)*data.post))
        harmed = float(np.sum(weight*data.pre*(1-data.post)))
        results["methods"][method]["raw_fixes"] = fixed
        results["methods"][method]["raw_harms"] = harmed
    totals = dict(n=len(data), topics=data.topic_id.nunique(),turns=float(data.allocated.sum()),
                  initial_errors=int((1-data.pre).sum()),
                  fixed=int(((1-data.pre)*data.post).sum()),
                  persistent=int(((1-data.pre)*(1-data.post)).sum()),
                  harmed=int((data.pre*(1-data.post)).sum()))
    results["branch_counts"] = totals
    if historical:
        assert totals["initial_errors"]==81
    data.to_parquet(folder/f"replay-{group}.parquet",index=False)
    save(folder/f"report-{group}.json",results)
    print(member,group,totals)
    for method in methods:
        item = results["methods"][method]
        print(method, {k:round(item[k]["point"],4) for k in
                       ["accuracy","fixability_auc","accuracy_minus_matched"]})
    return results


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--historical",action="store_true")
    args = p.parse_args()
    for member in ("llama","qwen"):
        score(member,args.historical)
