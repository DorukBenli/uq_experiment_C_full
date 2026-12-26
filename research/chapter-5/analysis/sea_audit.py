"""Audit sampled, pooled SEA estimates without changing predictions or groups.

Count one observation per distinct visible chat for component summaries.
Check collapsed readings, NLI merges of incompatible reference values, signed
terms, normalization defects and cost. All labels enter only after inference.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"data"))
from matching import normalize, correct
from prepare import read

MODES = ("generated","given")
READERS = ("llama","qwen")
TERMS = ("specification","epistemic","residual","total")


def load(path):
    return json.loads(path.read_bytes())


def record(row):
    return {key:float(value) if isinstance(value, np.floating) else value for key,value in row.items()}


def selected(root, panel):
    folder = root/"build/panels"/panel
    ids = {row["trial"]:row["pid"] for row in read(folder/"trial_ids.jsonl")}
    result = {}
    for row in read(root/"build/gold.jsonl"):
        pid = ids.get(row["trial"])
        if pid is None:
            continue
        previous = result.setdefault(pid,row)
        if previous["section"]!=row["section"] or previous["evidence"]!=row["evidence"]:
            raise ValueError("Cross-source or cross-mask alias")
        if row["evidence"] in {"both","closed"} and row["answers"]!=previous["answers"]:
            raise ValueError("Full records cannot hide an additional answer assignment")
    if set(ids.values())!=set(result):
        raise ValueError("Missing prompt key")
    return result


def collapse(pool, groups, key):
    # Dates, numbers, and time zones are especially easy to audit. Count
    # suspected within-group mergers once per state and mode.
    dates = {}
    zones = {}
    short = {}
    for label, text in zip(groups,pool):
        x = normalize(text).strip(" .")
        if re.fullmatch(r"[0-9]{4}", x):
            dates.setdefault(label,set()).add(x)
        if re.fullmatch(r"america/[a-z0-9_/-]+", x):
            zones.setdefault(label,set()).add(x)
        if x in {"yes","no"}:
            short.setdefault(label,set()).add(x)
    event = lambda d:int(any(len(values)>1 for values in d.values()))
    result = dict(year_merge=event(dates),zone_merge=event(zones),yes_no_merge=event(short),
                  both_distinct_sampled=0,distinct_keys_merged=0)
    if key["evidence"] in ("both","closed") and not key["same"]:
        found = [{k for k,v in zip(groups,pool) if correct(v,aliases,"strict")}
                 for aliases in key["answers"]]
        result["both_distinct_sampled"] = int(all(found))
        result["distinct_keys_merged"] = int(bool(found[0].intersection(found[1])))
    return result


def proposal_stats(shared, index, root, panel, selected):
    seen = set()
    rows = []
    for row in read(root/"build/panels"/panel/"given.jsonl"):
        pid = row["pid"]
        item = index[pid]
        token = item["intent_id"]
        if token in seen:
            continue
        seen.add(token)
        entry = shared[token]
        samples = entry["intents"]
        if len(samples)!=5 or len(entry["partition"])!=5:
            raise ValueError("Missing generated intent")
        section = selected[pid]["section"]
        observation = dict(section=section,questions=1,slots=len(samples),
            distinct_texts=len({normalize(text) for text in samples}),
            groups=len(set(entry["partition"])),invalid=sum(entry["invalid"]),
            identical_five=int(len(set(samples))==1),
            recovered=int(entry["recovered"]),one_group=int(len(set(entry["partition"]))==1))
        if section!="ambigqa":
            refs = [normalize(chat[-1]["content"]).removeprefix("it was ").removeprefix("i mean ").rstrip(".")
                    for chat in row["alternatives"]]
            assignments = []
            for text in samples:
                present = [j for j,ref in enumerate(refs) if
                           re.search(r"(?<!\w)"+re.escape(ref)+r"(?!\w)",normalize(text))]
                if len(present)==1:
                    assignments.append(present[0])
            observation.update(unambiguous_mentions=len(assignments),
                               both_options_mentioned=int(len(set(assignments))==2))
        rows.append(observation)
    if set(shared)!=seen:
        raise ValueError("Missing shared generator context")
    return pd.DataFrame(rows)


def combine(panel, seed, root=ROOT):
    directory = root/"runs/methods"/panel/str(seed)
    poolset = load(directory/"pools.json")
    shared = load(directory/"qwen/shared.json")
    index = load(directory/"qwen/index.json")
    truth = selected(root,panel)
    proposals = proposal_stats(shared,index,root,panel,truth)
    dataset, seen, nlicost = [], set(), Counter()
    for batch in sorted((directory/"semantic").glob("memberships-*.json")):
        data = load(batch)
        nlicost.update(data["cost"])
        for case in data["results"]:
            pid = case["pid"]
            if pid in seen:
                raise ValueError("Duplicate semantic membership")
            seen.add(pid)
            key = truth[pid]
            for mode in MODES:
                estimate = case["estimates"][mode]
                stats = estimate["nli"]
                audit = stats["audit"]
                exact = estimate["exact"]
                pool = poolset[pid][mode]["pool"]
                labels = case["memberships"][mode]["labels"]
                if len(pool)!=len(labels) or labels!=stats["partition"]["clusters"]:
                    raise ValueError("Bad shared semantic partition")
                if sum(audit["draws_per_string"]) != (100 if mode=="generated" else 40):
                    raise ValueError("Broken sample multiplicity")
                output = dict(pid=pid,section=key["section"],evidence=key["evidence"],mode=mode,
                    distinct_contexts=len(set(poolset[pid][mode]["context"])),
                    strings=len(pool),clusters=len(set(labels)),captured=sum(audit["draws_per_string"]),
                    zero_cross_scores=audit["zero_cross_scores"],error=abs(audit["additivity_error"]),
                    overfull_branches=audit["branches_over_unit_mass"],
                    overfull_groups=audit["classes_over_unit_mass"],
                    actual_branches=audit["members"]*audit["clarifications"],
                    **collapse(pool,labels,key))
                for term in TERMS:
                    output[term] = stats[term]
                    output["exact_"+term] = exact[term]
                dataset.append(output)
    if set(truth)!=seen or seen!=set(poolset):
        raise ValueError(f"Incomplete saved estimates {len(seen)} of {len(poolset)}")
    frame = pd.DataFrame(dataset)
    if frame.error.max()>1e-8:
        raise ValueError("Nonadditive components detected")
    records = []
    for (section,mode),part in frame.groupby(["section","mode"]):
        values = dict(panel=panel,seed=seed,section=section,mode=mode,visible_prompts=len(part),
                      strings_mean=part.strings.mean(),clusters_mean=part.clusters.mean(),
                      max_additivity_error=part.error.max())
        for count in ["overfull_branches","overfull_groups","actual_branches","captured","zero_cross_scores",
                      "distinct_keys_merged","both_distinct_sampled","year_merge","zone_merge","yes_no_merge"]:
            values[count]=int(part[count].sum())
        repeated = part.distinct_contexts.eq(1)
        values["one_context"] = int(repeated.sum())
        values["one_context_nonzero_specification"] = int((repeated & (part.specification.abs()>1e-10)).sum())
        values["specification_at_roundoff"] = int((part.specification.abs()<=1e-10).sum())
        values["negative_specification_noncollapsed"] = int((~repeated & (part.specification < -1e-10)).sum())
        values["negative_epistemic_overfull"] = int(((part.overfull_groups>0) & (part.epistemic < -1e-10)).sum())
        for term in TERMS:
            x = part[term]
            values[term+"_mean"] = x.mean()
            values[term+"_negative"] = int((x < -1e-10).sum())
            values[term+"_min"] = x.min()
            values[term+"_median"] = float(x.median())
            values[term+"_exact_mean"] = part["exact_"+term].mean()
        values["negative_residual_with_overfull_group"] = int(
            ((part.residual < -1e-10) & (part.overfull_groups>0)).sum())
        records.append(record(values))
    report = pd.DataFrame(records)
    summary = proposals.groupby("section").sum(min_count=1).reset_index()
    summary["panel"],summary["seed"] = panel,seed
    out = root/"runs/component_audit"/panel/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    frame.to_parquet(out/"terms.parquet",index=False)
    report.to_csv(out/"summary.csv",index=False)
    summary.to_csv(out/"generator.csv",index=False)
    (out/"nli_cost.json").write_text(json.dumps(nlicost),encoding="utf8")
    print(panel,seed,"SEA terms in nats over distinct prompts")
    print(report[["section","mode","visible_prompts",*[k+"_mean" for k in TERMS],
        "specification_negative","epistemic_negative","residual_negative","distinct_keys_merged",
        "both_distinct_sampled"]].round(5).to_string(index=False))
    print(summary.to_string(index=False))
    print("Maximum additivity error", frame.error.max(),"NLI cost",dict(nlicost))
    return report


def stability(panel, root=ROOT):
    folder = root/"runs/component_audit"/panel
    files = sorted(folder.glob("*/terms.parquet"))
    rows = []
    for f,g in combinations(files,2):
        a,b = [pd.read_parquet(file).set_index(["section","mode","pid"]).sort_index() for file in (f,g)]
        if not a.index.equals(b.index):
            raise ValueError("Sampling panel changed")
        for (section,mode), group in a.groupby(level=[0,1]):
            other=b.loc[group.index]
            for k in TERMS:
                x,y=group[k],other[k]
                rho=spearmanr(x,y).statistic if x.nunique()>1 and y.nunique()>1 else None
                rows.append(dict(section=section,panel=panel,mode=mode,term=k,
                                 seed_a=f.parent.name,seed_b=g.parent.name,
                                 prompts=len(x),mean_abs_diff=float((x-y).abs().mean()),spearman=rho))
    if rows:
        data=pd.DataFrame(rows)
        data.to_csv(folder/"stability.csv",index=False)
        print(data[data.term=="specification"].round(3).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel")
    parser.add_argument("seed",type=int)
    args=parser.parse_args()
    combine(args.panel,args.seed)
    stability(args.panel)
