"""Join outputs to sealed labels only after generation. No fitting takes place here."""
from pathlib import Path
from collections import Counter
import argparse
import json
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import matching
from prepare import read, ARM_NAMES, require
from dialogues import digest


def greedy_rows(run):
    summary = json.loads((run / "greedy_summary.json").read_text())
    answers = {}
    shards = sorted((run / "greedy").glob("part*.json"))
    require(len(shards) == summary["shards"], "Unexpected shard count")
    for shard in shards:
        saved = json.loads(shard.read_text(encoding="utf8"))
        ids = [a["pid"] for a in saved["answers"]]
        require(digest(ids) == saved["tag"], "Shard ID mismatch")
        for a in saved["answers"]:
            pid = a["pid"]
            require(pid not in answers, "Repeated request")
            require(len(a["tokens"]) == len(a["logp"]) == a["n"], "Missing token probabilities")
            require(a["capped"] == (a["eos"] < 0), "Contradictory stop condition")
            answers[pid] = a
    require(len(answers) == summary["count"], "Missing generations")
    return answers


def inputs(build, queue):
    trials = set(json.loads((build / "queues" / queue / "trials.json").read_text()))
    keys = [r for r in read(build / "gold.jsonl") if r["trial"] in trials]
    links = {r["trial"]: r for r in read(build / "comparisons.jsonl") if r["trial"] in trials}
    require(len(keys) == len(links) == len(trials), "Missing case key")
    return keys, links


def observe(keys, links, answers, *, rules=("strict", "loose")):
    result = []
    for key in keys:
        ids = links[key["trial"]]
        responses = {arm: answers[ids[arm]]["text"] for arm in ARM_NAMES if ids[arm] in answers}
        require(len(responses) in (3, 7), "Missing treatment arm")
        for rule in rules:
            scores = matching.measure(key["answers"], responses, rule=rule)
            if scores["known"] == 0:
                require(not scores["helps"], "Structural zero violated")
            if rule == "strict" and not key["same"] and scores["known"] == 2:
                require(scores["helps"], "Disjoint keys should guarantee a replacement gain here")
            meta = {k: v for k, v in key.items() if k not in {"answers", "review_flags"}}
            result.append({**meta, "pid": ids["direct"], **scores})
    return pd.DataFrame(result)


def describe(frame, by=("section", "rule", "evidence", "same")):
    data = frame.copy()
    data["positive_family"] = data.family.where(data.helps.eq(1))
    data["harm_family"] = data.family.where(data.harm.eq(1))
    data["both_correct"] = data.known.eq(2).astype(int)
    data["neither_correct"] = data.known.eq(0).astype(int)
    data["unchanged"] = data.gain.eq(0).astype(int)
    fields = dict(families=("family", "nunique"), inputs=("pid", "nunique"),
                  states=("trial", "size"), positive=("helps", "sum"),
                  positive_families=("positive_family", "nunique"), harmed=("harm", "sum"),
                  harmed_families=("harm_family", "nunique"), unchanged=("unchanged", "sum"),
                  both_correct=("both_correct", "sum"), neither_correct=("neither_correct", "sum"),
                  direct=("direct_accuracy", "mean"), resolved=("clarified_accuracy", "mean"),
                  mean_gain=("gain", "mean"), initial_errors=("initially_wrong", "sum"),
                  repaired=("fixes", "sum"), spoiled=("harms", "sum"))
    for option in ["reply", "both_named", "reminder"]:
        if option + "_accuracy" in data:
            fields[option] = (option + "_accuracy", "mean")
    summary = data.groupby(list(by), dropna=False).agg(**fields).reset_index()
    summary["one_class"] = (summary.positive == 0) | (summary.positive == summary.states)
    summary["below_300"] = summary.positive_families < 300
    return summary


def summarize(queue, member, root=ROOT):
    run = root / "runs" / queue / member
    answers = greedy_rows(run)
    build = root / "build"
    if queue.startswith("omit_"):
        build = build / "omission"
    keys, links = inputs(build, queue)
    frame = observe(keys, links, answers)
    frame.to_parquet(run / "outcomes.parquet", index=False)
    report = describe(frame)
    report.to_csv(run / "base-rates.csv", index=False)
    detailed = describe(frame, by=("section", "rule", "evidence", "same", "known"))
    detailed.to_csv(run / "knowledge.csv", index=False)
    controls = describe(frame, by=("section", "rule", "evidence", "same", "binding"))
    controls.to_csv(run / "bindings.csv", index=False)
    visible = report.loc[(report.rule == "strict") & report.evidence.isin(["both", "closed"])]
    print(member, queue, len(answers), "unique generated chats")
    print(visible[["section", "same", "families", "states", "positive", "positive_families",
                   "harmed", "both_correct", "direct", "resolved"]].round(3).to_string(index=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("queue")
    parser.add_argument("readers", nargs="*", default=["llama", "qwen"])
    args = parser.parse_args()
    for name in args.readers:
        summarize(args.queue, name)
