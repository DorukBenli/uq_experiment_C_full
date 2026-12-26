"""Apply masked AI review only to the covered development comparisons.

Report full-support results for the shared-answer, both-visible comparison.
All unrevised and partial-review lines are retained in the private audit files.
"""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["direct", "single", "reply", "both_named", "reminder"]
COLUMNS = [f"{key}{i}" for key in STAGES for i in (0, 1)]


def read(path):
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def unblind(task, root=ROOT):
    spec = json.loads((root / "data" / task).read_bytes())
    folder = root / "runs/review" / spec["queue"]
    deck = folder / "deck.jsonl"
    if sha256(deck.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Unrecognized review deck")
    labels = {r["uid"]: spec["labels"][r["i"]] for r in read(deck)}
    if len(labels) != len(spec["labels"]) or set(labels.values()) - spec["categories"].keys():
        raise ValueError("Missing or unknown decision")
    joined = []
    for row in read(folder / "join-only.jsonl"):
        for link in row["links"]:
            reader, trial = link["id"].split("/")
            arm = link["arm"]
            if arm in ("direct", "both_named", "reminder"):
                arm += str(link["branch"])
            joined.append(dict(reader=reader, trial=trial, column=arm, uid=row["uid"],
                               strict=int(link["strict"]), loose=int(link["loose"]),
                               label=labels.get(row["uid"])))
    table = pd.DataFrame(joined)
    table.to_parquet(folder / "reviewed.parquet", index=False)
    print(spec["queue"], "unique reviewed items", dict(Counter(labels.values())))
    return table


def estimates(frame, n_boot=2000):
    current = pd.DataFrame(index=frame.index)
    for key in STAGES:
        current[key] = (frame[key+"0"] + frame[key+"1"])/2
    current["reply_minus_naming"] = current.reply-current.both_named
    current["reply_minus_reminder"] = current.reply-current.reminder
    current["single_minus_direct"] = current.single-current.direct
    current["benefit_rate"] = (current.single > current.direct).astype(float)
    current["harm_rate"] = (current.single < current.direct).astype(float)
    groups = current.groupby(frame.family).mean()
    rng = np.random.default_rng(20261226)
    boot = rng.choice(len(groups), size=(n_boot, len(groups)), replace=True)
    means = groups.to_numpy()[boot].mean(1)
    result = {}
    for j, (name, value) in enumerate(groups.mean().items()):
        result[name] = dict(point=float(value), ci95=np.quantile(means[:,j], [.025,.975]).tolist())
    return dict(families=len(groups), states=len(frame), positive=int(current.benefit_rate.sum()),
                harmed=int(current.harm_rate.sum()), metrics=result)


def contrast(reader, joined, root=ROOT):
    raw = pd.read_parquet(root / "runs/development" / reader / "outcomes.parquet")
    raw = raw[raw.same & (raw.evidence=="both")]
    strict = raw.loc[raw.rule=="strict"].set_index("trial")
    loose = raw.loc[raw.rule=="loose"].set_index("trial").loc[strict.index]
    diffs = joined[(joined.reader==reader) & joined.trial.isin(strict.index) & joined.strict.ne(joined.loose)]
    gap = int((strict[COLUMNS]!=loose[COLUMNS]).to_numpy().sum())
    if len(diffs)!=gap or diffs.label.isna().any() or diffs.duplicated(["trial","column"]).any():
        raise ValueError("Incomplete dispute coverage")
    report = dict(changed_branch_grades=gap, distinct_disputes=int(diffs.uid.nunique()),
                  branch_counts=diffs.label.value_counts().to_dict(), by_rule={})
    for rule, codes in [("strict",""), ("punctuation","F"), ("review","FA"),
                        ("review_inclusive","FADU"), ("loose",None)]:
        part = strict.copy()
        for row in diffs.itertuples():
            if part.at[row.trial,row.column] != row.strict:
                raise ValueError("Inconsistent key")
            part.at[row.trial,row.column] = row.loose if codes is None else int(row.label in codes)
        if codes is None and (part[COLUMNS]!=loose[COLUMNS]).to_numpy().any():
            raise ValueError("Dispute recovery failed")
        stats = estimates(part)
        report["by_rule"][rule] = stats
        output = stats["metrics"]
        print(reader, rule, "positive", stats["positive"], "reply minus naming",
              [round(x*100,2) for x in [output["reply_minus_naming"]["point"],
                                         *output["reply_minus_naming"]["ci95"]]])
    return report


if __name__ == "__main__":
    adjudicated = unblind("temporal_review.json")
    results = {model: contrast(model, adjudicated) for model in ("llama", "qwen")}
    (ROOT / "runs/review/development/contrasts.json").write_text(
        json.dumps(results, allow_nan=False, indent=2), encoding="utf-8")
