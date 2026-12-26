"""Sensitivity of the original, frozen out-of-sample rankings to answer matching.

The model forecasts never change. Rescore the same raw answers with minor
typographic differences ignored and with the historical containment rule.
Compare replacement and dialogue gains as separate downstream outcomes.
"""
import argparse
import json
import re
import unicodedata
import pandas as pd

import evaluation
import observe
from observe import ROOT
import matching

METHODS = ["E3", "outputs", "combined", "entropy", "p_ask"]
FOLLOW = ["direct", "single0", "single1", "reply0", "reply1", "both_named", "reminder"]


def typography(value):
    value = unicodedata.normalize("NFKC", value.strip().lower())
    value = re.sub("[‑–—]", "-", value)
    return re.sub(r"[.,!;:]+$", "", " ".join(value.split()))


def rescore(build, queue, run):
    keys, links = observe.inputs(build, queue)
    raw = observe.greedy_rows(run)
    answers = {k: typography(v["text"]) for k,v in raw.items()}
    rows = []
    for key in keys:
        mapping = links[key["trial"]]
        responses = {arm: answers[mapping[arm]] for arm in FOLLOW if mapping[arm] in answers}
        refs = [[typography(s) or s for s in branch] for branch in key["answers"]]
        row = matching.measure(refs, responses, rule="strict")
        row.update(trial=key["trial"], pid=mapping["direct"], rule="typography")
        rows.append(row)
    return pd.DataFrame(rows)


def dialogue(rows):
    out = rows.copy()
    for j in (0,1):
        out[f"single{j}"] = out[f"reply{j}"]
    out["known"] = out.single0 + out.single1
    out["clarified_accuracy"] = out.known/2
    out["gain"] = out.clarified_accuracy - out.direct_accuracy
    out["helps"] = (out.gain>0).astype(int)
    out["harm"] = (out.gain<0).astype(int)
    return out


def results(queue, reader, root=ROOT, n_boot=1000):
    location = root / "runs" / queue / reader
    original = root / "runs/fits" / reader if queue=="development" else location
    folder = root / "runs/sensitivity" / queue / reader
    folder.mkdir(exist_ok=True, parents=True)
    raw = pd.read_parquet(location / "outcomes.parquet")
    strict = raw.loc[raw.rule=="strict"]
    pred = pd.read_parquet(original / "predictions.parquet")
    cols = ["trial","pid","family","section","same","evidence","binding",*METHODS]
    predicted = pred[cols].copy()
    predicted["strict_label"] = pred.helps
    adjusted = rescore(root / "build", queue, location)
    adjusted.to_parquet(folder / "typography.parquet", index=False)
    reports, rates = {}, []
    for rule, data in [("strict", strict), ("typography", adjusted), ("loose", raw[raw.rule=="loose"])]:
        data = data.drop(columns=[k for k in ["section","family","same","evidence","binding"] if k in data])
        work = predicted.merge(data, on=["trial","pid"], validate="one_to_one")
        if len(work)!=len(predicted):
            raise ValueError("The sensitivity comparisons differ in support")
        for section, part in work.groupby("section"):
            for (mask, same), subset in part.groupby(["evidence", "same"]):
                rates.append(dict(section=section, rule=rule, evidence=mask, same=same, trials=len(subset),
                    changed=int(subset.strict_label.ne(subset.helps).sum()), positive=int(subset.helps.sum()),
                    negative=int(subset.harm.sum()), direct=subset.direct_accuracy.mean(),
                    resolved=subset.clarified_accuracy.mean(), reply=subset.reply_accuracy.mean(),
                    both_named=subset.both_named_accuracy.mean(), reminder=subset.reminder_accuracy.mean()))
            sets = [("replacement", part)]
            if "reply0" in part and rule in {"strict","typography"}:
                sets.append(("appended", dialogue(part)))
            for target, sample in sets:
                scopes = [("all",sample)]
                if sample.evidence.nunique()>1:
                    scopes.append(("both",sample.loc[sample.evidence=="both"]))
                for scope, table in scopes:
                    if table.empty:
                        continue
                    name = "/".join((section,rule,target,scope))
                    # Save existing primary estimates as-is. Others resample identically.
                    if target=="replacement" and rule=="strict" and n_boot==1000:
                        report = json.loads((original/"metrics"/f"{section}-{scope}.json").read_bytes())
                    else:
                        report = evaluation.evaluate(table,METHODS,n_boot=n_boot)
                    reports[name] = report
                    auc = [report["methods"][k]["benefit_auc"]["point"] for k in METHODS]
                    print(reader, name, int(table.helps.sum()), "positive",
                          [None if v is None else round(v,4) for v in auc], flush=True)
        pd.DataFrame(rates).to_csv(folder/"rates.csv",index=False)
        (folder/"estimates.json").write_text(json.dumps(reports,allow_nan=False),encoding="utf-8")
    return reports


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue")
    parser.add_argument("reader",choices=["llama","qwen"])
    parser.add_argument("--n-boot", type=int,default=1000)
    args=parser.parse_args()
    results(args.queue,args.reader,n_boot=args.n_boot)
