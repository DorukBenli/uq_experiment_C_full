"""Apply content-review exclusions to frozen venue rankings.

The 339-group original cohort remains available. One same-turn delegation and
eight other histories were flagged in the pre-outcome reading. Repeat the
comparisons without these histories. No estimator is fit here.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import pandas as pd

import evaluation


ROOT = Path(__file__).resolve().parents[1]


def exclusions(root=ROOT):
    notes = json.loads((root/"data/catalogue_content.json").read_bytes())
    if sha256((root/"build/catalogue-review.jsonl").read_bytes()).hexdigest()!=notes["deck"]:
        raise ValueError("Catalogue audit source changed")
    rows = [r for r in notes["flags"] if r["flag"]!="interpretation_note"]
    direct = {r["family"] for r in rows if r["flag"]=="same_turn_delegation"}
    conservative = {r["family"] for r in rows}
    if len(direct)!=1 or len(conservative)!=9:
        raise ValueError("Unexpected size of pre-outcome flags")
    return {"original":set(),"no_delegation":direct,"conservative":conservative}


def analyze(member, panel_seed=None, root=ROOT):
    groups = exclusions(root)
    if panel_seed:
        folder = root / "runs/panel_fits/external" / str(panel_seed) / member
        methods = ["E3","E3_L24","outputs","entropy","generated_specification","given_specification",
                   "generated_all_outputs","generated_all_combined","given_all_outputs","given_all_combined"]
    else:
        folder = root / "runs/transfer" / member
        methods = ["E3","E3_L24","outputs","entropy","combined","branch_disagreement"]
    df = pd.read_parquet(folder/"predictions.parquet")
    data = df[df.section.isin(["sgd_named","sgd_opaque"])]
    items = []
    for section, part in data.groupby("section"):
        if part.family.nunique()!=339 or not groups["conservative"].issubset(set(part.family)):
            raise ValueError("Unexpected venue cohort")
        for exclusion, omitted in groups.items():
            keep = part.loc[~part.family.isin(omitted)]
            for mask, subset in [("all",keep),("both",keep[keep.evidence=="both"])]:
                report = evaluation.evaluate(subset,methods,n_boot=1000)
                for key, stat in report["methods"].items():
                    row = dict(reader=member,section=section,sampling_seed=panel_seed,
                               subset=exclusion,mask=mask,method=key,
                               families=subset.family.nunique(),states=len(subset))
                    for metric in ("benefit_auc","fixability_auc","accuracy"):
                        row[metric] = stat[metric]["point"]
                        row[metric+"_lo"], row[metric+"_hi"] = stat[metric]["ci95"]
                    items.append(row)
    results = pd.DataFrame(items)
    results.to_csv(folder/"venue-exclusions.csv",index=False)
    print(results[(results.method=="E3") & (results["mask"]=="all")][
        ["reader","section","subset","families","benefit_auc","fixability_auc","accuracy"]]
        .round(4).to_string(index=False))
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("member",choices=("llama","qwen"))
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    analyze(args.member,args.seed)
