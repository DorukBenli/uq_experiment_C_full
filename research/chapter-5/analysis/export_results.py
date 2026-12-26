"""Export aggregate Chapter 5 tables from verified run directories, without any refit.

CSV rows keep each model, cohort, decision rule, access condition and seed
separate. Predictions, raw text, individual model weights and respondent IDs
remain inside the local runs tree. Run again after copying new bundles.
"""
from collections import defaultdict
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
READERS = ("llama", "qwen")
SEEDS = (20261221, 20261222, 20261223)
QUEUES = ("development", "transfer", "diagnostic", "flagged", "omit_dev")
PANELS = ("main", "external")
MEASURES = ("benefit_auc", "fixability_auc", "accuracy", "accuracy_vs_random",
            "ask_fraction", "selected_fixes", "selected_harms", "accuracy_minus_matched",
            "matched_accuracy", "extra_fix_contribution", "avoided_harm_contribution")


def read(file):
    return json.loads(Path(file).read_bytes())


def add_measure(dst, key, obj):
    if isinstance(obj, dict) and "point" in obj:
        dst[key] = obj["point"]
        dst[key+"_lo"], dst[key+"_hi"] = obj.get("ci95", [None,None])
        dst[key+"_draws"] = obj.get("valid_boot")


def collect(sets, label, report, detail=False, **header):
    if not report.get("methods"):
        return
    support, evaluation = report["support"], report["coverage"]
    basic = dict(**header, weighting=report["weighting"], states=evaluation["used_rows"],
                 groups=evaluation["used_groups"], dropped=evaluation["dropped_rows"])
    for key, values in support.items():
        row = dict(**basic, slice=key)
        row.update({k:v for k,v in values.items() if not isinstance(v,(list,dict)) and k not in row})
        if detail:
            sets[label+"-support"].append(row)
    for kind in ("methods","controls","paired"):
        for method, values in report[kind].items():
            row = dict(**basic, estimate=kind, reference=report["reference"] if kind=="paired" else "",
                       method=method)
            for field in MEASURES:
                add_measure(row, field, values.get(field))
            for key in ("raw_fixes","raw_harms"):
                if key in values:
                    row[key] = values[key]
            sets[label].append(row)
            if detail and kind=="methods":
                for name, fraction in values.get("above_median",{}).items():
                    flag = dict(**basic, method=method, slice=name)
                    add_measure(flag,"above_median",fraction)
                    sets[label+"-flags"].append(flag)


def primary_tables(sets, runs):
    for queue in QUEUES:
        for reader in READERS:
            work = runs / queue / reader
            folder = (runs/"fits"/reader) if queue=="development" else work
            head = dict(cohort=queue, reader=reader)
            file = work / "greedy_summary.json"
            if file.is_file():
                info = read(file)
                levels = info.pop("prompts_by_level")
                sets["greedy-costs"].append(dict(**head, **info,
                    **{k+"_prompts":v for k,v in levels.items()}))
            for table in ("knowledge","base-rates","bindings"):
                file = work / (table+".csv")
                if file.exists():
                    data = pd.read_csv(file)
                    for row in data.to_dict(orient="records"):
                        sets[table].append(dict(**head,**row))
            for file in sorted((folder/"metrics").glob("*.json")):
                section, scope = file.stem.rsplit("-",1)
                collect(sets,"primary",read(file),detail=scope=="all",**head,
                        section=section, condition=scope)
            for label in ("layer-slices","binding-deltas","venue-exclusions"):
                infile = folder / (label+".csv")
                if infile.exists():
                    for row in pd.read_csv(infile).to_dict(orient="records"):
                        sets[label].append({**head, **row})
            file = runs/"sensitivity"/queue/reader/"estimates.json"
            if file.exists():
                for k,v in read(file).items():
                    source,matcher,protocol,scope = k.split("/")
                    collect(sets,"sensitivity",v,**head,section=source,matcher=matcher,
                            target=protocol,condition=scope)
                rates = pd.read_csv(file.parent/"rates.csv")
                sets["sensitivity-rates"].extend(dict(**head,**row) for row in rates.to_dict(orient="records"))


def transfer_tables(sets, runs):
    for reader in READERS:
        for variant in ("fresh","archived"):
            file = runs/"replay"/reader/("report-"+variant+".json")
            if file.exists():
                data = read(file)
                collect(sets,"replay",data,reader=reader,choices=variant)
                sets["replay-support"].append(dict(reader=reader,choices=variant,**data["branch_counts"]))
    for panel in PANELS:
        folder = runs/"component_audit"/panel
        if (folder/"stability.csv").exists():
            sets["stability"].extend(pd.read_csv(folder/"stability.csv").to_dict(orient="records"))
        for seed in SEEDS:
            for table,label in [("summary","sea-terms"),("generator","clarifications")]:
                path=folder/str(seed)/(table+".csv")
                if path.exists():
                    sets[label].extend(pd.read_csv(path).to_dict(orient="records"))
            for reader in READERS:
                file = runs/"panel_fits"/panel/str(seed)/reader/"metrics.json"
                if not file.exists():
                    continue
                report = read(file)
                context = dict(panel=panel,seed=seed,reader=reader)
                venue = file.parent / "venue-exclusions.csv"
                if venue.exists():
                    sets["matched-venues"].extend(pd.read_csv(venue).to_dict(orient="records"))
                for name, stats in report["reports"].items():
                    section, scope = name.split("/",1)
                    major = scope in ("common","generated","given")
                    collect(sets,"matched",stats,**context,section=section,
                            condition=scope,detail=major)
                for name,support in report["strata"].items():
                    section, scope = name.split("/",1)
                    sets["matched-cells"].append(dict(**context,section=section,condition=scope,**support))
                for section, interval in report["sep"]["family_bootstrap_auroc"].items():
                    row = dict(**context, section=section)
                    for title, value in interval.items():
                        add_measure(row, title, value)
                    sets["sep"].append(row)


def outcomes(sets, runs):
    for member in READERS:
        for rule, suffix in [("strict",""),("loose","-loose")]:
            file = runs/"contrasts"/(member+suffix+".json")
            if not file.exists():
                continue
            for mask, info in read(file)["by_evidence"].items():
                for comparison in ("same", "different","same_minus_different"):
                    details = info[comparison]
                    if not details:
                        continue
                    for kind in ("arms","paired"):
                        for name,val in details[kind].items():
                            record=dict(reader=member, rule=rule, visibility=mask, comparison=comparison,
                                        families=details["families"], quantity=name)
                            add_measure(record,"accuracy_or_difference",val)
                            sets["temporal-arms"].append(record)
    file = runs/"review/development/contrasts.json"
    if file.exists():
        for member, summary in read(file).items():
            for rule, report in summary["by_rule"].items():
                row = dict(reader=member,rule=rule,**{k:v for k,v in report.items() if k!="metrics"})
                for key,value in report["metrics"].items():
                    add_measure(row, key,value)
                sets["dispute-sensitivity"].append(row)


def export(root=ROOT):
    runs, folder = root/"runs", root/"tables"
    sets = defaultdict(list)
    primary_tables(sets, runs)
    transfer_tables(sets, runs)
    outcomes(sets, runs)
    folder.mkdir(exist_ok=True)
    for name, rows in sorted(sets.items()):
        part = pd.DataFrame(rows)
        if part.empty:
            continue
        file = folder/(name+".csv")
        data = part.to_csv(index=False, float_format="%.9g", lineterminator="\n")
        changed = not file.exists() or data != file.read_text(encoding="utf-8")
        if changed:
            file.write_bytes(data.encode("utf-8"))
        print(name,len(part), "rows", "updated" if changed else "unchanged")
    return sets


if __name__=="__main__":
    export()
