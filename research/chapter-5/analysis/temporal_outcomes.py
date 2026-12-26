"""Collect full temporal treatment contrasts, by reader and scoring convention."""
import argparse
import json
from pathlib import Path

import pandas as pd
import controls


ROOT = Path(__file__).resolve().parents[1]


def assess(member, rule, root=ROOT):
    frame = controls.load_controls(member, rule, root=root)
    result = controls.contrasts(frame, n_boot=2000)
    folder = root / "runs/contrasts"
    folder.mkdir(parents=True, exist_ok=True)
    suffix = "" if rule == "strict" else "-loose"
    (folder / f"{member}{suffix}.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    full = result["by_evidence"]["both"]
    print(member, rule, "family-weighted, both visible", flush=True)
    for key in ("different", "same", "same_minus_different"):
        stats = full[key]["paired"]
        def interval(name):
            s = stats[name]
            return [round(100*x, 2) for x in [s["point"], *s["ci95"]]]
        print(key, "reply minus naming both", interval("reply_minus_both_named"),
              "reply minus reminder", interval("reply_minus_reminder"), flush=True)
    return result


def masks(member, root=ROOT):
    path = root / "runs/development" / member
    file = pd.read_parquet(path / "outcomes.parquet")
    primary = file[file.rule == "strict"].copy()
    loose = file[file.rule == "loose"].set_index("trial")
    primary["loose_helps"] = primary.trial.map(loose.helps)
    primary["class_changed"] = primary.helps.ne(primary.loose_helps)
    # These are exact chat identities, including the system message and records.
    by_input = primary.groupby("pid")
    mixed = by_input.helps.nunique().gt(1)
    primary["conflicting"] = primary.pid.map(mixed)
    primary["reused"] = primary.pid.map(by_input.size().gt(1))
    primary["positive_family"] = primary.family.where(primary.helps == 1)
    primary["harmed_family"] = primary.family.where(primary.harm == 1)
    grouped = primary.groupby(["evidence", "same"])
    masks = grouped.agg(families=("family","nunique"), states=("trial","size"),
                        unique_inputs=("pid","nunique"), reused_rows=("reused","sum"),
                        conflicting_rows=("conflicting","sum"), helped=("helps","sum"),
                        positive_families=("positive_family","nunique"), harmed=("harm","sum"),
                        harmed_families=("harmed_family","nunique"),
                        matcher_changes=("class_changed","sum"), loose_helped=("loose_helps","sum"),
                        direct=("direct_accuracy","mean"), resolved=("clarified_accuracy","mean"),
                        reply=("reply_accuracy","mean"), reminder=("reminder_accuracy","mean"))
    (root / "runs/contrasts").mkdir(parents=True, exist_ok=True)
    masks.to_csv(root / "runs/contrasts" / f"{member}-masks.csv")
    print(member, "of", len(primary), "states", int(primary.class_changed.sum()),
          "changed benefit label under loose scoring.", int(mixed.sum()),
          "distinct chats have competing benefit labels, covering",
          int(primary.conflicting.sum()), "rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readers", nargs="*", default=["qwen", "llama"])
    args = parser.parse_args()
    for reader in args.readers:
        masks(reader)
        for convention in ("strict", "loose"):
            assess(reader, convention)
