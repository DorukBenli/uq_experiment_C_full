"""Allocate the expensive comparison without consulting model outcomes.

Select by family and visible-design stratum only. Keep all answer assignments
within a selected design. Each shared visible input gets one prediction, which
is reused for its latent worlds. Controls for supplied intents use separate
alternative prompts. Generated-intent methods never receive those alternatives.
"""
from pathlib import Path
from collections import defaultdict, Counter
import json
import argparse
import sys
from queues import ROOT, LOCK, ordered
from prepare import read, dump, audit_files, require
from dialogues import canonical, digest

SEEDS = (20261221, 20261222, 20261223)
VIEWS = ("both", "left", "right", "hidden")


def select_family(cases, levels, cap=None):
    ids = ordered(cases, "panel-design")
    for i, family in enumerate(ids[:cap]):
        if levels == "mixed":
            masks = [("both", "left", "both", "right", "hidden")[i % 5]]
        elif levels == "one":
            masks = [VIEWS[i % 4]]
        elif levels == "paired":
            masks = ["both", VIEWS[1 + i % 3]]
        elif levels in ("complete", "census"):
            masks = list(VIEWS)
        elif levels == "visible":
            masks = ["both"]
        else:
            raise ValueError(levels)
        group = cases[family]
        if levels != "census" and group[0]["source"] == "situated":
            # One question and one year pair per component, all four bindings.
            parent = ordered({r["parent"] for r in group}, "panel-parent")[0]
            select = [r for r in group if r["parent"] == parent]
            pair_id = ordered({r["pair_id"] for r in select}, "panel-pair")[0]
            group = [r for r in select if r["pair_id"] == pair_id]
        for r in group:
            if r["evidence"] in masks or r["evidence"] == "closed":
                yield r


def selection(build, spec):
    mappings = {r["id"]: r["meta"].get("pair_id") for r in read(build / "provenance.jsonl")}
    source = defaultdict(lambda: defaultdict(list))
    for r in read(build / "gold.jsonl"):
        source[r["section"]][r["family"]].append(
            {**{k: r[k] for k in ("trial", "section", "family", "source", "parent", "evidence")},
             "pair_id": mappings[r["case"]]})
    chosen = []
    for section, (levels, cap) in spec.items():
        if section == "pilot":
            ids = set(json.loads((build / "queues/pilot/trials.json").read_text()))
            group = {k: [r for r in v if r["trial"] in ids]
                     for k, v in source["temporal"].items() if any(r["trial"] in ids for r in v)}
        else:
            group = source[section]
        require(group and (cap is None or 1 <= cap <= len(group)), "Invalid panel cap")
        chosen.extend(select_family(group, levels, cap))
    require(len(chosen) == len({r["trial"] for r in chosen}), "Overlapping panel rules")
    return chosen


def build_panel(name, spec, build=ROOT / "build"):
    require(audit_files(build)["signature"] == LOCK, "Unexpected inputs")
    chosen = selection(build, spec)
    ids = {r["trial"] for r in chosen}
    linked = [r for r in read(build / "comparisons.jsonl") if r["trial"] in ids]
    branches = {}
    for r in linked:
        pair = [r["single0"], r["single1"]]
        require(branches.setdefault(r["direct"], pair) == pair, "Nonidentical supplied branches")
    need = set(branches) | {x for pair in branches.values() for x in pair}
    with (build / "inputs.jsonl").open(encoding="utf8") as fp:
        messages = {r["pid"]: r["messages"] for r in map(json.loads, fp) if r["pid"] in need}
    require(set(messages) == need, "Missing messages")
    lookup = {}
    family = {r["trial"]: (r["section"], r["family"]) for r in chosen}
    for r in linked:
        require(lookup.setdefault(r["direct"], family[r["trial"]]) == family[r["trial"]],
                "Aliased prompt outside family")
    folder = build / "panels" / name
    folder.mkdir(parents=True, exist_ok=True)
    spec = json.loads(json.dumps(spec))
    config = dict(source=LOCK, panel=name, specification=spec, trials=len(ids),
                  direct=len(branches), families=len(set(lookup.values())),
                  states_by_section=dict(Counter(r["section"] for r in chosen)),
                  direct_by_section=dict(Counter(x[0] for x in lookup.values())))
    if (folder / "plan.json").exists():
        saved = json.loads((folder / "plan.json").read_text())
        require(all(saved[k] == val for k,val in config.items()), "Panel name already in use")
    # The generated-intent stage can run with only visible.jsonl. No branch
    # messages, future replies, answer keys or arm metadata are in that file.
    config["visible"] = dump(folder / "visible.jsonl", (
        dict(pid=k, messages=messages[k]) for k in sorted(branches)))
    config["given"] = dump(folder / "given.jsonl", (
        dict(pid=k, alternatives=[messages[x] for x in branches[k]]) for k in sorted(branches)))
    config["trial_ids"] = dump(folder / "trial_ids.jsonl", (
        dict(trial=r["trial"],pid=r["direct"]) for r in sorted(linked,key=lambda a:a["trial"])))
    config["code"] = digest(config)
    (folder / "plan.json").write_bytes((canonical(config) + "\n").encode())
    return config


def inputs(name, *, supplied=False, build=ROOT / "build"):
    folder = build / "panels" / name
    cfg = json.loads((folder / "plan.json").read_text())
    require(cfg["source"] == LOCK and cfg["code"] == digest(
        {k: v for k,v in cfg.items() if k != "code"}), "Plan changed")
    file = "given" if supplied else "visible"
    field = "alternatives" if supplied else "messages"
    from hashlib import sha256
    path = folder / (file + ".jsonl")
    require(sha256(path.read_bytes()).hexdigest() == cfg[file], "Panel file changed")
    return {r["pid"]: r[field] for r in read(path)}


if __name__ == "__main__":
    print(build_panel("smoke", {"pilot": ("one", 16)}))
