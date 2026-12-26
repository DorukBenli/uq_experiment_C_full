"""Build a blinded dispute deck. Keep outcomes and pairing keys in a separate file.

Read and classify the public deck before joining the key. The primary estimand
and models keep the exact-alias labels even after this sensitivity analysis.
"""
from collections import defaultdict, Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys

import pandas as pd
from observe import inputs, greedy_rows, ROOT
from prepare import read
import matching


def label(payload):
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def deck(queue, root=ROOT):
    build = root / "build"
    keys, links = inputs(build, queue)
    pids = {ids[a] for ids in links.values() for a in matching.CORE}
    chats = {r["pid"]: r["messages"] for r in read(build / "inputs.jsonl") if r["pid"] in pids}
    gold = {row["trial"]: row for row in keys}
    def records():
        for member in ("llama", "qwen"):
            results = greedy_rows(root / "runs" / queue / member)
            for trial, row in gold.items():
                ids = links[trial]
                output = {arm: results[ids[arm]]["text"] for arm in matching.BRANCHES if ids[arm] in results}
                question = chats[ids["direct"]][1]["content"].split("\n\nReference records")[0]
                intents = [chats[ids[f"single{i}"]][-1]["content"].split("\n\nReference records")[0]
                           for i in range(2)]
                yield dict(id=member + "/" + trial, outputs=output, question=question,
                           intents=intents, answers=row["answers"])
    folder = root / "runs/review" / queue
    folder.mkdir(parents=True, exist_ok=True)
    # Interleave roughly 1 agreement per 1,000 branch evaluations. The
    # project-specific shuffle is deterministic and separate from model seeds.
    public, linking = matching.dispute_panel(
        records(), salt=label([queue, "chapter-5/review/v1"]), control_fraction=.001)
    groups, key = {}, defaultdict(list)
    strata = defaultdict(set)
    for row in public:
        private = linking[row.pop("blind_id")]
        _, trial = private["id"].split("/")
        sample = gold[trial]
        uid = label(["inspect-v1", row])
        groups[uid] = row
        key[uid].append(private)
        if private["strict"] != private["loose"]:
            strata[sample["section"], sample["evidence"], sample["same"]].add(uid)
        else:
            strata["control", "", None].add(uid)
    jsonl(folder / "all-public.jsonl", (dict(uid=uid, **groups[uid]) for uid in sorted(groups)))
    jsonl(folder / "join-only.jsonl", (dict(uid=uid, links=key[uid]) for uid in sorted(groups)))
    full = set()
    for stratum, ids in sorted(strata.items()):
        print(stratum, len(ids))
        section, evidence, same = stratum
        if stratum[0] == "control":
            full.update(sorted(ids)[:48])
        elif section == "temporal" and evidence == "both" and same:
            full.update(ids)
        else:
            full.update(sorted(ids)[:24])
    jsonl(folder / "deck.jsonl", (dict(i=i, uid=k, **groups[k]) for i,k in enumerate(sorted(full))))
    print("blinded", len(public), "unique", len(groups), "selected", len(full),
          sha256((folder / "deck.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("queue", choices=["development", "transfer"])
    deck(args.parse_args().queue)
