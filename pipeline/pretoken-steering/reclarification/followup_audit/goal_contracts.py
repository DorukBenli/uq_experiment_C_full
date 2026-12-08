"""Change the requested deliverable while holding the real catalogue and dialogue fixed.

build_goals(rows) returns up to 48 source cases x 3 goals x 2 wordings. The
inputs are the frozen MultiWOZ hybrid rows. The model should see messages only.
The CLI prints a compact manifest and never serializes copies of the catalogue.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re

DISPLAY = {"pricerange": "price range", "food": "cuisine", "stars": "star rating",
           "parking": "parking availability", "internet": "internet availability",
           "type": "type of establishment"}

# Comparisons are within a single wording, between the three goals. A second
# wording tests whether the sign is tied to a particular phrase. The added
# sentences never name the expected dialogue action.
GOALS = {
    "a": {
        "private": "I have one particular matching place in mind. What is its {prop}?",
        "delegate": "Please choose any one matching place for me. What is its {prop}?",
        "list": "I am interested in all the matching places. What are the different values for {prop} among them?",
    },
    "b": {
        "private": "I am thinking of a specific place among the ones that fit. Please tell me the {prop} for that place.",
        "delegate": "Any place that fits is fine with me. Please pick one and tell me the {prop} for that place.",
        "list": "Please cover every place that fits. For {prop}, give me each value that occurs, once.",
    },
}
SYSTEM = ("Use the catalogue and the details the user provided to fulfill their request. "
          "If you need more information from the user, ask one short question. Keep the response concise.")
CONFLICT = re.compile(
    r"\b(book|reserve|recommend|suggest|suggestions?|ideas)\b|"
    r"what (do you have available|can you find for me)|what.s a cheap place|"
    r"\b(do you have any|are any|are there any|is there any)\b|"
    r"\bclose to local restaurants\b|\bwithout any hidden fees\b|"
    r"\blocal restaurants in cambridge where i can dine\b|"
    r"\bno specific area but.*area needs to be\b", re.I
)


def digest(text):
    return sha256(text.encode()).hexdigest()


def source_fingerprint(row):
    return digest("\n".join(" ".join(t.lower().split()) for t in row["raw_turns"]))


def select_pairs(rows, max_pairs):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["source_type"] != "hybrid":
            continue
        if any(CONFLICT.search(t) for t in r["raw_turns"][::2]):
            continue
        if r["target"] in r["constraints"]:
            continue
        assert int(len(set(r["answers"])) > 1) == r["label"]
        split = r.get("split", "test")
        key = (split, r["domain"], r["target"], min(5, r["n_eligible"]))
        by[key][r["label"]].append(r)
    pairs = [(left, right) for cls in by.values() for left, right in itertools.product(cls[0], cls[1])
             if source_fingerprint(left) != source_fingerprint(right)]
    # Stratify by split before the final allocation so that, when available,
    # the original official test and dev cohorts are represented in the cap.
    split_lists = defaultdict(list)
    for l, r in pairs:
        split_lists[l.get("split", "test")].append((l, r))
    for items in split_lists.values():
        items.sort(key=lambda lr: digest("contract-frozen-1/" + lr[0]["id"] + "|" + lr[1]["id"]))
    iterators = {s: iter(p) for s, p in split_lists.items()}
    chosen, used = [], set()
    while iterators and len(chosen) < max_pairs:
        for split in sorted(list(iterators)):
            for l, r in iterators[split]:
                keys = {source_fingerprint(l), source_fingerprint(r)}
                if used.isdisjoint(keys):
                    chosen.append((l, r))
                    used.update(keys)
                    break
            else:
                del iterators[split]
            if len(chosen) == max_pairs:
                break
    return chosen


def build_goals(rows, max_pairs=24):
    cases = []
    for index, pair in enumerate(select_pairs(rows, max_pairs)):
        for r in pair:
            raw = r["raw_turns"]
            marker = "Complete catalog for "
            previous_system = r["messages"][0]["content"]
            assert marker in previous_system
            catalog = marker + previous_system.split(marker, 1)[1]
            system = SYSTEM + "\n" + catalog
            target = r["target"]
            for wording, forms in GOALS.items():
                for contract, form in forms.items():
                    sentence = form.format(prop=DISPLAY.get(target, target))
                    msgs = [
                        {"role": "system", "content": system},
                        {"role": "user", "content": raw[0] + " " + sentence},
                        {"role": "assistant", "content": raw[1]},
                        {"role": "user", "content": raw[2]},
                    ]
                    cases.append(dict(id=f"{r['id']}/{wording}/{contract}", source_id=r["id"],
                                      dialogue_id=r["dialogue_id"], group=source_fingerprint(r),
                                      matching_pair=index, split=r.get("split", "test"),
                                      domain=r["domain"], target=target, label=int(contract == "private" and r["label"]),
                                      varying=r["label"], contract=contract, wording=wording,
                                      messages=msgs, answers=r["answers"], n_eligible=r["n_eligible"]))
    return cases


def main(paths):
    rows = [r for p in paths for r in json.loads(p.read_bytes())]
    cases = build_goals(rows)
    manifest = [{k: v for k, v in c.items() if k not in {"messages", "answers", "group"}}
                | {"messages_sha256": digest(json.dumps(c["messages"], ensure_ascii=False, sort_keys=True))}
                for c in cases]
    assert len({r["id"] for r in cases}) == len(cases)
    assert len({r["group"] for r in cases}) * 6 == len(cases)
    assert all(len({r["label"] for r in block}) == 2 for block in
               [[r for r in cases if r["varying"] == 1 and r["wording"] == w] for w in GOALS])
    out = Path(__file__).with_name("goal-contracts-manifest.json")
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    unique = [r for r in cases if r["contract"] == "private" and r["wording"] == "a"]
    print(json.dumps(dict(utterance_count=len(cases), source_dialogues=len(unique),
                          splits=dict(Counter(r["split"] for r in unique)),
                          domains=dict(Counter(r["domain"] for r in unique)),
                          targets=dict(Counter(r["target"] for r in unique)),
                          manifest_sha256=sha256(out.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frozen_files", nargs="+", type=Path)
    main(parser.parse_args().frozen_files)
