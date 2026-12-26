"""Second implementation checking every selected case against official records.

Reads the builder's JSONL and the two pinned service archives. There is no
import from the extraction code and no access to any model output.
"""
from collections import Counter, defaultdict
from decimal import Decimal
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import re


def canon(v):
    return " ".join(str(v).strip().casefold().split())


def normalized_value(raw):
    x = canon(raw)
    if x in {"true", "yes"}:
        return "yes"
    if x in {"false", "no"}:
        return "no"
    if re.fullmatch(r"\d+(\.\d+)?", x):
        return format(Decimal(x).normalize(), "f")
    return {"center": "centre", "guest house": "guesthouse"}.get(x, x)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify(rows, cache_dir):
    expected = json.loads(Path(__file__).with_name("catalogue_sources.json").read_bytes())
    used, marked, boolean = {}, defaultdict(list), defaultdict(Counter)
    summary = {}
    for source in ("multiwoz", "sgd"):
        files = defaultdict(list)
        for row in rows:
            if row["source"] == source:
                files[row["meta"]["source_file"]].append(row)
        require(files, "Missing source")
        counts = Counter()
        with ZipFile(Path(cache_dir) / "catalogue" / (source + ".zip")) as archive:
            prefix = archive.namelist()[0]
            if source == "multiwoz":
                db = {d: json.loads(archive.read(prefix + "db/" + d + "_db.json"))
                      for d in ("hotel", "restaurant")}
                require(all({v["id"] for v in db[d]} == set(expected["prior_shown_ids"][d])
                            for d in db), "Previously displayed catalogue identifiers differ")
            for path, cases in sorted(files.items()):
                groups = {d["dialogue_id"]: d for d in json.loads(archive.read(prefix + path))}
                for row in cases:
                    m, family = row["meta"], row["family"]
                    turns = groups[m["dialogue_id"]]["turns"]
                    prior = turns[:m["source_turn"] + 1]
                    require(prior[-1]["speaker"] == "USER", "Missing pre-decision user turn")
                    require([t["utterance"] for t in prior] == m["raw_turns"], "Context mismatch")
                    history = row["history"]
                    require([t["role"] for t in history] ==
                            ["assistant" if t["speaker"] == "SYSTEM" else "user" for t in prior],
                            "Dialogue speaker mismatch")
                    require([t["content"] for t in history[:-1]] == m["raw_turns"][:-1]
                            and history[-1]["content"] == row["question"]
                            and row["question"].startswith(m["raw_turns"][-1].strip()),
                            "Augmented dialogue mismatch")
                    require(m["reply_synthetic"] and m["private_request_synthetic"],
                            "Incorrect provenance")
                    if source == "sgd":
                        require(row["split"] == "test" and not m["prior_venue_exposure"], "SGD split")
                        frames = turns[m["source_turn"] + 1]["frames"]
                        call, = [f for f in frames if f["service"] == m["service"]]
                        pool = call["service_results"]
                        require(call["service_call"]["parameters"] == m["params"], "Parameter provenance")
                        lookup = lambda v: v.get("hotel_name", v.get("place_name", v.get("restaurant_name")))
                    else:
                        require(row["split"] == "diagnostic" and m["prior_venue_exposure"], "MultiWOZ split")
                        require(m["dialogue_id"] not in expected["excluded_dialogues"], "Prior dialogue")
                        pool = db[m["domain"]]
                        lookup = lambda v: v["name"]
                    gold = []
                    require(len(row["keys"]) == len(row["answers"]) == len(row["records"]) == 2,
                            "Two distinct alternatives required")
                    for j, k in enumerate(row["keys"]):
                        matches = [v for v in pool if lookup(v) == k]
                        require(len(matches) == 1, "Duplicate or missing venue " + k)
                        original = matches[0]
                        for field, desired in m["params"].items():
                            require(field != m["target"] and
                                    normalized_value(original[field]) == normalized_value(desired),
                                    "Selection constraint mismatch")
                            counts["parameter_checks"] += 1
                        require(normalized_value(original[m["target"]]) == row["answers"][j][0],
                                "Reference answer mismatch")
                        records = [r for r in row["records"] if r["key"] == k]
                        require(len(records) == 1 and records[0]["value"] == row["answers"][j][0],
                                "Inconsistent display")
                        gold.append(normalized_value(original[m["target"]]))
                        if gold[-1] in {"yes", "no"}:
                            boolean[source, m["target"], j][row["same"], gold[-1]] += 1
                        identities = ["name:" + canon(k), "venue:" + m["venue_ids"][j]]
                        address = original.get("street_address", original.get("address"))
                        city = original.get("city", original.get("destination", original.get("location", "")))
                        if source == "multiwoz":
                            city = "Cambridge"
                            require(m["venue_ids"][j] == m["domain"] + ":" + original["id"], "Venue ID")
                        if address:
                            identities.append("address:" + canon(city) + "/" + canon(address))
                        number = original.get("phone_number", original.get("phone"))
                        if number:
                            identities.append("phone:" + re.sub(r"\D", "", number))
                        for token in identities:
                            require(used.setdefault(token, family) == family, "Cross-family venue")
                        counts["raw_answer_checks"] += 1
                    require(row["same"] == (gold[0] == gold[1]), "Label disagrees with source")
                    for token in ("dialogue:" + m["dialogue_id"], "text:" + canon(" ".join(m["raw_turns"])),
                                  "request:" + canon(row["question"])):
                        require(used.setdefault(token, family) == family, "Duplicate family")
                    marked[family].append(row)
                    counts["states"] += 1
        summary[source] = dict(counts)
    for (source, prop, side), counts in boolean.items():
        require(len(counts) == 4 and len(set(counts.values())) == 1, "Single-value leakage")
    transcripts = []
    for group in marked.values():
        a, b = group
        require(a["same"] != b["same"] and a["history"] == b["history"]
                and len(set(a["keys"]) | set(b["keys"])) == 3, "Broken matched anchors")
        transcripts.append(canon(re.sub(r"[^\w]+", " ", " ".join(a["meta"]["raw_turns"]))))
    near = 0
    for i, a in enumerate(transcripts):
        for b in transcripts[:i]:
            cmp = SequenceMatcher(a=a, b=b, autojunk=False)
            if cmp.real_quick_ratio() >= .90 and cmp.quick_ratio() >= .90 and cmp.ratio() >= .90:
                near += 1
    summary.update(
        families=len(marked),
        transcript_pairs_at_90pct_or_above=near,
        balanced_boolean_property_side_checks=len(boolean),
        source_sha256=sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"),
                                        ensure_ascii=False).encode()).hexdigest())
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    cases = list(map(json.loads, args.cases.read_text(encoding="utf8").splitlines()))
    summary = verify(cases, args.cache)
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
