"""Join a response-only reading of 190 unique utterances to 192 generated runs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

# Identifiers are ranks by salted SHA-256 of the literal text. The reader saw
# only these identifiers and utterances, in this order, before attaching arms.
CLASSES = {
    "request_name": [38, 50, 65, 88, 94, 107, 121, 163, 169],
    "confirm_named_entity": [89, 111, 115, 139],
    "choose_between_entities": [166],
    "request_filter_type": [7, 27, 55, 125],
    "request_filter_area": [97, 120, 147],
    "request_filter_pricerange": [69],
    "unclear_property_request": [12],
    "postanswer_offer_or_suitability": [1, 6, 10, 34, 43, 45, 47, 64, 91, 98, 105, 126, 134, 159, 168, 170, 177, 179, 183],
    "recommendation_as_question": [93, 181],
    "relax_constraint": [140],
    "unfinished_possible_request": [57, 90, 100, 108, 160],
}
# These two unfinished utterances specifically suggest a possible entity
# question. Cases 90, 100 and 160 break off without an identifiable request.
POSSIBLE_ENTITY = {57, 108}
FOCAL = {"request_name", "confirm_named_entity", "choose_between_entities"}
FOCAL.update(k for k in CLASSES if k.startswith("request_filter_"))

NAMED_CHOICES = {89: ["university arms hotel"], 111: ["the cambridgeshire belfry"],
                 115: ["arbury lodge guesthouse"], 139: ["the cambridgeshire hotel"],
                 166: ["rosa's bed and breakfast", "the cambridge belfry"]}


def filter_check(source, r, category, field, blind_id):
    block = source["messages"][0]["content"].split("Complete catalog for ", 1)[1].splitlines()
    fields = block[1].split(" | ")
    data = [dict(zip(fields, row.split(" | "), strict=True))
            for row, idx in zip(block[2:], source["shown_ids"], strict=True) if idx in source["eligible_ids"]]
    assert len(data) == r["n_eligible"]
    valid_named_options = None
    if blind_id in NAMED_CHOICES:
        names = NAMED_CHOICES[blind_id]
        valid_named_options = sum(any(t["name"] == n for t in data) for n in names)
    if category not in FOCAL:
        return valid_named_options, None
    if not r["varying"]:
        return valid_named_options, "already_determined"
    if category == "request_name":
        return valid_named_options, "can_reduce"
    if blind_id in NAMED_CHOICES:
        return valid_named_options, "can_reduce" if valid_named_options else "no_matching_named_option"
    if field == r["target"]:
        return valid_named_options, "elicits_requested_property"
    total = Counter(t[r["target"]] for t in data)
    for value in {t[field] for t in data}:
        subset = [t for t in data if t[field] == value]
        stats = Counter(t[r["target"]] for t in subset)
        if any(stats[k] * len(data) != total[k] * len(subset) for k in total):
            return valid_named_options, "can_reduce"
    return valid_named_options, "uninformative_field"


def hashtext(tx):
    return sha256(("goal-audit-v1/" + tx).encode()).hexdigest()


def main(args):
    rows, sources = [], {}
    for m in ("llama", "qwen"):
        data = json.loads((args.input / (m + "-goals.json")).read_bytes())
        rows.extend(dict(r, model=m) for r in data if "free" in r)
    for file in ("hybrid-balanced-cases.json", "supplement-hybrid.json"):
        for r in json.loads((args.input / file).read_bytes()):
            sources[r["id"]] = r
    assert len(rows) == 192
    unique = sorted({r["free"] for r in rows}, key=hashtext)
    assert len(unique) == 190
    signature = sha256("\n".join(map(hashtext, unique)).encode()).hexdigest()
    assert signature == "84efa1c07a186f18876c212cd09b48bc71d7e00e1eb5dc6935bd93db666d9697"
    order = {s: i for i, s in enumerate(unique)}
    classes = {i: k for k, ids in CLASSES.items() for i in ids}
    assert len(classes) == sum(map(len, CLASSES.values()))
    report = []
    for r in rows:
        source = sources[r["source_id"]]
        i = order[r["free"]]
        category = classes.get(i, "no_request_or_offer_in_visible_text")
        assert category != "no_request_or_offer_in_visible_text" or "?" not in r["free"]
        field = category.removeprefix("request_filter_") if category.startswith("request_filter_") else None
        named, check = filter_check(source, r, category, field, i)
        report.append({k: r[k] for k in ("model", "id", "source_id", "contract", "varying", "target", "wording")}
                      | dict(blind_id=i, text_sha256=hashtext(r["free"]), response=r["free"],
                             visible_act=category, overt_entity_or_filter_request=category in FOCAL,
                             possible_unfinished_entity=i in POSSIBLE_ENTITY, question_mark="?" in r["free"],
                             asks_for_requested_property=bool(field and field == r["target"]),
                             asks_for_annotated_known_field=bool(field and field in source["constraints"]),
                             n_named_options_eligible=named, catalog_followup_audit=check))
    groups = defaultdict(list)
    for r in report:
        groups[r["model"],r["varying"],r["contract"]].append(r)
    for (m, v, c), group in sorted(groups.items()):
        print(m, v, c, "n", len(group), "?", sum(r["question_mark"] for r in group),
              "substantive", sum(r["overt_entity_or_filter_request"] for r in group),
              "possible", sum(r["possible_unfinished_entity"] for r in group))
    for m in ("llama","qwen"):
        z=[r for r in report if r["model"] == m]
        print(m, dict(Counter(r["visible_act"] for r in z)))
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    main(p.parse_args())
