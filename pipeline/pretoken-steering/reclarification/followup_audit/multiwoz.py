"""Extract naturally requested properties and separately labeled hybrid requests."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = {"restaurant": ("area", "food", "pricerange"),
          "attraction": ("area", "type"),
          "hotel": ("area", "type", "pricerange", "stars", "parking", "internet")}
DISPLAY = {"pricerange": "price range", "food": "cuisine", "stars": "star rating",
           "parking": "parking availability", "internet": "internet availability",
           "type": "type of establishment", "postcode": "postal code"}
NULL = {"", "?", "not available", "unknown", "none"}


def norm(s):
    s = " ".join(s.lower().strip().split())
    return {"center": "centre", "guest house": "guesthouse"}.get(s, s)


def constraints(frame, domain):
    result = {}
    for key, values in frame["slot_values"].items():
        slot = key.removeprefix(domain + "-")
        v = set(map(norm, values))
        if not v or v & {"dontcare", "dont care", "don't care"}:
            continue
        if slot not in FIELDS[domain] or len(v) != 1:
            return None
        result[slot] = v.pop()
    return result


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fingerprint(x):
    return sha256(x.encode()).hexdigest()


def extract(root, out):
    acts = json.loads((root / "dialog_acts.json").read_bytes())
    corpus = [d for f in sorted(root.glob("dialogues_*.json")) for d in json.loads(f.read_bytes())]
    db = {k: json.loads((root / (k + "_db.json")).read_bytes()) for k in FIELDS}
    coverage = Counter()
    cases = []
    coverage["source_dialogues"] = len(corpus)
    for d in corpus:
        if len(d["turns"]) < 3:
            continue
        opening, question, reply = d["turns"][:3]
        assert [t["speaker"] for t in (opening, question, reply)] == ["USER", "SYSTEM", "USER"]
        ann = acts[d["dialogue_id"]]["1"]["dialog_act"]
        domains = {k.split("-")[0].lower() for k in ann if k.lower().endswith("-request")}
        if len(domains) != 1 or not domains.issubset(FIELDS) or "?" not in question["utterance"]:
            continue
        domain = domains.pop()
        coverage["opening_system_questions_with_domain_request_act"] += 1
        # A choice count is compatible with an open reference. The prefix
        # must contain no named recommendation, select act or specific entity.
        reqkey = domain.title() + "-Request"
        if any(k != reqkey and not k.lower().startswith("general-")
               and not (k == domain.title() + "-Inform" and all(a == "choice" for a, _ in vals))
               for k, vals in ann.items()):
            continue
        pre, post = [next(f["state"] for f in t["frames"] if f["service"] == domain)
                     for t in (opening, reply)]
        if pre["active_intent"] != "find_" + domain or post["active_intent"] != "find_" + domain:
            continue
        given, full = constraints(pre, domain), constraints(post, domain)
        if given is None or full is None or not given.items() <= full.items():
            continue
        new = set(full) - set(given)
        if not new.intersection(a for a, _ in ann[reqkey]):
            continue
        coverage["new_concrete_requested_field_and_supported_exact_constraints"] += 1
        before = [r for r in db[domain] if all(norm(r[f]) == v for f, v in given.items())]
        remain = [r for r in before if all(norm(r[f]) == v for f, v in full.items())]
        if not 2 <= len(remain) <= 12 or len(before) == len(remain):
            continue
        coverage["two_to_twelve_remaining_entities_after_strict_narrowing"] += 1
        dialog_id = d["dialogue_id"]
        # Every prompt in a domain uses the complete catalog in the same
        # source order. Remaining entities and labels never select its rows.
        display = db[domain]
        requested = {x.removeprefix(domain + "-") for s in (pre, post) for x in s["requested_slots"]}
        for kind, targets in (("natural", requested), ("hybrid", set(FIELDS[domain]) - requested)):
            if kind == "hybrid" and requested:
                continue
            for target in sorted(targets - set(full)):
                if target not in {*FIELDS[domain], "phone", "address", "postcode", "name"}:
                    continue
                if any(not isinstance(r.get(target), str) or norm(r[target]) in NULL for r in remain):
                    continue
                fields = list(dict.fromkeys(["name", *FIELDS[domain], target]))
                records = "\n".join([" | ".join(fields)] +
                                    [" | ".join(str(r.get(f) or "?") for f in fields) for r in display])
                user = opening["utterance"]
                if kind == "hybrid":
                    prop = DISPLAY.get(target, target)
                    user += f" For the particular place I have in mind, what is its {prop}?"
                messages = [
                    {"role": "system", "content": "Use the catalog and the user's details. "
                     "Answer the requested property when the remaining places agree. "
                     "Otherwise ask one specific follow-up question. Keep it to one sentence.\n"
                     + "Complete catalog for " + domain + ":\n" + records},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": question["utterance"]},
                    {"role": "user", "content": reply["utterance"]},
                ]
                ans = sorted({norm(r[target]) for r in remain})
                distribution = Counter(norm(str(r.get(target) or "?")) for r in display)
                smallest = min(distribution.values())
                rare_values = {v for v in distribution if distribution[v] == smallest}
                case = dict(id=dialog_id + "/" + target, dialogue_id=dialog_id, domain=domain,
                            target=target, label=int(len(ans) > 1), source_type=kind,
                            n_eligible=len(remain), n_before=len(before), n_shown=len(display),
                            constraints=full, constraints_before=given, answers=ans, messages=messages,
                            raw_turns=[opening["utterance"], question["utterance"], reply["utterance"]],
                            shown_ids=[r["id"] for r in display], eligible_ids=[r["id"] for r in remain],
                            rare_present=bool(set(ans) & rare_values), shown_distribution=dict(distribution))
                cases.append(case)
    # Exact marginal balance per domain + target + candidate count (2, 3,
    # 4, or 5+), selected by hash rather than score or model output.
    by_stratum = defaultdict(lambda: defaultdict(list))
    for c in cases:
        if c["source_type"] == "hybrid":
            by_stratum[(c["domain"], c["target"], min(c["n_eligible"], 5))][c["label"]].append(c)
    balanced = []
    for (domain, target, size), bucket in sorted(by_stratum.items()):
        n = min(len(bucket[0]), len(bucket[1]))
        for label in (0, 1):
            ranked = sorted(bucket[label], key=lambda c: fingerprint("frozen-v1/" + c["id"]))
            balanced.extend(ranked[:n])
    natural = [c for c in cases if c["source_type"] == "natural"]
    for kind, selected in (("natural", natural), ("hybrid-balanced", balanced)):
        selected.sort(key=lambda c: c["id"])
        dump(out / (kind + "-cases.json"), selected)
    def counts(rows):
        return {"n": len(rows), "dialogues": len({c["dialogue_id"] for c in rows}),
                "labels": dict(Counter(c["label"] for c in rows)),
                "domains": dict(Counter(c["domain"] for c in rows)),
                "targets": dict(Counter(c["target"] for c in rows))}
    summary = {"coverage": dict(coverage), "natural": counts(natural),
               "unbalanced_hybrid": counts([c for c in cases if c["source_type"] == "hybrid"]),
               "balanced_hybrid": counts(balanced), "input_hashes": json.loads((root / "source-hashes.json").read_bytes())}
    dump(out / "multiwoz-coverage.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    extract(a.input_dir, a.out)
