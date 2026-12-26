"""Build immutable prompts, private keys and a split ledger, before inference.

No feature or outcome enters sampling, splitting, ordering or matching. Run
from the repository, or pass reconstructed objects to freeze() in Colab.
"""
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
import argparse
import json
import unicodedata

from dialogues import MASKS, canonical, digest, public_view, render

ROOT = Path(__file__).resolve().parent
FOLDS = 5
SALT = "chapter5/dec26/v1"
ARM_NAMES = ("direct", "single0", "single1", "reply0", "reply1", "both_named", "reminder")


def require(value, message):
    if not value:
        raise ValueError(message)


def compact(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


def dump(path, rows):
    value = sha256()
    with path.open("wb") as output:
        for row in rows:
            chunk = (canonical(row) + "\n").encode()
            output.write(chunk)
            value.update(chunk)
    return value.hexdigest()


def read(path):
    with path.open(encoding="utf8") as fp:
        return [json.loads(s) for s in fp]


def temporal_inventory(rows):
    excluded = json.loads((ROOT / "temporal_exclusions.json").read_text(encoding="utf8"))
    bad = set(excluded["excluded"])
    ids = {r["meta"]["source_id"] for r in rows}
    strict = {r["meta"]["source_id"] for r in rows if not r["meta"]["primary_eligible"]}
    require(len(bad) == 136 and strict <= bad <= ids, "Unrecognized temporal exclusion")
    result = []
    for r in rows:
        m = r["meta"]
        # Keep one orientation per year pair across every counterfactual. This
        # prevents the shared anchor from always being the first option.
        flip = int(digest([SALT, m["pair_id"], "orientation"])[0], 16) % 2
        fields = {k: list(reversed(r[k])) if flip else r[k] for k in ("keys", "intents", "answers")}
        result.append({**r, **fields, "meta": {**m, "screened": m["source_id"] not in bad}})
    return result


def place_inventory(rows):
    # Four pairs of names differ only in whitespace. Keep one spelling. Prefer
    # a complete crossing, then use a reproducible hash independent of the models.
    choices = defaultdict(set)
    for row in rows:
        meta = row["meta"]
        name = meta["source_id"]
        choices[compact(name)].add((meta["structure"] != "square", digest([SALT, name]), name))
    keep = {min(options)[-1] for options in choices.values()}
    removed = sorted({r["meta"]["source_id"] for r in rows} - keep)
    return [r for r in rows if r["meta"]["source_id"] in keep], removed


def masked_variants(rows):
    """Label the same records anonymously, concealing strong identity clues.

    A four-location family supplies AA, AB, BA and BB. A three-location family
    supplies AA, AB around one fixed anchor. In triples, test exact balance
    only with the anchor or neither entry visible. Both orientations are kept
    in the inventory, and the nonanchor partial view is a separate diagnostic.
    """
    from gazetteer import opaque
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"]].append(r)
    variants = []
    for family, group in sorted(groups.items()):
        if len(group) == 4:
            require(all(r["meta"]["structure"] == "square" for r in group), "Not a square")
            variants.extend(opaque(r) for r in group)
            continue
        require(len(group) == 2, "A triple must supply two comparisons")
        a, b = group
        common = set(a["keys"]) & set(b["keys"])
        require(len(common) == 1 and a["question"] == b["question"], "Missing shared anchor")
        anchor = next(iter(common))
        side = int(digest([SALT, "anchor", family])[0], 16) % 2
        reverse = int(digest([SALT, "table", family])[0], 16) % 2
        for row in group:
            first = row["keys"].index(anchor) ^ side
            order = [first, 1 - first]
            labels = ["Listing A", "Listing B"]
            answers = [row["answers"][i] for i in order]
            values = {r["key"]: r["value"] for r in row["records"]}
            records = [dict(key=k, value=values[row["keys"][i]]) for k, i in zip(labels, order)]
            if reverse:
                records.reverse()
            m = row["meta"]
            meta = {**m, "opaque": True, "parent_id": row["id"], "anchor_index": side,
                    "venue_ids": [m["venue_ids"][i] for i in order]}
            variants.append({**row, "id": row["id"] + "-opaque", "keys": labels,
                             "intents": labels, "answers": answers, "records": records, "meta": meta})
    return variants


def allocate(rows, seed=SALT):
    """Five folds of whole temporal components balanced by eligible IDs."""
    ids, clear = defaultdict(set), defaultdict(set)
    for row in rows:
        if row["split"] != "development":
            continue
        family, meta = row["family"], row["meta"]
        ids[family].add(meta["source_id"])
        if meta["screened"]:
            clear[family].add(meta["source_id"])
    order = sorted(ids, key=lambda f: (-len(clear[f]), -len(ids[f]), digest([seed, f])))
    counts, sizes, result = Counter(), Counter(), {}
    for family in order:
        fold = min(range(FOLDS), key=lambda k: (counts[k], sizes[k], digest([seed, family, k])))
        result[family] = fold
        counts[fold] += len(clear[family])
        sizes[fold] += len(ids[family])
    require(min(counts.values()) > 0 and len(counts) == FOLDS, "Thin fold")
    return result, [counts[k] for k in range(FOLDS)]


def section(r):
    m = r["meta"]
    if r["source"] == "situated":
        return "temporal" if m["screened"] else "temporal_flagged"
    suffix = "_opaque" if m.get("opaque") else "_named"
    if r["source"] == "geonames":
        return "place_" + m["structure"] + suffix
    if r["source"] in ("sgd", "multiwoz"):
        return r["source"] + suffix
    return r["source"]


def check_inventory(rows):
    ids, members, owners, prompts, known = set(), {}, {}, {}, {}
    for r in rows:
        q, f, s = r["question"], r["family"], r["source"]
        require(r["id"] not in ids, "Repeated case ID")
        ids.add(r["id"])
        require(members.setdefault(f, (s, r["split"])) == (s, r["split"]), "Family leakage")
        require(len(r["answers"]) == len(r["intents"]) == 2 and all(r["answers"]), "Missing target")
        require(len(set(map(compact, r["intents"]))) == 2, "Duplicate readings")
        require(r["split"] == {"situated": "development", "multiwoz": "diagnostic"}.get(s, "test"),
                "Invalid source role")
        if r["records"]:
            records = {v["key"]: v["value"] for v in r["records"]}
            require(len(records) == len(r["records"]) and r["keys"] == r["intents"], "Bad keys")
            a, b = [records[k] for k in r["keys"]]
            require(a in r["answers"][0] and b in r["answers"][1], "Bad record lookup")
            require((a == b) == r["same"], "Bad binding")
        else:
            require(s == "ambigqa" and not r["keys"], "Unexpected missing evidence")
        for question in [q] + (r["intents"] if s == "ambigqa" else []):
            name = compact(question)
            require(prompts.setdefault(name, f) == f, f"Duplicate request: {s} {f}")
        for location in r["meta"].get("venue_ids", []):
            require(owners.setdefault(str(location), f) == f, "Location crosses families")
        if s in ("situated", "ambigqa"):
            parent = str(r["meta"]["source_id"])
            require(known.setdefault(parent, f) == f, "Shared Natural Questions parent")
    return {"unique_ids": len(ids), "families": len(members), "location_ids": len(owners),
            "distinct_qa_parents": len(known), "normalized_request_keys": len(prompts)}


def masks(row):
    return MASKS if row["records"] else {"closed": ()}


def visible_id(view):
    return {name: digest(msg) for name, msg in render(view).items()}


def matched_kind(row, name):
    """Conditions where an identical visible input has both hidden labels."""
    m = row["meta"]
    if name in {"both", "closed"}:
        return None
    if row["source"] == "situated":
        return "years"
    if not m.get("opaque"):
        return None
    if m.get("structure") == "square":
        return "square"
    if name == "hidden":
        return "triple_neither"
    if name == ("left", "right")[m["anchor_index"]]:
        return "triple_anchor"
    return None


def inventory(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[section(r)].append(r)
    result = {}
    for key, cases in sorted(groups.items()):
        first = cases[0]
        result[key] = dict(
            split=first["split"], families=len({x["family"] for x in cases}),
            requests=len({compact(x["question"]) for x in cases}),
            pairs=len(cases), same=sum(x["same"] for x in cases),
            different=sum(not x["same"] for x in cases),
            interpretations=len({(x["question"], option) for x in cases for option in x["intents"]}),
            unique_answer_sets=len({tuple(sorted(a)) for x in cases for a in x["answers"]}),
            location_ids=len({i for x in cases for i in x["meta"].get("venue_ids", [])}),
            human_replies_to_private_request=0, evidence=list(masks(first)),
            source_reference=first["meta"].get("source_revision", first["meta"].get("revision")),
            license=first["meta"].get("license"),
        )
    return result


def one_key(row, name, fold, trial, matched):
    """The reader never imports this table. Joins are performed after prediction."""
    m = row["meta"]
    value = dict(
        trial=trial, case=row["id"], family=row["family"], source=row["source"],
        section=section(row), split=row["split"], fold=fold, evidence=name,
        same=row["same"], answers=row["answers"], exact_match_pair=matched,
        parent=m.get("source_id", m.get("episode")),
        binding=m.get("binding", "source"), artificial=m.get("artificial", False),
        primary=m.get("screened", True), review_flags=m.get("review_flags", []),
        property=m.get("target"), domain=m.get("domain"),
        target_type=("boolean" if all(g[0] in {"yes", "no"} for g in row["answers"])
                     else "nonboolean"),
    )
    return value


def compile_prompts(rows, folds, folder):
    prompts, owners, links, keys = {}, {}, [], []
    matched, by_mask = defaultdict(list), defaultdict(set)
    group_stats = defaultdict(set)
    for r in sorted(rows, key=lambda r: r["id"]):
        f = r["family"]
        for name, shown in masks(r).items():
            view = public_view(r, shown)
            messages = render(view)
            msg_ids = {}
            for arm, history in messages.items():
                require(history[-1]["role"] == "user", "Unfinished history")
                pid = digest(history)
                require(owners.setdefault(pid, f) == f, "Same model input across families")
                require(prompts.setdefault(pid, history) == history, "Conflicting prompt")
                msg_ids[arm] = pid
            uid = digest([SALT, r["id"], name])
            kind = matched_kind(r, name)
            if kind:
                matched[kind, section(r), name, msg_ids["direct"]].append((r["same"], msg_ids))
            links.append(dict(trial=uid, **msg_ids))
            keys.append(one_key(r, name, folds.get(f), uid, kind))
            by_mask[section(r) + "/" + name].add(msg_ids["direct"])
            group_stats[section(r), name, r["same"]].add(f)

    # On every matched partial display, even a perfect classifier of the
    # displayed text is at chance on answer agreement. All seven arms must
    # also be identical in language across hidden worlds.
    balance = Counter()
    for (kind, label, name, pid), items in matched.items():
        require(sum(1 if same else -1 for same, _ in items) == 0, "Unbalanced hidden assignment")
        require(all(ids == items[0][1] for _, ids in items), "Hidden information in a prompt")
        balance["/".join([label, name, kind])] += 1

    # The trial table contains identifiers only. It never enters tokenization.
    links.sort(key=lambda r: r["trial"])
    keys.sort(key=lambda r: r["trial"])
    require(len(set(k["trial"] for k in keys)) == len(keys), "Duplicate trial ID")
    hashes = {
        "inputs.jsonl": dump(folder / "inputs.jsonl",
                             (dict(pid=k, messages=prompts[k]) for k in sorted(prompts))),
        "comparisons.jsonl": dump(folder / "comparisons.jsonl", links),
        "gold.jsonl": dump(folder / "gold.jsonl", keys),
        "provenance.jsonl": dump(folder / "provenance.jsonl", sorted(rows, key=lambda r: r["id"])),
    }
    return dict(
        sha256=hashes, trials=len(keys), unique_inputs=len(prompts),
        unique_decisions=len({r["direct"] for r in links}),
        direct_by_source_view={k: len(v) for k, v in sorted(by_mask.items())},
        balanced_identical_prompt_groups=dict(sorted(balance.items())),
        family_ceiling_by_source_view={f"{s}/{m}/{'same' if a else 'different'}": len(v)
                                       for (s, m, a), v in sorted(group_stats.items())},
        family_ceiling_note=("Pre-inference bounds on independent positive families, not expected "
                             "positive counts. Zero correct single responses preclude any gain."),
    )


def freeze(temporal_rows, venue_rows, place_rows, transfer_rows, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    temporal = temporal_inventory(temporal_rows)
    places, removed = place_inventory(place_rows)
    anonymous = masked_variants(places + venue_rows)
    rows = temporal + venue_rows + places + anonymous + transfer_rows
    check = check_inventory(rows)
    folds, counts = allocate(temporal)
    details = compile_prompts(rows, folds, folder)
    summary = dict(
        version="c5-evidence-1", salt=SALT, checks=check, inventory=inventory(rows),
        temporal_folds=counts, dropped_spelling_variants=removed,
        fold_sha256=digest(folds), exposure="Original pilot rows unavailable",
        estimated_human_replies=0, **details,
    )
    summary["signature"] = digest(summary)
    (folder / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                     sort_keys=True) + "\n", encoding="utf8", newline="\n")
    return summary


def audit_files(folder):
    folder = Path(folder)
    summary = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    require(digest({k: v for k, v in summary.items() if k != "signature"}) == summary["signature"],
            "Changed manifest")
    for name, expected in summary["sha256"].items():
        with (folder / name).open("rb") as fp:
            hasher = sha256()
            for chunk in iter(lambda: fp.read(2 ** 20), b""):
                hasher.update(chunk)
        require(hasher.hexdigest() == expected, "Checksum failed for " + name)
    return summary


def build(cache_dir, out, cached_venues=False):
    import temporal, transfer, gazetteer
    time_rows = temporal.build(cache_dir)
    if cached_venues:
        venues = read(Path(cache_dir) / "catalogue" / "cases.jsonl")
    else:
        if (ROOT / "c5_catalogue.py").is_file():
            import c5_catalogue as catalogue
        else:
            import catalogue
        venues = catalogue.build(cache_dir)
    require(digest(venues) == "16b4b7c55e5b0b3164d0e7bd8db5f1c40ce3da06fae27f33d7a3ba99d6a46d9c",
            "Unexpected venue snapshot")
    return freeze(time_rows + temporal.complements(time_rows), venues, gazetteer.build(cache_dir),
                  transfer.build(cache_dir), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT.parent / "cache")
    p.add_argument("--out", type=Path, default=ROOT.parent / "build")
    p.add_argument("--cached-venues", action="store_true")
    args = p.parse_args()
    build(args.cache, args.out, args.cached_venues)
    result = audit_files(args.out)
    print("Manifest", result["signature"])
    print("Decisions", result["unique_decisions"], "of", result["trials"], "matched views")
    for k, v in result["inventory"].items():
        print(k, v["families"], "families,", v["pairs"], "comparisons")
