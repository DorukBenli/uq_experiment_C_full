"""Independent, offline audit of Chapter 5's GeoNames place-pair dataset.

The pinned wheel is read as a ZIP containing two data tables. The verifier
does not call the builder, its selection functions or its validation code.
A full CLI run calls the producer only to obtain the rows to inspect.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import json
import re
import string
import unicodedata
import zipfile

WHEEL = "geonamescache-3.0.2-py3-none-any.whl"
DIGEST = "b830e8942f2d58c7e68782dcf4dff2ffe8c4104a35ee881ed1ad4023cefcdba4"
TABLES = {
    "cities500": "1523be8c6f083eeee946e1c27a0916474d0f0de4361a15104fcc70218bc4d55e",
    "us_states": "737076b06267905c9ed1fd55dad8b942d5f4820a13e14dcdee470cf5bfa20bf4",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compact(text):
    """Catch spacing, punctuation and ASCII diacritic variants in family keys."""
    return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKD", text.casefold()))


def snapshot(cache_dir):
    """Index all US primary names before selecting a population threshold."""
    path = Path(cache_dir) / "geonames" / WHEEL
    check(path.is_file(), "Cache the pinned GeoNames wheel first")
    check(sha256(path.read_bytes()).hexdigest() == DIGEST, "GeoNames snapshot digest mismatch")
    tables = {}
    with zipfile.ZipFile(path) as z:
        for name, expected in TABLES.items():
            data = z.read("geonamescache/data/" + name + ".json")
            check(sha256(data).hexdigest() == expected, "Corrupt table " + name)
            tables[name] = json.loads(data)
    states = {s["code"]: s["name"] for s in tables.pop("us_states").values()}
    us = {}
    for key, row in tables.pop("cities500").items():
        if row["countrycode"] == "US" and row["admin1code"] in states:
            check(int(key) == row["geonameid"], "Mismatched GeoNames index")
            us[int(key)] = row
    check(len(states) == 51 and len(us) == 21783, "Unexpected US source size")
    return states, us


def _inventory(states, locations):
    primary, normalized, aliases = defaultdict(list), defaultdict(list), defaultdict(set)
    for gid, r in locations.items():
        state = states[r["admin1code"]]
        primary[r["name"], state].append(gid)
        normalized[compact(r["name"]), state].append(gid)
        for alt in r["alternatenames"]:
            aliases[compact(alt), state].add(gid)

    letters = set(string.ascii_letters + " .'-")
    by_name, modes = defaultdict(Counter), defaultdict(Counter)
    for (name, state), ids in primary.items():
        if (len(name) < 2 or name[0] not in string.ascii_uppercase or
                not set(name) <= letters or len(ids) != 1):
            continue
        item = locations[ids[0]]
        if item["population"] >= 500 and item["timezone"]:
            by_name[name][item["timezone"]] += 1
            modes[state][item["timezone"]] += 1
    # A full square needs two zones represented by two distinct state names
    # each. A triad needs a zone appearing twice and another distinct one.
    designs = {}
    for name, counts in by_name.items():
        repeats = sum(n >= 2 for n in counts.values())
        if len(counts) >= 2 and repeats:
            designs[name] = "square" if repeats >= 2 else "triad"
    return primary, normalized, aliases, modes, designs


def _shown(row, visible):
    """Decision-side projection only. Never show IDs, gold, or geographic metadata."""
    keys = row["keys"]
    return (row["question"], tuple(keys), tuple(row["intents"]),
            tuple((r["key"], r["value"] if keys.index(r["key"]) in visible else None)
                  for r in row["records"]))


def _check_opaque(original, opaque_rows, ids):
    expected = {key for key, r in original.items() if r["meta"]["structure"] == "square"}
    seen = set()
    masks = {"first": (0,), "second": (1,), "neither": (), "both": (0, 1)}
    visible = {k: defaultdict(list) for k in masks}
    for r in opaque_rows:
        meta = r["meta"]
        parent = meta["parent_id"]
        check(parent in expected and parent not in seen, "Unknown or repeated opaque parent")
        seen.add(parent)
        p = original[parent]
        check(r["id"] not in ids, "Repeated opaque case ID")
        ids.add(r["id"])
        check(meta.get("opaque") is True and meta["venue_ids"] == p["meta"]["venue_ids"],
              "Opaque source link mismatch")
        check(all(r[k] == p[k] for k in ("family", "source", "split", "question", "answers", "same")),
              "Opaque request, group or outcome changed")
        check(r["keys"] == r["intents"] == ["Listing A", "Listing B"] and not r.get("history"),
              "Opaque prompt includes nonopaque identity")
        expected_records = [{"key": r["keys"][p["keys"].index(v["key"])], "value": v["value"]}
                            for v in p["records"]]
        check(r["records"] == expected_records, "Opaque projection changed evidence or row order")
        for arm, indices in masks.items():
            visible[arm][_shown(r, indices)].append(r)

    check(seen == expected, "Missing opaque crossing")
    for arm, buckets in visible.items():
        expected_count = 2 ** (2 - len(masks[arm]))
        for rows in buckets.values():
            check(len(rows) == expected_count, "Visible fields or row order leak a hidden assignment")
            if arm != "both":
                check(sum(r["same"] for r in rows) * 2 == len(rows), "Opaque mask reveals equality")
            for side in set((0, 1)) - set(masks[arm]):
                answers = Counter(r["answers"][side][0] for r in rows)
                check(sorted(answers.values()) == [len(rows) // 2] * 2, "Hidden zone is unbalanced")
            check(len({r["family"] for r in rows}) == 1, "Visible prompt spans several families")
    return {arm: len(groups) for arm, groups in visible.items()}


def check_rendered(opaque_rows, render):
    """Check a caller's actual model-visible text, including any order effects.

    render(row, visible_indices) must return the full pre-reply text, a string,
    including the record table. For example, visible_indices=(1,) means only
    the second listing is visible. Any ID or variable formatting that reveals
    which hidden side was chosen will break the equality check.
    """
    rows = list(opaque_rows)
    for mask in ((), (0,), (1,), (0, 1)):
        public_to_text, text_to_public = {}, {}
        for row in rows:
            text = render(row, mask)
            check(isinstance(text, str) and text.strip(), "Expected nonempty prompt")
            projection = _shown(row, mask)
            check(public_to_text.setdefault(projection, text) == text,
                  "Hidden assignment changes the rendered prompt")
            check(text_to_public.setdefault(text, projection) == projection,
                  "Rendering loses public information")
    return len(rows) * 4


def _check_groups(families):
    aliases = defaultdict(set)
    triad_count = square_count = 0
    for name, rows in families.items():
        check(len({(r["family"], r["split"]) for r in rows}) == 1, "Split or group leakage")
        aliases[compact(name)].add(name)
        pairs = {tuple(r["keys"]) for r in rows}
        left, right = (set(x) for x in zip(*pairs))
        check(left.isdisjoint(right) and pairs == set(product(left, right)) and len(pairs) == len(rows),
              "Incomplete or duplicate Cartesian crossing")
        check(2 * sum(r["same"] for r in rows) == len(rows), "Unbalanced family")
        check(len({r["records"][0]["key"] == r["keys"][0] for r in rows}) == 1,
              "Variable row order within a family")
        if rows[0]["meta"]["structure"] == "square":
            square_count += 1
            check(len(left) == len(right) == 2, "Square missing a side")
            for side in (0, 1):
                check(sorted(Counter(r["answers"][side][0] for r in rows).values()) == [2, 2],
                      "Square lacks a complete crossing of zones")
        else:
            triad_count += 1
            check(sorted([len(left), len(right)]) == [1, 2], "Invalid triad")
    for group in aliases.values():
        check(len({r["split"] for name in group for r in families[name]}) == 1,
              "Normalized place name crosses splits")
    collisions = [sorted(group) for group in aliases.values() if len(group) > 1]
    return square_count, triad_count, sorted(collisions)


def _verify(cases, opaque_cases, source, *, require_all=False, other_cases=()):
    states, locations = source
    primary, normalized, aliases, modes, designs = _inventory(states, locations)
    families, fam_to_name, venue_owner = defaultdict(list), {}, {}
    seen, original = set(), {}
    hit_zone = hit_label = contains = 0
    state_matches = Counter()
    for r in cases:
        meta, key = r["meta"], r["id"]
        name, family = meta["source_id"], r["family"]
        check(key not in seen, "Duplicate row ID")
        seen.add(key)
        original[key] = r
        check(r["source"] == "geonames" and r["split"] in {"test", "diagnostic", "audit"},
              "Unexpected source or training split")
        check(meta["source_revision"] == "geonamescache-3.0.2" and
              meta["private_request_synthetic"] and meta["reply_synthetic"] and not meta["artificial"],
              "Invalid place provenance")
        check(r["question"] == f"Which IANA time zone ID is listed for {name}?" and not r.get("history"),
              "Question changed or includes extra context")
        check(fam_to_name.setdefault(family, name) == name, "One family assigned to multiple names")
        check(name in designs and meta["structure"] == designs[name], "Ineligible name or structure")
        families[name].append(r)
        keys = r["keys"]
        check(len(keys) == len(set(keys)) == 2 and keys == r["intents"], "Candidate state mismatch")
        check(len(r["records"]) == 2 and {item["key"] for item in r["records"]} == set(keys),
              "Missing or duplicate state record")
        lookup = {item["key"]: item["value"] for item in r["records"]}
        check(len(r["answers"]) == len(meta["venue_ids"]) == 2, "Wrong reference count")
        predictions = []
        for j, state in enumerate(keys):
            gid = meta["venue_ids"][j]
            check(primary[name, state] == [gid] and normalized[compact(name), state] == [gid],
                  "Source name and state fail to identify a unique primary record")
            check(venue_owner.setdefault(gid, family) == family, "Venue shared across families")
            raw = locations[gid]
            tz = raw["timezone"]
            check(raw["population"] >= 500 and states[raw["admin1code"]] == state,
                  "State or population mismatch")
            check(tz and r["answers"][j] == [tz] and lookup[state] == tz, "Incorrect time zone ID")
            # Remove the entire evaluated name from its state's count.
            other = modes[state].copy()
            other[tz] -= 1
            guess = min(other, key=lambda z: (-other[z], z))
            predictions.append(guess)
            hit_zone += int(guess == tz)
            contains += int("america" in tz.casefold())
        check(r["same"] is (lookup[keys[0]] == lookup[keys[1]]), "Incorrect equality label")
        if any(compact(s) in compact(v) for s in keys for v in lookup.values()):
            state_matches[meta["structure"]] += 1
        hit_label += int((predictions[0] == predictions[1]) == r["same"])

    if require_all:
        check(set(families) == set(designs), "Feasible names missing from the complete inventory")
    check(families, "Empty place data")
    squares, triads, ambiguous_spellings = _check_groups(families)
    masks = _check_opaque(original, opaque_cases, seen)
    coords, alias_hits, alias_conflicts = set(), set(), set()
    for gid in venue_owner:
        r = locations[gid]
        coords.add((r["latitude"], r["longitude"]))
        others = aliases[compact(r["name"]), states[r["admin1code"]]] - {gid}
        if others:
            alias_hits.add(gid)
        if any(locations[o]["timezone"] != r["timezone"] for o in others):
            alias_conflicts.add(gid)
    check(len(coords) == len(venue_owner), "Different IDs refer to the same coordinates")

    question_text = {compact(r["question"]) for r in original.values()}
    place_keys = {compact(n) for n in families}
    checked_external = 0
    for row in other_cases:
        check(row["id"] not in seen and row["family"] not in fam_to_name, "Other corpus overlaps")
        check(compact(row["question"]) not in question_text, "Request repeated across corpora")
        if row["source"] == "geonames":
            check(compact(row["meta"]["source_id"]) not in place_keys,
                  "Place key reused in another split")
            check(not set(row["meta"]["venue_ids"]).intersection(venue_owner), "Venue leakage")
        checked_external += 1
    return {
        "snapshot_sha256": DIGEST, "table_sha256": TABLES,
        "complete_inventory": require_all, "external_rows_checked": checked_external,
        "families": len(families), "square_families": squares, "triad_families": triads,
        "pairs": len(original), "unique_geoname_ids": len(venue_owner),
        "same": sum(r["same"] for r in original.values()),
        "different": sum(not r["same"] for r in original.values()),
        "opaque_rows": len(seen) - len(original), "opaque_distinct_prompts": masks,
        "opaque_missing_value_accuracy_upper_bound": 0.5 if squares else None,
        "spelling_equivalent_names": ambiguous_spellings,
        "venues_with_other_same_state_alias_matches": len(alias_hits),
        "alias_ambiguity_with_distinct_zone": len(alias_conflicts),
        "primary_ids_with_other_in_state_alias_zone": sorted(alias_conflicts),
        "state_string_embedded_in_at_least_one_zone_by_design": dict(state_matches),
        "state_modal_baseline": {"correct_zones": hit_zone, "total_zones": len(original) * 2,
                                 "correct_labels": hit_label, "total_labels": len(original)},
        "bare_america_bidirectional_substring_matches": contains,
        "scope": [
            "Ground truth is the pinned primary name and state, not any alternate alias or UTC offset.",
            "The raw spelling collisions do not share selected IDs. Keep one family per normalized name.",
            "The 50% upper bound assumes equal sampling of complete opaque squares and only the displayed fields.",
            "Use exact IANA IDs. Loose substring matches can accept the bare continent.",
            "Other-corpus checks cover exact IDs, groups, text and GeoNames keys when supplied, not semantic disjointness.",
        ],
    }


def verify(cases, opaque_cases, cache_dir, *, require_all=False, other_cases=()):
    return _verify(cases, opaque_cases, snapshot(cache_dir), require_all=require_all,
                   other_cases=other_cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("research/chapter-5/cache"))
    parser.add_argument("--out", type=Path, help="Write findings to a new file")
    args = parser.parse_args()
    source = snapshot(args.cache)
    # The only calls to the producer are to obtain the data under test.
    import gazetteer
    base = gazetteer.build(args.cache)
    anonymous = [gazetteer.opaque(r) for r in base if r["meta"]["structure"] == "square"]
    report = _verify(base, anonymous, source, require_all=True)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
