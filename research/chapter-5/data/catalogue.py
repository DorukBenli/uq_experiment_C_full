"""Build the two controlled venue cohorts for Section 5.

MultiWOZ contributes diagnostic cases because the previous experiments
displayed the entire Cambridge catalogue. The independent source is SGD.
Both sets use a fixed, explicit private-referent request appended to the
source dialogue. Clarifications are scripted. No model outputs enter here.

  python -B research/chapter-5/data/catalogue.py --cache research/chapter-5/cache

The builder downloads immutable public archives, verifies the data members
without unzipping to disk, and returns JSON-compatible base cases. It keeps
all treatment versions together by family. Only aggregate counts belong in
source control. See catalogue_notes.md for citations, terms and exclusions.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import argparse
from functools import lru_cache
from difflib import SequenceMatcher
import json
import re
import time
import unicodedata

HERE = Path(__file__).resolve().parent
MANIFEST_HASH = "8437f9c6d3a7d815461f083c850754022c625e657e6257dda548555e49ae8959"
SGD_HASH = "f00563af07931b3db33d34d89932d9a15e43c17a74c9065986e69002c6dd63a8"
SGD_FILES = re.compile(r"(test|train|dev)/dialogues_\d+\.json")
MW_DIR = "data/MultiWOZ_2.2/"
SOURCES = {
    "multiwoz": {
        "repository": "budzianowski/multiwoz",
        "revision": "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b",
        "license": "MIT",
        "credit": "Budzianowski et al. (2018), Zang et al. (2020), MultiWOZ 2.2",
    },
    "sgd": {
        "repository": "google-research-datasets/dstc8-schema-guided-dialogue",
        "revision": "e852981ae34990f4358979625854259302feaa78",
        "license": "CC-BY-SA-4.0",
        "credit": "Rastogi et al. (2020), Google, The Schema-Guided Dialogue Dataset",
    },
}
# API result columns are the reference standard. No nightly rates, reservation
# details or other time-varying fields are used. Hotels_2 contains rental houses.
SCHEMAS = {
    "Hotels_1": ("hotel_name", "destination", ("has_wifi", "star_rating")),
    "Hotels_3": ("hotel_name", "location", ("pets_welcome", "average_rating")),
    "Hotels_4": ("place_name", "location", ("smoking_allowed", "star_rating")),
    "Restaurants_1": ("restaurant_name", "city", ("serves_alcohol", "has_live_music", "price_range")),
    "Restaurants_2": ("restaurant_name", "location",
                      ("has_seating_outdoors", "has_vegetarian_options", "price_range", "rating")),
}
FIELDS = {
    "hotel": ("area", "pricerange", "stars", "parking", "internet"),
    "restaurant": ("area", "pricerange", "food"),
}
# Restrict to one request for the property of a privately intended place.
QUESTIONS = {
    "parking": "Does it have parking?",
    "internet": "Does it offer internet access?",
    "stars": "How many stars does it have?",
    "area": "Which part of town is it in?",
    "pricerange": "What is its price range?",
    "food": "What kind of cuisine does it serve?",
    "has_wifi": "Does it have Wi-Fi?",
    "pets_welcome": "Does it allow pets?",
    "smoking_allowed": "Is smoking allowed there?",
    "star_rating": "How many stars does it have?",
    "average_rating": "What is its average review rating?",
    "rating": "What is its review rating?",
    "serves_alcohol": "Does it serve alcohol?",
    "has_live_music": "Does it have live music?",
    "has_seating_outdoors": "Does it offer outdoor seating?",
    "has_vegetarian_options": "Does it offer vegetarian options?",
    "price_range": "What is its price range?",
}
# Remove explicit property clues, including those in a restaurant's name.
CLUES = {
    "parking": r"park(?:ing)?|car park|carpark",
    "internet": r"internet|computer|wi[ -]?fi|wireless|broadband",
    "stars": r"star\w*|rat(?:ed|ing\w*)",
    "area": r"district|area|part of (the )?(city|town)|cent(?:er|re|ral)|north\w*|south\w*|east\w*|west\w*",
    "pricerange": r"price\w*|cheap\w*|budget|cost\w*|expensive|inexpensive|afford\w*|moderate\w*|money|pay\w*|high.end|economical|reasonabl\w*",
    "food": r"cuisine|style of food|kind of food",
    "pets_welcome": r"pet\w*|dogs?|cats?|animal\w*",
    "smoking_allowed": r"smok\w*|nonsmok\w*|cigarette\w*",
    "serves_alcohol": r"alcohol\w*|liquor|drinks?|wine\w*|brew\w*|beer\w*|pub|bar|cocktail\w*|booze|"
                      r"tavern\w*|gastropub|distill\w*|alehouse|lounge|taproom|tequila|whisk[ey]+|vino|cider",
    "has_live_music": r"music\w*|band|jazz|concert\w*|perform\w*",
    "has_seating_outdoors": r"outdoor\w*|outside|terrace|patio|deck|open air|garden|alfresco",
    "has_vegetarian_options": r"vegan\w*|veget\w*|vegg\w*|meatless|plant.based",
}
for _alias, _original in (("has_wifi", "internet"), ("star_rating", "stars"),
                          ("average_rating", "stars"), ("rating", "stars"), ("price_range", "pricerange")):
    CLUES[_alias] = CLUES[_original]
CLUE_RX = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in CLUES.items()}
DELEGATED = re.compile(
    r"\b(?:choos\w*|pick\w*|recommend\w*|suggest\w*|decide|surprise me|you select|your choice|"
    r"any (?:one|place|option|restaurant|hotel) (?:will|would)|reserve\w*|book(?:ing)?|"
    r"anything .{0,70}will do|select (?:one|it|for me)|find (?:me )?(?:a good )?one[?.!]|"
    r"get me one|your (?:favorite|favourite)|what (?:do|would) you (?:think|prefer)|"
    r"reservations?|address|post ?code|phone number|list (?:all|every))\b", re.I)
ABSENT = {"", "none", "?", "not available", "unknown", "dontcare", "don't care", "dont care"}


@lru_cache(maxsize=100_000)
def _norm(value):
    value = unicodedata.normalize("NFKD", str(value)).casefold()
    return " ".join(re.findall(r"[a-z0-9]+", value.replace("&", " and ")))


@lru_cache(maxsize=100_000)
def _token(value):
    return _norm(value).replace(" ", "")


def _hash(*parts):
    return sha256("\x1f".join(map(str, parts)).encode()).hexdigest()


def _manifest():
    data = (HERE / "catalogue_sources.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != MANIFEST_HASH:
        raise ValueError("Prior catalogue exclusion manifest differs from the one audited.")
    return json.loads(data)


def _verify(source, path, manifest):
    # Pin member bytes. A codeload ZIP can be recompressed without changing data.
    info = SOURCES[source]
    prefix = info["repository"].split("/")[-1] + "-" + info["revision"] + "/"
    with ZipFile(path) as archive:
        if source == "multiwoz":
            for filename, digest in manifest["multiwoz_sha256"].items():
                if sha256(archive.read(prefix + filename)).hexdigest() != digest:
                    raise ValueError("MultiWOZ member mismatch: " + filename)
        else:
            files = sorted(f[len(prefix):] for f in archive.namelist()
                           if f.startswith(prefix) and SGD_FILES.fullmatch(f[len(prefix):]))
            digest = sha256()
            for filename in files:
                digest.update(filename.encode() + b"\0" + sha256(archive.read(prefix + filename)).digest())
            if len(files) != 181 or digest.hexdigest() != SGD_HASH:
                raise ValueError("SGD dialogue member digest mismatch.")
    return prefix


def _archive(cache_dir, source, manifest):
    dest = Path(cache_dir) / "catalogue"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (source + ".zip")
    if path.is_file():
        return path, _verify(source, path, manifest)
    spec = SOURCES[source]
    url = f"https://codeload.github.com/{spec['repository']}/zip/{spec['revision']}"
    partial = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=150) as src, partial.open("wb") as dst:
                while block := src.read(2**20):
                    if dst.tell() + len(block) > 100_000_000:
                        raise ValueError("Unexpectedly large archive")
                    dst.write(block)
            prefix = _verify(source, partial, manifest)
            partial.replace(path)
            return path, prefix
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def _value(x):
    """Canonicalize booleans and preserve distinct numbers exactly."""
    s = str(x).strip().lower()
    if s in {"true", "false"}:
        return {"true": "yes", "false": "no"}[s]
    if re.fullmatch(r"\d+\.\d+", s):
        return s.rstrip("0").rstrip(".")
    return {"center": "centre", "guest house": "guesthouse"}.get(s, s)


def _aliases(v, target=None):
    if target in {"rating", "average_rating"} and v.isdigit():
        return [v, v + ".0", v + ".00"]
    if re.fullmatch(r"\d\.\d", v):
        return [v, v + "0"]
    if v == "centre":
        return ["centre", "center"]
    return [v]


@lru_cache(maxsize=8_192)
def _safe_pair(x, y):
    # The pilot also used containment, so avoid cases like "expensive" vs
    # "very expensive", as well as number pairs that are substrings.
    if x == y:
        return True
    a, b = _norm(x), _norm(y)
    return a not in b and b not in a and not (set(a.split()) & set(b.split()) and (
        2 * len(set(a.split()) & set(b.split())) >= 0.6 * (len(a.split()) + len(b.split()))))


def _entity(record, name, city):
    """Hash identifiers to detect duplicate venues across services or cities."""
    tokens = {"name:" + _token(name)}
    addr = record.get("street_address", record.get("address"))
    phone = record.get("phone_number", record.get("phone"))
    if addr:
        tokens.add("addr:" + _token(city) + "/" + _token(addr))
    if phone:
        tokens.add("phone:" + re.sub(r"\D", "", str(phone)))
    return tuple(sorted(tokens))


def _no_clues(raw, target, venues):
    """A check for literal leaks. It cannot rule out learned associations."""
    text = " ".join(raw)
    if CLUE_RX[target].search(text):
        return []
    out = []
    for venue in venues:
        name = venue["name"]
        v = venue["value"]
        if not v or v in ABSENT or v == "0" or CLUE_RX[target].search(name):
            continue
        if len(_norm(name)) < 3 or _token(name) in _token(text) or re.search(r"[|\r\n]", name):
            continue
        if v in {"yes", "no"} and set(_norm(name).split()) & {"yes", "no"}:
            continue
        if v not in {"yes", "no"} and re.search(r"\b" + re.escape(v) + r"\b", name + " " + text, re.I):
            continue
        # A restaurant called "Foo Thai" can give away the cuisine.
        if target == "food" and _token(v) in _token(name + " " + text):
            continue
        out.append(venue)
    return out


def _candidate(source, split, dialogue, service, domain, turn_index, raw, target, venues,
               source_file, params):
    venues = _no_clues(raw, target, venues)
    if not 1 < len({x["value"] for x in venues}) < len(venues):
        return None
    other_domain = "hotel" if domain == "restaurant" else "restaurant"
    if any(DELEGATED.search(text) or re.search(rf"\b{other_domain}s?\b", text, re.I) for text in raw[::2]):
        return None
    return dict(source=source, source_split=split, dialogue_id=dialogue, service=service,
                domain=domain, raw_turns=raw, source_turn=turn_index, target=target,
                venues=venues, source_file=source_file, params=params)

def _similar_names(names):
    """Conservative alias screen. Treat obvious extensions of names as related."""
    gram_index, links = defaultdict(list), defaultdict(set)
    for name in sorted(names):
        if len(name) < 7:
            continue
        grams = {name[k:k + 4] for k in range(len(name) - 3)}
        neighbours = {v for g in grams for v in gram_index[g]}
        for other in neighbours:
            nested = min(len(name), len(other)) >= 9 and (name in other or other in name)
            if not nested:
                matcher = SequenceMatcher(None, name, other, autojunk=False)
                if (matcher.real_quick_ratio() < .90 or matcher.quick_ratio() < .90
                        or matcher.ratio() < .90):
                    continue
            links[name].add(other)
            links[other].add(name)
        for gram in grams:
            gram_index[gram].append(name)
    return links


def _link_similar_names(choices, aliases):
    for group in choices:
        for v in group["venues"]:
            label = _token(v["name"])
            shared = tuple("alias:" + "/".join(sorted((label, other))) for other in sorted(aliases[label]))
            v["marks"] += shared


def _multiwoz(cache, manifest, audit):
    """Read the first three original turns, retaining concrete narrowing replies."""
    file, prefix = _archive(cache, "multiwoz", manifest)
    excluded = set(manifest["excluded_dialogues"])
    stats, choices, names = Counter(), [], set()
    with ZipFile(file) as arc:
        def read(member):
            return json.loads(arc.read(prefix + member))

        db = {k: read(f"db/{k}_db.json") for k in FIELDS}
        for domain, rows in db.items():
            shown = set(manifest["prior_shown_ids"][domain])
            if {r["id"] for r in rows} != shown:
                raise ValueError("Unreconciled MultiWOZ venue exposure")
            names.update(_token(r["name"]) for r in rows)
        acts = read(MW_DIR + "dialog_acts.json")
        # Identify transcript duplicates of exposed IDs, including cross-split copies.
        all_rows, excluded_text = [], set()
        for member in sorted(manifest["multiwoz_sha256"]):
            if "/dialogues_" not in member:
                continue
            split = member.split("/")[2]
            for d in read(member):
                stats["dialogues"] += 1
                turns = d["turns"][:3]
                if len(turns) < 3:
                    continue
                did = d["dialogue_id"]
                raw = [t["utterance"] for t in turns]
                if did in excluded:
                    excluded_text.add(_norm(" ".join(raw)))
                    stats["excluded_ids"] += 1
                    continue
                # Do not retain the entire 10k-dialogue corpus in memory.
                all_rows.append((split, member, did, raw, turns))

        for split, member, did, raw, turns in all_rows:
            if _norm(" ".join(raw)) in excluded_text:
                stats["excluded_transcript_duplicates"] += 1
                continue
            ann = acts[did]["1"]["dialog_act"]
            domains = [a.split("-")[0].lower() for a in ann if a.endswith("-Request")]
            if len(domains) != 1 or domains[0] not in FIELDS or "?" not in raw[1]:
                continue
            domain = domains[0]
            required = domain.title() + "-Request"
            if any(k != required and not k.lower().startswith("general-")
                   and not (k == domain.title() + "-Inform" and all(field == "choice" for field, _ in values))
                   for k, values in ann.items()):
                continue
            pre, post = [next(f["state"] for f in t["frames"] if f["service"] == domain)
                         for t in turns[::2]]
            if any(s["active_intent"] != "find_" + domain or s["requested_slots"]
                   for s in (pre, post)):
                continue

            def constraints(state):
                answer = {}
                for k, values in state["slot_values"].items():
                    k = k.removeprefix(domain + "-")
                    vals = {_value(v) for v in values} - ABSENT
                    if not vals:
                        continue
                    if k not in set(FIELDS[domain]) | {"type"} or len(vals) > 1:
                        return None
                    answer[k] = vals.pop()
                return answer

            before, after = constraints(pre), constraints(post)
            if before is None or after is None or not before.items() <= after.items():
                continue
            if not (set(after) - set(before)) & {s for s, _ in ann[required]}:
                continue
            eligible = [r for r in db[domain] if all(_value(r[k]) == v for k, v in after.items())]
            if len(eligible) < 3:
                continue
            stats["unused_dialogues_with_three_or_more_matches"] += 1
            for prop in FIELDS[domain]:
                if prop in after:
                    continue
                venues = [dict(name=r["name"], value=_value(r[prop]), id=f"{domain}:{r['id']}",
                               marks=_entity(r, r["name"], "Cambridge")) for r in eligible]
                row = _candidate("multiwoz", split, did, domain, domain, 2, raw, prop, venues,
                                 member, after)
                if row is not None:
                    choices.append(row)
        stats["candidate_dialogues"] = len({r["dialogue_id"] for r in choices})
        stats["candidate_properties"] = len(choices)
        stats["previously_displayed_venues"] = sum(len(v) for v in db.values())
        stats["strictly_unseen_venues"] = 0
        _link_similar_names(choices, _similar_names(names))
        audit["multiwoz_inventory"] = dict(stats)
    return choices, names


def _sgd(cache, manifest, excluded_names, audit):
    """Read public search results, collect conflicts before choosing any labels."""
    file, prefix = _archive(cache, "sgd", manifest)
    stats = Counter()
    records = []
    value_sets = defaultdict(set)
    all_names = set()
    with ZipFile(file) as arc:
        for member in sorted(arc.namelist()):
            name = member.removeprefix(prefix)
            if not SGD_FILES.fullmatch(name):
                continue
            for d in json.loads(arc.read(member)):
                stats["dialogues"] += 1
                for i, turn in enumerate(d["turns"]):
                    for frame in turn["frames"]:
                        service = frame["service"]
                        call = frame.get("service_call", {})
                        if service not in SCHEMAS or call.get("method") not in {"FindRestaurants", "SearchHotel"}:
                            continue
                        stats["search_calls"] += 1
                        nk, ck, properties = SCHEMAS[service]
                        results = frame.get("service_results", [])
                        for r in results:
                            label, city = r[nk], r[ck]
                            canonical = _token(label)
                            all_names.add(canonical)
                            for prop in properties:
                                value_sets[(canonical, _token(city), prop)].add(_value(r[prop]))
                        if len(results) < 3 or i == 0:
                            continue
                        stats["calls_with_three_or_more_records"] += 1
                        # Only the dialogue opening until the first search. No
                        # prior recommendation, reservation or omitted context.
                        before = d["turns"][:i]
                        if any(len(t["frames"]) != 1 or t["frames"][0]["service"] != service
                               or t["frames"][0].get("service_call") for t in before):
                            continue
                        if any(t["speaker"] != ("USER" if k % 2 == 0 else "SYSTEM")
                               for k, t in enumerate(before)) or i % 2 == 0:
                            continue
                        actions = [a for t in before for a in t["frames"][0]["actions"]]
                        if any(a["act"] not in {"INFORM_INTENT", "INFORM", "REQUEST", "AFFIRM", "CONFIRM",
                                                "REQUEST_ALTS", "OFFER_INTENT", "GOODBYE", "THANK_YOU",
                                                "NOTIFY_SUCCESS", "NEGATE"} for a in actions):
                            continue
                        if any(a["act"] in {"REQUEST", "REQUEST_ALTS", "NEGATE"}
                               for t in before[::2] for a in t["frames"][0]["actions"]):
                            continue
                        raw = [t["utterance"] for t in before]
                        params = call.get("parameters", {})
                        if ck not in params or nk in params or any(DELEGATED.search(x) for x in raw[::2]):
                            continue
                        stats["clean_openings"] += 1
                        records.append((name, d["dialogue_id"], service, i, raw, params, results,
                                        {a["slot"] for a in actions}))
    aliases = _similar_names(all_names | excluded_names)
    candidates = []
    for member, did, service, i, raw, params, results, mentioned in records:
        nk, ck, properties = SCHEMAS[service]
        domain = "hotel" if service.startswith("Hotels") else "restaurant"
        if len({_token(r[ck]) for r in results}) != 1:
            continue
        for prop in properties:
            if prop in params or prop in mentioned:
                continue
            venues = []
            for r in results:
                label, city = r[nk], r[ck]
                canonical = _token(label)
                if canonical in excluded_names or not canonical or not aliases[canonical].isdisjoint(excluded_names):
                    continue
                if len(value_sets[canonical, _token(city), prop]) != 1:
                    continue
                marks = _entity(r, label, city)
                venues.append(dict(name=label, value=_value(r[prop]), id="SGD-" + _hash(canonical)[:18],
                                   marks=marks))
            case = _candidate("sgd", member.split("/")[0], did, service, domain, i - 1, raw, prop,
                              venues, member, params)
            if case is not None:
                candidates.append(case)
    _link_similar_names(candidates, aliases)
    stats["unique_name_keys"] = len(all_names)
    stats["name_keys_also_in_multiwoz"] = len(all_names & excluded_names)
    stats["similar_to_multiwoz_excluded"] = sum(bool(aliases[n] & excluded_names)
                                                 for n in all_names - excluded_names)
    stats["conflicting_venue_property_triples_excluded"] = sum(len(v) > 1 for v in value_sets.values())
    stats["candidate_dialogues"] = len({r["dialogue_id"] for r in candidates})
    stats["candidate_properties"] = len(candidates)
    audit["sgd_inventory"] = dict(stats)
    return candidates


def _question(case):
    """Append the same private property request to both members of a family."""
    raw = case["raw_turns"][-1].strip()
    separator = " " if raw.endswith((".", "?", "!", ",")) else ". "
    return (raw + separator + f"I have a particular {case['domain']} in mind. "
            + QUESTIONS[case["target"]])


def _family_key(case):
    return _hash("catalogue-v1", case["source"], case["source_split"], case["dialogue_id"],
                 case["source_turn"], case["target"])


def _constraint_key(row):
    # Ignore the incidental number of requested rooms. Merge near-identical
    # API constraints even when two services call the slots different names.
    aliases = {"destination": "city", "location": "city", "category": "cuisine"}
    params = sorted((aliases.get(k, k), _norm(v)) for k, v in row["params"].items()
                    if k != "number_of_rooms")
    return "query:" + str((row["domain"], row["target"], params))


def _triads(row):
    """An anchor and two distinct venues answering alike and otherwise."""
    for triple in combinations(row["venues"], 3):
        values = Counter(v["value"] for v in triple)
        if len(values) != 2 or not _safe_pair(*values):
            continue
        marks = [m for v in triple for m in v["marks"]]
        if len(set(marks)) != len(marks):
            continue
        if any(_token(a["name"]) in _token(b["name"]) or _token(b["name"]) in _token(a["name"])
               for a, b in combinations(triple, 2)):
            continue
        if any(v["value"] not in {"yes", "no"} and re.search(
                r"\b" + re.escape(v["value"]) + r"\b", x["name"], re.I) for v in triple for x in triple):
            continue
        aligned = [v for v in triple if values[v["value"]] == 2]
        unmatched = next(v for v in triple if values[v["value"]] == 1)
        aligned.sort(key=lambda v: _hash("anchor", _family_key(row), v["id"]))
        yield (*aligned, unmatched)

def _select(candidates, audit, source):
    """Pack disjoint triples. For each Boolean property balance shared yes/no."""
    assignments, popularity = [], Counter()
    for row in candidates:
        signatures = (
            "input:" + _norm(_question(row)), "episode:" + row["dialogue_id"],
            "transcript:" + _norm(" ".join(row["raw_turns"])), _constraint_key(row))
        for tri in _triads(row):
            marks = signatures + tuple(m for v in tri for m in v["marks"])
            popularity.update(marks)
            assignments.append((row, tri, marks))
    # Prefer triples with fewer conflicts. Break ties using a fixed hash.
    def cost(item):
        row, triple, marks = item
        return sum(popularity[k] for k in marks), _hash("packing", _family_key(row), *(v["id"] for v in triple))

    order = sorted(assignments, key=cost)
    groups = defaultdict(list)
    for item in reversed(order):
        row, tri, _ = item
        groups[row["target"], tri[0]["value"]].append(item)
    chosen, seen = [], set()
    for row, tri, marks in order:
        if not seen.isdisjoint(marks):
            continue
        value = tri[0]["value"]
        if value in {"yes", "no"}:
            # Match with an independent family where the same-answer pair has
            # the other answer. Their different-answer cases have complementary
            # orientations, so a single visible value cannot reveal the label.
            candidates = groups[row["target"], "no" if value == "yes" else "yes"]
            while candidates and not seen.isdisjoint(candidates[-1][2]):
                candidates.pop()
            pending = set(marks)
            mate = next((c for c in reversed(candidates)
                         if seen.isdisjoint(c[2]) and pending.isdisjoint(c[2])), None)
            if mate is None:
                continue
            other, alt, tokens = mate
            bit = int(_hash("orientation", _family_key(row), _family_key(other))[0], 16) % 2
            row["anchor_index"] = other["anchor_index"] = bit
            seen.update(tokens)
            chosen.append((other, alt))
        chosen.append((row, tri))
        seen.update(marks)
    audit[source + "_inventory"].update(
        candidate_triples=len(assignments),
        feasible_venue_name_keys=len({v["id"] for r, tri, _ in assignments for v in tri}),
        selected_families=len(chosen),
    )
    return chosen


def _rows(assignment):
    row, (anchor, same, other) = assignment
    source = row["source"]
    family = source + "-" + _family_key(row)[:20]
    history = [dict(role="user" if k % 2 == 0 else "assistant", content=x)
               for k, x in enumerate(row["raw_turns"])]
    question = _question(row)
    history[-1]["content"] = question
    for comparison in (same, other):
        uid = source + "-" + _hash(family, anchor["id"], comparison["id"])[:24]
        pair = [anchor, comparison]
        if "anchor_index" in row and comparison is other:
            if row["anchor_index"]:
                pair.reverse()
        else:
            pair.sort(key=lambda r: _hash("intents", uid, r["id"]))
        keys = [v["name"] for v in pair]
        ordered = sorted(pair, key=lambda r: _hash("records", uid, r["id"]))
        meta = {k: v for k, v in row.items() if k not in {"venues", "source", "anchor_index"}}
        meta.update(
            episode=row["source_split"] + "/" + row["dialogue_id"],
            venue_ids=[v["id"] for v in pair],
            prior_dialogue_exposure=False, prior_venue_exposure=(source == "multiwoz"),
            private_request_synthetic=True, reply_synthetic=True,
            human_context=("crowd-paraphrased simulator output" if source == "sgd" else "human role-play"),
            answer_provenance=("service_results" if source == "sgd" else "entity database"),
            license=SOURCES[source]["license"], credit=SOURCES[source]["credit"],
            possible_implicit_cue="venue name or prior world knowledge",
            source_revision=SOURCES[source]["revision"],
            url=f"https://github.com/{SOURCES[source]['repository']}/tree/{SOURCES[source]['revision']}",
        )
        yield dict(id=uid, family=family, source=source,
                   split="test" if source == "sgd" else "diagnostic",
                   history=[dict(t) for t in history], question=question, keys=keys, intents=keys[:],
                   records=[dict(key=v["name"], value=v["value"]) for v in ordered],
                   answers=[_aliases(v["value"], row["target"]) for v in pair],
                   same=pair[0]["value"] == pair[1]["value"], meta=meta)


def validate(rows):
    """Verify pair structure, aliases and exact dialogue/venue disjointness."""
    families = defaultdict(list)
    boolean_slices = defaultdict(Counter)
    seen, identifiers = {}, set()
    for r in rows:
        if r["id"] in identifiers:
            raise ValueError("Duplicate case")
        identifiers.add(r["id"])
        f = r["family"]
        m = r["meta"]
        record = {entry["key"]: entry["value"] for entry in r["records"]}
        keys = r["keys"]
        if len(record) != 2 or sorted(keys) != sorted(record) or keys != r["intents"]:
            raise ValueError("Unreconciled identifiers")
        if r["answers"] != [_aliases(record[k], m["target"]) for k in keys] or r["same"] != (len(set(record.values())) == 1):
            raise ValueError("Incorrect label or alias mapping")
        if (m["prior_venue_exposure"] or m["prior_dialogue_exposure"]) and r["split"] == "test":
            raise ValueError("Exposed test case")
        if m["target"] in m["params"]:
            raise ValueError("Property already constrained")
        if r["history"][-1] != {"role": "user", "content": r["question"]}:
            raise ValueError("Unresolved request mismatch")
        signatures = [r["source"] + _constraint_key(m), "request:" + _norm(r["question"]), "transcript:" + _norm(" ".join(m["raw_turns"])),
                      "dialogue:" + m["dialogue_id"], *("venue:" + _token(k) for k in keys)]
        for s in signatures:
            if seen.setdefault(s, f) != f:
                raise ValueError("Family overlap detected")
        for side, v in enumerate(r["answers"]):
            if v[0] in {"yes", "no"}:
                boolean_slices[r["source"], m["target"], side][r["same"], v[0]] += 1
        families[f].append(r)
    for marginals in boolean_slices.values():
        if len(marginals) != 4 or len(set(marginals.values())) != 1:
            raise ValueError("A partially visible Boolean answer is imbalanced")
    for family, pair in families.items():
        if len(pair) != 2 or {r["same"] for r in pair} != {False, True}:
            raise ValueError("Non-paired family")
        left, right = pair
        if left["history"] != right["history"] or len(set(left["keys"]) & set(right["keys"])) != 1:
            raise ValueError("Unmatched history or anchor")
        for k in set(left["keys"]) & set(right["keys"]):
            if left["answers"][left["keys"].index(k)] != right["answers"][right["keys"].index(k)]:
                raise ValueError("Shared anchor conflict")
    return len(families)


def build_with_audit(cache_dir):
    """Construct all base cases and source inventory without reading outputs."""
    manifest = _manifest()
    audit = dict(sources=SOURCES, source_audit=_source_audit(manifest))
    multi, names = _multiwoz(cache_dir, manifest, audit)
    sgd = _sgd(cache_dir, manifest, names, audit)
    result = []
    for source, choices in (("multiwoz", multi), ("sgd", sgd)):
        selected = _select(choices, audit, source)
        group = [r for assignment in selected for r in _rows(assignment)]
        audit[source + "_inventory"].update(
            families_by_property=dict(Counter(r["target"] for r, _ in selected)),
            families_by_domain=dict(Counter(r["domain"] for r, _ in selected)),
            families_by_original_split=dict(Counter(r["source_split"] for r, _ in selected)),
            states=len(group), same_answer=sum(r["same"] for r in group),
            different_answer=sum(not r["same"] for r in group),
            distinct_venues=len({k for r in group for k in r["keys"]}),
            scripted_private_requests=len(selected), natural_private_replies=0,
            shared_binary_answers=dict(Counter(t[0]["value"] for r, t in selected
                                               if t[0]["value"] in {"yes", "no"})),
            distinct_constraint_queries=len({_constraint_key(r) for r, _ in selected}),
        )
        result.extend(group)
    result.sort(key=lambda r: r["id"])
    audit["validated_families"] = validate(result)
    audit["cases_sha256"] = sha256(json.dumps(result, sort_keys=True, ensure_ascii=False,
                                              separators=(",", ":")).encode()).hexdigest()
    return result, audit


def _source_audit(manifest):
    return {
        "previous_dialogue_ids_excluded": len(manifest["excluded_dialogues"]),
        "prior_shown_venues": {k: len(v) for k, v in manifest["prior_shown_ids"].items()},
        "previously_scored_hybrid_dialogues": manifest["scored_hybrid_dialogues"],
        "primary_label_source": "property in the pinned records, not present-day external truth",
        "sgd_fingerprint": SGD_HASH,
        "historical_exclusions_fingerprint": MANIFEST_HASH,
    }


def build(cache_dir):
    return build_with_audit(cache_dir)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--audit", type=Path, help="Optional aggregate audit JSON")
    parser.add_argument("--out", type=Path, help="Optional private case JSONL, keep outside version control")
    args = parser.parse_args()
    rows, summary = build_with_audit(args.cache)
    output = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.audit:
        args.audit.write_text(output, encoding="utf-8", newline="\n")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                            encoding="utf-8", newline="\n")
    print(output)
