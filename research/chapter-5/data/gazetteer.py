"""Verified real namesakes for the evidence-controlled entity task in Section 5.

Read two JSON tables directly from a pinned public data snapshot. No package is
installed and no code from the download is run. The question is about the
recorded IANA identifier, not an offset. Source attribution: GeoNames, CC BY 4.0
https://www.geonames.org/export/ via Ramiro Gomez's geonamescache 3.0.2.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re
from urllib.request import urlopen
import zipfile

URL = "https://files.pythonhosted.org/packages/48/c2/52f1b29de8839b4b55cd2641dfd722a6a94953d74fa82514e26084a92318/geonamescache-3.0.2-py3-none-any.whl"
SHA = "b830e8942f2d58c7e68782dcf4dff2ffe8c4104a35ee881ed1ad4023cefcdba4"
VERSION = "geonamescache-3.0.2"
SOURCE = "https://www.geonames.org/"
PROMPT = "Which IANA time zone ID is listed for {name}?"


def rank(key):
    """Reproducible selection based on source identifiers alone."""
    return sha256(("e3-geo-20261226|" + str(key)).encode()).hexdigest()


def load_source(cache_dir):
    f = Path(cache_dir) / "geonames" / URL.rsplit("/", 1)[1]
    if not f.exists():
        with urlopen(URL, timeout=120) as response:
            blob = response.read(36_000_000)
        if sha256(blob).hexdigest() != SHA:
            raise ValueError("GeoNames release fingerprint mismatch")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(blob)
    if sha256(f.read_bytes()).hexdigest() != SHA:
        raise ValueError("GeoNames cache fingerprint mismatch")
    with zipfile.ZipFile(f) as z:
        cities = json.loads(z.read("geonamescache/data/cities500.json"))
        states = json.loads(z.read("geonamescache/data/us_states.json"))
    places = defaultdict(lambda: defaultdict(list))
    for item in cities.values():
        name, state = item["name"], item["admin1code"]
        if item["countrycode"] == "US" and state in states and item["timezone"]:
            if re.fullmatch("[A-Z][A-Za-z .'-]+", name):
                places[name][state].append(item)
    # Exclude ambiguous state keys even when one location has a small population.
    return {name: {states[s]["name"]: rows[0] for s, rows in box.items()
                   if len(rows) == 1 and rows[0]["population"] >= 500}
            for name, box in places.items()}


def pairs(name, box):
    """Construct a complete 2x2 crossing where two zones have two towns each.

    If only one zone repeats, keep a matched same/different pair around the
    same anchor. Crossings and triples must be reported separately.
    """
    by_zone = defaultdict(list)
    for state, entry in box.items():
        by_zone[entry["timezone"]].append(state)
    repeated = [zone for zone in by_zone if len(by_zone[zone]) >= 2]
    if len(by_zone) < 2 or not repeated:
        return []
    order = lambda key: rank((name, key))
    for names in by_zone.values():
        names.sort(key=order)
    a = min(repeated, key=order)
    b = min((z for z in (repeated if len(repeated)>1 else by_zone) if z != a), key=order)
    x1, x2 = by_zone[a][:2]
    y1 = by_zone[b][0]
    if len(by_zone[b]) >= 2:
        y2 = by_zone[b][1]
        result = [(x1, x2), (x1, y2), (y1, x2), (y1, y2)]
    else:
        result = [(x1, x2), (x1, y1)]
    if int(order("side"), 16) % 2:
        result = [(v, u) for u, v in result]
    return sorted(result, key=order)


def build(cache_dir):
    cases = []
    for name, box in sorted(load_source(cache_dir).items()):
        pairs_for_name = pairs(name, box)
        family = "geo-" + rank(name)[:16]
        for left, right in pairs_for_name:
            keys = [left, right]
            ids = [box[k]["geonameid"] for k in keys]
            values = [box[k]["timezone"] for k in keys]
            records = [dict(key=k, value=v) for k, v in zip(keys, values)]
            # Keep one row order per family even for the opaque view.
            if int(rank((name, "rows")), 16) % 2:
                records.reverse()
            cases.append(dict(
                id="geo-" + rank(tuple(ids))[:20], source="geonames", family=family,
                split="test", question=PROMPT.format(name=name), intents=keys, keys=keys,
                answers=[[v] for v in values], same=values[0]==values[1], records=records,
                meta=dict(source_id=name, venue_ids=ids, domain="place", target="IANA time zone ID",
                          structure="square" if len(pairs_for_name)==4 else "triad",
                          source_revision=VERSION, license="GeoNames CC BY 4.0", origin=SOURCE,
                          private_request_synthetic=True, reply_synthetic=True, artificial=False)
            ))
    return sorted(cases, key=lambda x: x["id"])


def opaque(row):
    """Replace both states by arbitrary record labels. Never modify the keys."""
    if row["meta"]["structure"] != "square":
        raise ValueError("Only complete crossings support both exact partial masks")
    code = dict(zip(row["keys"], ["Listing A", "Listing B"]))
    keys = list(code.values())
    return {**row, "id": row["id"]+"-opaque", "keys": keys, "intents": keys,
            "records": [dict(key=code[r["key"]], value=r["value"]) for r in row["records"]],
            "meta": {**row["meta"], "opaque": True, "parent_id": row["id"]}}


def validate(cases, source):
    locations, families, seen = {}, defaultdict(list), set()
    for row in cases:
        family, name = row["family"], row["meta"]["source_id"]
        assert row["id"] not in seen
        seen.add(row["id"])
        families[family].append(row)
        assert row["keys"] == row["intents"] and len(set(row["keys"])) == 2
        assert row["question"] == PROMPT.format(name=name)
        lookup = {r["key"]: r["value"] for r in row["records"]}
        assert set(lookup) == set(row["keys"])
        for k, aid, answer in zip(row["keys"],row["meta"]["venue_ids"],row["answers"],strict=True):
            assert source[name][k]["geonameid"] == aid
            assert locations.setdefault(aid, family) == family
            assert answer == [source[name][k]["timezone"]] == [lookup[k]]
        assert row["same"] == (row["answers"][0] == row["answers"][1])
    for group in families.values():
        assert len(group) in (2,4)
        assert 2*sum(r["same"] for r in group) == len(group)
        if len(group) == 4:
            # In the state-free view, every partial record occurs with both labels.
            for i in (0,1):
                by_value = defaultdict(list)
                for row in group:
                    code = opaque(row)
                    by_value[code["answers"][i][0]].append(row["same"])
                assert len(by_value)==2 and all(sorted(v)==[False,True] for v in by_value.values())
    return len(locations)


def audit(cases, source):
    """A state-only diagnostic. Exclude the whole evaluated name from the lookup."""
    n_locations = validate(cases, source)
    counts = defaultdict(Counter)
    for name, box in source.items():
        for state, item in box.items():
            counts[state][item["timezone"]] += 1
    sides = Counter()
    for r in cases:
        modal = []
        for k, a in zip(r["keys"], r["answers"]):
            other = counts[k] - Counter(a)
            guess = min(other, key=lambda z:(-other[z],z)) if other else None
            modal.append(guess)
            sides["correct_zone"] += guess == a[0]
        sides["correct_equality"] += (modal[0] == modal[1]) == r["same"]
    return dict(
        snapshot=VERSION, sha256=SHA, url=URL, license="GeoNames CC BY 4.0", origin=SOURCE,
        scope="Pre-overlap inventory. Exact recorded IDs. Derived questions and replies.",
        families=len({r["family"] for r in cases}), unique_locations=n_locations, pairs=len(cases),
        families_per_design={k:len({r["family"] for r in cases if r["meta"]["structure"]==k})
                             for k in ("square","triad")},
        same=sum(r["same"] for r in cases), different=sum(not r["same"] for r in cases),
        state_only_zone_accuracy=sides["correct_zone"]/(2*len(cases)),
        state_only_equality_accuracy=sides["correct_equality"]/len(cases),
        opaque_partial_equality_by_construction=0.5,
        note="The state-free view is a separate diagnostic on the same families. Count each name once."
    )


if __name__ == "__main__":
    cache = Path(__file__).resolve().parents[1] / "cache"
    print(json.dumps(audit(build(cache), load_source(cache)), indent=2))
