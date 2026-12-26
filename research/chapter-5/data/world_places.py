"""Offline feasibility counts for adding non-US GeoNames namesakes to D4.

    python -B research/chapter-5/data/world_places.py --cohorts

The optional cohort screen uses local D1, D2 and D3 input caches. Its absence
does not affect the upper bound. No test cases, prompts or predictions are
produced. All measurements refer to gazetteer.py's pinned GeoNames release.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import re
import unicodedata

from gazetteer import SHA, SOURCE, URL, VERSION

HERE = Path(__file__).resolve().parent
CUTOFF = 250


def compact(text):
    """Merge case, marks, punctuation and spaces. Keep all alphabetic scripts."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


def source(cache):
    wheel = cache / "geonames" / URL.rsplit("/", 1)[1]
    if sha256(wheel.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected GeoNames wheel")
    with ZipFile(wheel) as z:
        table = json.loads(z.read("geonamescache/data/cities500.json"))
        counts = {}
        for threshold in (1000, 5000, 15000):
            subset = json.loads(z.read(f"geonamescache/data/cities{threshold}.json"))
            if any(table.get(k) != row for k, row in subset.items()):
                raise ValueError("The other tables no longer contain exact subsets")
            counts[str(threshold)] = len(subset)
    if any(str(row["geonameid"]) != key for key, row in table.items()):
        raise ValueError("Inconsistent primary IDs")
    return list(table.values()), counts


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for item in value if isinstance(value, list) else value.values():
            yield from strings(item)


def other_inputs(cache, names):
    """Conservative word-span hits, including common words and non-place senses."""
    files = ["temporal/requests-for-review.jsonl", "catalogue/cases.jsonl"] + [
        f"transfer/{name}.json" for name in ("review100", "shared", "distinct", "distinct-extra")]
    hits, checks = set(), {}
    maxlen = max(map(len, names))
    for path in files:
        raw = (cache / path).read_text(encoding="utf8")
        rows = list(map(json.loads, raw.splitlines())) if path.endswith(".jsonl") else json.loads(raw)
        checks[path] = {"rows": len(rows), "sha256_lf": sha256(raw.encode()).hexdigest()}
        for row in rows:
            public = [row.get(field) for field in (
                "question", "title", "intents", "answers", "annotations", "values", "keys")]
            public.extend(t["content"] for t in row.get("history", []))
            for text in strings(public):
                tokens = [compact(t) for t in re.findall(r"[^\W_]+", text)]
                for i in range(len(tokens)):
                    span = ""
                    for token in tokens[i:]:
                        span += token
                        if len(span) > maxlen:
                            break
                        if span in names:
                            hits.add(span)
    return hits, checks


def has_square(rows):
    return len(rows) >= 4 and sum(n >= 2 for n in Counter(r["timezone"] for r in rows).values()) >= 2


def admin(r):
    return r["countrycode"], r["admin1code"]


def km(a, b):
    lat1, lat2 = radians(a["latitude"]), radians(b["latitude"])
    dlon = radians(a["longitude"] - b["longitude"])
    hav = sin((lat1 - lat2) / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * 6371.0088 * asin(sqrt(min(1.0, hav)))


def possible(rows, *, min_km=0, distinct_admin=False):
    """Existence only. Enumerate one pair of different IDs for each of two zones."""
    by_zone = defaultdict(list)
    for row in rows:
        by_zone[row["timezone"]].append(row)
    for a, b in combinations(by_zone.values(), 2):
        if len(a) < 2 or len(b) < 2:
            continue
        for left in combinations(a, 2):
            for right in combinations(b, 2):
                group = left + right
                if len({r["name"] for r in group}) != 1:
                    continue
                if distinct_admin and len(set(map(admin, group))) != 4:
                    continue
                if all(u["geonameid"] != v["geonameid"] and km(u, v) > min_km
                       for u, v in combinations(group, 2)):
                    return True
    return False


def audit(cache, *, cohorts=False):
    places, subsets = source(cache)
    us, aliases, non_us = set(), set(), defaultdict(list)
    for r in places:
        name = compact(r["name"])
        if r["countrycode"] == "US":
            us.add(name)
            aliases.update(map(compact, r["alternatenames"]))
        elif name and r["timezone"]:
            non_us[name].append(r)
    nominal = {n: box for n, box in non_us.items() if has_square(box)}
    denied = us | aliases
    floors = {}
    for minimum in (0, 1, 100, 250, 500, 1000, 2000):
        eligible = {n for n, box in nominal.items() if has_square(
            [r for r in box if r["population"] >= minimum])}
        floors[str(minimum)] = {
            "nominal": len(eligible), "exclude_us_primary": len(eligible - us),
            "also_exclude_us_alternates": len(eligible - denied)}
    ceiling = floors["0"]["exclude_us_primary"]
    report = dict(
        snapshot=VERSION, sha256=SHA, origin=SOURCE, license="GeoNames CC BY 4.0", url=URL,
        question="Which IANA time zone ID is listed for {name}?",
        primary_rows=len(places), other_tables_verified_exact_subsets=subsets,
        us_rows=sum(r["countrycode"] == "US" for r in places),
        unique_normalized_us_primary_names=len(us),
        counts_by_minimum_recorded_population=floors, upper_bound_families=ceiling,
        minimum_requested_families=CUTOFF, reaches_minimum=ceiling >= CUTOFF,
        unit="One normalized primary name. Four record combinations per square do not add families.",
    )

    # Check every source location, including low-population entries, as a
    # potential collision for the displayed primary name in a jurisdiction.
    groups = {n: [r for r in box if r["population"] >= 500]
              for n, box in nominal.items() if n not in denied}
    groups = {n: rows for n, rows in groups.items() if has_square(rows)}
    if cohorts:
        hits, inputs = other_inputs(cache, groups)
        report["additional_word_span_screen"] = dict(inputs=inputs, names_removed=len(hits))
        groups = {n: rows for n, rows in groups.items() if n not in hits}
    identifiers = defaultdict(set)
    for row in places:
        for spelling in [row["name"], *row["alternatenames"]]:
            name = compact(spelling)
            if name in groups:
                identifiers[name, admin(row)].add(row["geonameid"])

    def count(boxes, **kw):
        return sum(possible(rows, **kw) for rows in boxes.values())

    unique = {n: [r for r in rows if r["admin1code"] and len(identifiers[n, admin(r)]) == 1]
              for n, rows in groups.items()}
    distinct = {n: [r for r in rows if denied.isdisjoint(map(compact, r["alternatenames"]))]
                for n, rows in unique.items()}
    report["cumulative_screens_at_500"] = {
        "after_us_names_and_optional_word_span_exclusions": len(groups),
        "exact_primary_spelling_and_distinct_coordinates": count(groups),
        "different_country_admin1_keys": count(groups, distinct_admin=True),
        "no_other_local_entry_with_same_primary_or_alternate": count(unique, distinct_admin=True),
        "also_no_alternate_in_common_with_any_us_record": count(distinct, distinct_admin=True),
        "last_screen_with_pairwise_distance_above_km": {
            str(k): count(distinct, distinct_admin=True, min_km=k) for k in (1, 5, 20, 50, 100)},
    }
    report["limitations"] = [
        "The ceiling includes missing or zero population and allows spelling and proximity collisions.",
        "Normalized matches ignore case, punctuation, combining marks and spaces. No translations are used.",
        "One town per country and first-level administrative code is a sensitivity restriction.",
        "Alternate-name and word-span matches can reject unrelated meanings. They do not prove exposure.",
        "Unique IDs and geographical separation cannot establish statistical independence or model errors.",
        "No non-US groups were added. No reader output or observed positive count enters this audit.",
    ]
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=HERE.parent / "cache")
    cli.add_argument("--cohorts", action="store_true", help="Screen additional locally cached study text")
    cli.add_argument("--out", type=Path, help="Optional aggregate report")
    args = cli.parse_args()
    result = json.dumps(audit(args.cache, cohorts=args.cohorts), indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8", newline="\n")
    print(result)
