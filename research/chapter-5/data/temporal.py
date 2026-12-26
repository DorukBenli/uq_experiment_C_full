"""Rebuild the 465 previously used SituatedQA questions and their binding swaps.

No network calls in build(). For a fresh runtime first call download(cache_dir).
Derived from Michael J. Q. Zhang and Eunsol Choi's SituatedQA, CC BY-SA 4.0.
All four records are ground truth *according to the displayed table*. Neither
the public source nor the altered worlds establish independent historical truth.
"""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import argparse
import json
import random
import re
import unicodedata
import urllib.request

REVISION = "1ef854512fe0f692ca55f92ff2feedf3d7612eda"
RAW = f"https://raw.githubusercontent.com/mikejqzhang/SituatedQA/{REVISION}/data/qa_data"
LICENSE = "CC-BY-SA-4.0"
SPLITS = ("test", "dev", "train")  # historical order of precedence
SOURCE_HASHES = {
    "test": "4188a381aba574a3c964dfdf9f7a69fad4999c9fc6f9a6534fec6dcc731c66a6",
    "dev": "d1e5bc51a1e775ed7ea569ff76368c0f54d180b49e81c251a22ff3dc7d57a8b7",
    "train": "e9d837cb75fd1fa35a1609e6397b20ab0ba2f73bda524e2ed8f5a41cab8c1084",
}
# Exact fingerprints of the four checked archived projections in revision ef84f08.
# Each line includes source ID, official split, question, ordered candidate years,
# two reference strings and all four displayed date/value bindings in order.
COHORTS = ("original_63", "later_402")
BINDINGS = ("source", "swap")
ARCHIVE_HASHES = {
    ("original_63", "source"): "7a77dbf87aabafc9f8fd0d2c9a865043d1a347fde58ac9c3db949062c08ea5e7",
    ("original_63", "swap"): "f2973bd1d2630a7c6d2870443e739b9dbbc6bdf5a378efe8792241a93eca7bdc",
    ("later_402", "source"): "b093a7d6e6f481846f2d0aeee8d38993d32760c6fa0a7eeb704230840d58e952",
    ("later_402", "swap"): "de5f37b23b553852f8e43daade940b3751bec47b4bc70e989c5eaef77b3bfe25",
}
# Original content-review exclusions, also excluded by the later archive.
EXCLUDED = frozenset("""
-6747120392723244868 -9218281753165725181 4245798066923223457 -5937924846845148219
-1150422174335426305 -6067459562742182223 -4469430458186999994 -7952216562744139306
3053726924560462849 9181020974373616550 -5220914845031215606 9168641449888842270
-2905323175491826586 -6962948485363607069 7325709023218793779 -1114675337051248175
-272335692408986982 1585316578999504970
""".split())

# All manual annotations refer to the zero-based question ordering verified
# against ARCHIVE_HASHES, with original_63 before later_402. No outputs used.
# Only substantive validity flags affect primary_eligible. Keep every raw row.
REVIEW = {
    "apparent_same_referent": (182, 311, 456),
    "collection_request_with_single_item": (63, 99, 180, 187, 323, 325, 352, 362, 414, 434),
    "answer_type_mismatch": (119, 238, 255, 265, 266, 374, 388, 410, 437, 439),
    "scope_inconsistent": (132, 267),
}
# Conservative timeline links from reading the questions, in addition to
# bidirectional near-duplicate detection and identical answer-pair grouping.
RELATED = (
    (5, 31, 344), (6, 137, 162), (7, 23, 101, 325), (9, 34, 81, 136),
    (10, 160, 180, 220, 286, 335, 343, 364, 409, 411, 412),
    (12, 156), (15, 304, 392), (21, 240), (25, 129, 257), (26, 331, 404),
    (33, 238, 353, 426), (38, 159, 268, 299, 333),
    (40, 51, 173, 178, 179, 183, 200, 223, 250, 259, 275, 321, 326, 349,
     369, 370, 382, 384, 387, 420, 440, 455),
    (42, 93), (43, 372), (47, 305, 462), (48, 215, 347, 393),
    (53, 116, 197, 225, 258, 399, 419, 461), (56, 75, 104),
    (57, 113, 192, 340), (58, 132, 219, 265, 272, 365, 367, 432, 439),
    (64, 177), (68, 124, 175, 185, 278, 350, 357, 383, 418, 448),
    (77, 243, 395), (84, 123, 290), (94, 167), (100, 119, 204),
    (105, 231, 330), (122, 447), (138, 444), (150, 452),
    (172, 194, 300), (188, 213), (195, 232, 438), (203, 407, 417),
    (216, 319, 355, 423), (226, 450), (230, 309), (254, 433),
    (269, 310), (288, 332), (314, 427, 457), (351, 381, 443), (405, 410),
)


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _checked(payload, split):
    data = payload.replace(b"\r\n", b"\n")
    _check(sha256(data).hexdigest() == SOURCE_HASHES[split], f"Source checksum mismatch ({split})")
    return data


def download(cache_dir):
    """Explicit, bounded, content-verified fetch of the three public files."""
    target = Path(cache_dir) / "temporal"
    target.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = target / f"temp.{split}.jsonl"
        if path.exists():
            _checked(path.read_bytes(), split)
            continue
        with urllib.request.urlopen(f"{RAW}/{path.name}", timeout=90) as response:
            data = _checked(response.read(5_000_001), split)
        with path.open("xb") as out:
            out.write(data)
    return target


def _sources(cache_dir):
    """Use verified local files. Never initiate a network request here."""
    sources = Path(cache_dir) / "temporal"
    if not any((sources / f"temp.{s}.jsonl").exists() for s in SPLITS):
        # The existing 402-question reproduction downloaded this exact release.
        base = Path(globals().get("__file__", ".")).resolve()
        for parent in base.parents[:5]:
            alternative = parent / "ask-again-uncertainty/holdout/data/source"
            if alternative.is_dir():
                sources = alternative
                break
    for split in SPLITS:
        path = sources / f"temp.{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. First call temporal.download(cache_dir).")
        yield split, [json.loads(line) for line in _checked(path.read_bytes(), split).splitlines()]


def _timelines(cache_dir):
    """Count candidate IDs, separating raw answer sets from single-valued years."""
    timelines, coverage, seen = {}, {}, set()
    for split, rows in _sources(cache_dir):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row["id"])].append(row)
        _check(seen.isdisjoint(groups), "Question ID crosses official splits")
        seen.update(groups)
        counts = Counter(official_ids=len(groups), official_rows=len(rows))
        for qid, annotations in sorted(groups.items()):
            by_year = defaultdict(list)
            for r in annotations:
                if r["date_type"] == "sampled_year" and r["date"].isdigit():
                    by_year[int(r["date"])].extend(a for a in r["answer"] if a.strip())
            if not by_year:
                continue
            questions = {r["question"] for r in annotations}
            _check(len(questions) == 1, f"Inconsistent wording for {qid}")
            counts["sampled_year_ids"] += 1
            counts["two_or_more_sampled_years"] += int(len(by_year) >= 2)
            # Multiple strings can be aliases, lists or contradictory answers.
            # Reproduce the original conservative filtering without guessing.
            answers = {y: min(v, key=lambda a: (len(a), a))
                       for y, v in by_year.items() if len(set(map(norm, v))) == 1}
            counts["two_or_more_univocal_years"] += int(len(answers) >= 2)
            multisets = Counter(frozenset(map(norm, v)) for v in by_year.values())
            if len(multisets) == 2 and min(multisets.values()) >= 2 and qid not in EXCLUDED:
                a, b = multisets
                if a and b and a.isdisjoint(b) and max(len(a), len(b)) > 1:
                    counts["additional_alias_set_candidates_unverified"] += 1
            timelines[qid] = (split, next(iter(questions)), answers)
            classes = Counter(map(norm, answers.values()))
            if len(classes) != 2 or max(classes.values()) < 2:
                continue
            counts["admits_both_pairs"] += 1
            if qid in EXCLUDED:
                counts["content_exclusion"] += 1
            elif min(classes.values()) < 2:
                counts["lacks_second_example_of_one_value"] += 1
            else:
                counts["balanced_four_years"] += 1
        coverage[split] = dict(counts)
    return timelines, coverage


def _choose(timelines):
    """Recreate both pinned cohorts, including their historical random order."""
    selected = {}
    for cohort in COHORTS:
        for qid, (split, question, answers) in timelines.items():
            if qid in selected or qid in EXCLUDED:
                continue
            classes = Counter(map(norm, answers.values()))
            if len(classes) != 2 or min(classes.values()) < 2:
                continue
            options = []
            for a, b, c in permutations(sorted(answers), 3):
                if not (norm(answers[a]) == norm(answers[b]) != norm(answers[c])):
                    continue
                if cohort == "original_63" and abs(a - b) != abs(a - c):
                    continue
                if cohort == "later_402" and any(str(y) in classes for y in (a, b, c)):
                    continue
                options.append((a, b, c))
            if not options:
                continue
            rng = random.Random("situated-answer-2026-12-07/" + qid)
            anchor, equal, other = rng.choice(options)
            extra = rng.choice([y for y in sorted(answers)
                                if y != other and norm(answers[y]) == norm(answers[other])])
            years = [anchor, equal, other, extra]
            rng.shuffle(years)
            first = rng.randrange(2)
            candidates = [[anchor, y] if first else [y, anchor] for y in (equal, other)]
            strings = {k: min((answers[y] for y in years if norm(answers[y]) == k),
                              key=lambda a: (len(a), a)) for k in classes}
            source = {y: strings[norm(answers[y])] for y in years}
            swapped = source.copy()
            swapped[equal], swapped[other] = source[other], source[equal]
            selected[qid] = dict(cohort=cohort, split=split, question=question, anchor=anchor,
                                 candidates=candidates, source=source, swap=swapped)
    _check(len(selected) == 465, "Unexpected number of original temporal questions")
    return selected


def _digest(rows):
    return sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _verify(selected):
    for (cohort, binding), expected in ARCHIVE_HASHES.items():
        projected = []
        for qid, row in selected.items():
            if row["cohort"] != cohort:
                continue
            table = row[binding]
            records = [{"year": str(y), "answer": answer} for y, answer in table.items()]
            for pair in row["candidates"]:
                projected.append([qid, row["split"], row["question"], pair,
                                  [table[y] for y in pair], records])
        _check(_digest(projected) == expected, f"Archived {cohort}/{binding} differs")

def _close(a, b):
    # SequenceMatcher can be asymmetric. Evaluate both directions so no prior
    # lexical component can be split by a change of input ordering.
    matcher = SequenceMatcher(None, a, b)
    if matcher.real_quick_ratio() < .80 or matcher.quick_ratio() < .80:
        return False
    return matcher.ratio() >= .80 or SequenceMatcher(None, b, a).ratio() >= .80


def _families(selected):
    """Conservative connected components. Cohort membership never splits a family."""
    ids = list(selected)
    parent = {qid: qid for qid in ids}

    def find(qid):
        while parent[qid] != qid:
            parent[qid] = parent[parent[qid]]
            qid = parent[qid]
        return qid

    def link(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    questions = {qid: norm(r["question"]) for qid, r in selected.items()}
    for (i, x), (j, y) in combinations(questions.items(), 2):
        if _close(x, y):
            link(i, j)
    counts = {"lexical_components": len(set(map(find, ids)))}
    first = {}
    for qid, row in selected.items():
        key = tuple(sorted(set(map(norm, row["source"].values()))))
        link(first.setdefault(key, qid), qid)
    counts["after_identical_vocabulary"] = len(set(map(find, ids)))
    for annotations in RELATED:
        for i in annotations[1:]:
            link(ids[annotations[0]], ids[i])
    families = {qid: "situated-" + find(qid) for qid in ids}
    sizes = Counter(families.values())
    counts.update(final_components=len(sizes), largest_component=max(sizes.values()),
                  size_distribution=dict(sorted(Counter(sizes.values()).items())))
    return families, counts


def _flags(i, row):
    flags = [reason for reason, indices in REVIEW.items() if i in indices]
    a, b = sorted(set(map(norm, row["source"].values())))
    x, y = [Counter(re.findall(r"\w+", value)) for value in (a, b)]
    f1 = 2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values()))
    if f1 >= .6:
        flags.append("gold_token_f1_at_least_0.6")
    if a in b or b in a:
        flags.append("gold_substring_overlap")
    if any(re.search(rf"\b{year}\b", value)
           for year in set(sum(row["candidates"], [])) for value in (a, b)):
        flags.append("candidate_date_token_in_answer")
    return flags


def _case_id(pair_id, binding):
    # Keep the direction of the label out of identifiers and prompts.
    return "situated-" + _digest([pair_id, binding])[:20]


def _convert(selected, families):
    rows = []
    for index, (qid, row) in enumerate(selected.items()):
        flags = _flags(index, row)
        for pair in row["candidates"]:
            pair_id = "years-" + _digest([qid, pair])[:20]
            keys = list(map(str, pair))
            for binding in BINDINGS:
                table = row[binding]
                meta = dict(source_id=qid, source_split=row["split"], cohort=row["cohort"],
                            binding=binding, artificial=binding != "source", pair_id=pair_id,
                            chronological_anchor=str(row["anchor"]), source_revision=REVISION,
                            license=LICENSE, question_index=index, review_flags=list(flags),
                            primary_eligible=not set(flags).intersection(REVIEW))
                rows.append(dict(
                    id=_case_id(pair_id, binding), source="situated", split="development",
                    family=families[qid], question=row["question"], intents=list(keys), keys=list(keys),
                    records=[{"key": str(y), "value": v} for y, v in table.items()],
                    answers=[[table[y]] for y in pair], same=table[pair[0]] == table[pair[1]],
                    meta=meta))
    return rows


def complements(cases):
    """Return extra artificial cases interchanging both answer strings globally.

    For a fixed pair and row order, source + swap + both complements supply
    AA, AB, BA and BB exactly once. Hide noncandidate values in any partial arm
    and omit the answer menu. Never count counterfactual copies as new families.
    """
    extra = []
    for row in cases:
        meta = row["meta"]
        _check(row["source"] == "situated" and meta["binding"] in BINDINGS,
               "Expected base temporal rows")
        a, b = sorted({r["value"] for r in row["records"]})
        rename = {a: b, b: a}
        binding = "complement_" + meta["binding"]
        extra.append(dict(
            row, id=_case_id(meta["pair_id"], binding), intents=list(row["intents"]), keys=list(row["keys"]),
            records=[dict(rec, value=rename[rec["value"]]) for rec in row["records"]],
            answers=[[rename[v] for v in values] for values in row["answers"]],
            meta=dict(meta, binding=binding, artificial=True, review_flags=list(meta["review_flags"]))))
    return extra


def validate_design(cases):
    """Validate the full four-way binding design, including partial visibility."""
    unique, groups = set(), defaultdict(list)
    hits = Counter()
    for row in cases:
        meta = row["meta"]
        _check(row["id"] not in unique, "Duplicate case ID")
        unique.add(row["id"])
        groups[meta["pair_id"]].append(row)
        records = {r["key"]: r["value"] for r in row["records"]}
        _check(len(records) == len(row["records"]) == 4 and
               sorted(Counter(records.values()).values()) == [2, 2], "Invalid table")
        keys = row["keys"]
        _check(len(set(keys)) == len(keys) == 2 and row["intents"] == keys and
               set(keys).issubset(records), "Invalid years")
        _check([[records[y]] for y in keys] == row["answers"], "Wrong answer key")
        _check(row["same"] == (records[keys[0]] == records[keys[1]]), "Wrong agreement")
        lo, hi = sorted(map(int, keys))
        boundary = sorted(map(int, records))[1]
        hit = (lo <= boundary < hi) == (not row["same"])
        hits[meta["binding"]] += int(hit)
    arm_prompts = Counter()
    for rows in groups.values():
        _check(len(rows) == 4, "Every pair requires exactly four bindings")
        _check({r["meta"]["binding"] for r in rows} ==
               {"source", "swap", "complement_source", "complement_swap"}, "Unexpected bindings")
        invariant = {(r["question"], r["family"], tuple(r["keys"]),
                      tuple(rec["key"] for rec in r["records"])) for r in rows}
        _check(len(invariant) == 1, "Year, question, family or row order differs")
        _check(len({tuple(a[0] for a in r["answers"]) for r in rows}) == 4, "Missing assignment")
        for name, visible in (("left", [0]), ("right", [1]), ("hidden", [])):
            by_prompt = defaultdict(list)
            for r in rows:
                by_prompt[tuple(r["answers"][j][0] for j in visible)].append(r["same"])
            _check(all(2 * sum(labels) == len(labels) for labels in by_prompt.values()),
                   "Mask reveals the agreement label")
            arm_prompts[name] += len(by_prompt)
    return {"pairs": len(groups), "date_rule_correct": dict(hits),
            "balanced_prompt_groups": dict(arm_prompts)}


def _rebuild(cache_dir):
    timelines, coverage = _timelines(cache_dir)
    selected = _choose(timelines)
    _verify(selected)
    families, stats = _families(selected)
    return _convert(selected, families), coverage, stats


def build(cache_dir):
    """Return 1,860 archived source and swapped cases. No files are written."""
    return _rebuild(cache_dir)[0]


def review_rows(cases):
    """One blinded input per question, without flags or model outcomes."""
    out = {}
    for row in cases:
        meta = row["meta"]
        if meta["binding"] != "source":
            continue
        i = meta["question_index"]
        out[i] = dict(i=i, source_id=meta["source_id"], question=row["question"],
                      values=sorted({r["value"] for r in row["records"]}, key=norm),
                      records=[dict(year=r["key"], answer=r["value"]) for r in row["records"]])
    return [out[i] for i in sorted(out)]


def audit(cache_dir):
    rows, coverage, stats = _rebuild(cache_dir)
    counter = sum((Counter(v) for v in coverage.values()), Counter())
    cases = rows + complements(rows)
    design = validate_design(cases)
    cohort_counts = Counter()
    flags = Counter()
    flagged = {}
    groups = defaultdict(set)
    for row in rows[::4]:
        meta = row["meta"]
        cohort_counts[meta["cohort"]] += 1
        groups[row["family"]].add(meta["cohort"])
        flags.update(meta["review_flags"])
        if meta["review_flags"]:
            flagged[meta["source_id"]] = dict(i=meta["question_index"],
                                              flags=meta["review_flags"])
    eligible = [r for r in rows[::4] if r["meta"]["primary_eligible"]]
    return dict(
        source="Michael J. Q. Zhang and Eunsol Choi, SituatedQA",
        source_url=RAW, license=LICENSE, license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        source_lf_sha256=SOURCE_HASHES, archived_revision="ef84f08",
        archive_projection_sha256={f"{c}/{b}": d for (c, b), d in ARCHIVE_HASHES.items()},
        source_counts=coverage, total_source_counts=dict(counter), cohort_counts=dict(cohort_counts),
        base_cases=len(rows), optional_complements=len(rows), unique_source_questions=len(rows) // 4,
        additional_balanced_unexposed=counter["balanced_four_years"] - len(rows) // 4,
        families=stats, cross_cohort_families=sum(len(v) > 1 for v in groups.values()),
        bindings=design,
        review=dict(flag_counts=dict(flags), eligible_before_adjudication=len(eligible),
                    eligible_families=len({r["family"] for r in eligible}),
                    validity_flag_types=sorted(REVIEW), flagged=flagged),
        limitations=[
            "The 465 source questions were previously examined. No official split is a fresh test.",
            "Official answer strings can be wrong or nonexclusive. Review concerns archive semantics only.",
            "One automated reviewer flagged clear answer-type, collection, scope or same-referent issues.",
            "Substring, token F1 and year warnings are diagnostics separate from semantic exclusions.",
            "Family grouping is conservative and may overmerge common answer pairs or miss paraphrases.",
            "Partial mask equality requires hiding all noncandidate values and omitting the answer menu.",
            "Each four-way binding set contains one historical archive and three artificial tables.",
            "Exposure to the Dec 21 closed-book pilot cannot be excluded without its IDs.",
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("research/chapter-5/cache"))
    parser.add_argument("--download", action="store_true", help="Fetch pinned SituatedQA public files")
    parser.add_argument("--audit", type=Path, help="Write counts and review flags to this new JSON file")
    parser.add_argument("--review", action="store_true", help="Write the blind review set in the cache")
    args = parser.parse_args()
    if args.download:
        download(args.cache)
    report = audit(args.cache)
    if args.audit:
        with args.audit.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
    if args.review:
        path = args.cache / "temporal" / "requests-for-review.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in review_rows(build(args.cache)))
        if path.exists():
            _check(path.read_bytes() == content.encode(), "Existing review set differs")
        else:
            path.write_bytes(content.encode())
    report["review"].pop("flagged")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
