"""Build and audit the independent AmbigQA transfer split.

Only public, pinned corpora are used. No user replies or reader outputs enter
the split. Preserve complete source references for later answer-key review.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen
import argparse
import json
import re
import unicodedata

REV = "e969d0132f4dd28c2939d55be34f1788c00ccfe7"
URL = f"https://huggingface.co/datasets/sewon/ambig_qa/resolve/{REV}/full/train-00000-of-00001.parquet"
TRAIN_HASH = "d95567d551a8a3101b846f184320f0cbeaecf24aca7d2acf29fbb7c54e2951f0"
SEED = "chapter5/ambigqa/20261226"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
ARCHIVE = {
    "pipeline/pretoken-steering/reclarification/followup_situated/situated.json":
        "743c76f025f9a317b48332fc2a9ae8efb41165d981c38eff1522535153d51f26",
    "research/ask-again-uncertainty/holdout/data/situated.json":
        "807451c0bbfbbecc8b3e2db8620df97ca15f6562159418380320947f4b5513a4",
}
LOCK = HERE / "transfer_lock.json"
LOCK_SHA256 = "7bc6beab98d792ce2de27bd0ce9b21c079a8d9ec608fe53485af7e1cb123eb6b"
POOLS = ("review100", "shared", "distinct", "distinct-extra")
ATTRIBUTION = "Min, Michael, Hajishirzi and Zettlemoyer (2020), AmbigQA"
LICENSE = "CC-BY-SA-3.0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_lock():
    data = json.loads(LOCK.read_text(encoding="utf-8"))
    require(digest(canonical(data)) == LOCK_SHA256, "Unexpected transfer lock revision")
    require(data["version"] == 1 and set(data["ratings"]) == set(POOLS),
            "AmbigQA lock format does not match this builder")
    return data


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def order(label, key):
    return digest(f"{SEED}/{label}/{key}")


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).casefold().split())


def download(path, url, expected_hash):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(url, timeout=90) as response:
            raw = response.read(80_000_001)
        if sha256(raw).hexdigest() != expected_hash:
            raise ValueError(f"Invalid download for {path.name}")
        path.write_bytes(raw)
    if sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Corrupt cached {path.name}")
    return path


def read_ambigqa(cache_dir):
    import pyarrow.parquet as pq
    path = download(Path(cache_dir) / "transfer/ambigqa-train.parquet", URL, TRAIN_HASH)
    return pq.read_table(path, columns=["id", "question", "annotations", "nq_doc_title"]).to_pylist()


def prior_465(historical=None):
    """Check local archives when available, replay their projection on Colab."""
    prior = read_lock()["exposure"]
    pairs = {}
    if all((REPO / name).is_file() for name in ARCHIVE):
        for name, expected in ARCHIVE.items():
            raw = (REPO / name).read_bytes().replace(b"\r\n", b"\n")
            require(sha256(raw).hexdigest() == expected, f"Unexpected archive {name}")
            for row in json.loads(raw):
                pairs[str(row["source_id"])] = norm(row["source_question"])
    if historical is not None:
        ordered = sorted(historical)
        selected = {ordered[i]: norm(historical[ordered[i]]) for i in prior["indices"]}
        require(not pairs or selected == pairs, "The 465-question archive and replay disagree")
        pairs = selected
    require(len(pairs) == 465 and digest(canonical(sorted(pairs.items()))) == prior["sha256"],
            "Cannot verify the 465 exposed temporal questions")
    return set(pairs), set(pairs.values())


def pair_candidates(row):
    """Use pairs within an annotation, never combine conflicting annotators."""
    annotations = row["annotations"]
    for i, (label, qa) in enumerate(zip(annotations["type"], annotations["qaPairs"], strict=True)):
        if label != "multipleQAs":
            continue
        items = [(norm(q), frozenset(norm(x) for x in answers) - {""})
                 for q, answers in zip(qa["question"], qa["answer"], strict=True)]
        for j, k in combinations(range(len(items)), 2):
            (q, a), (r, b) = items[j], items[k]
            if q and r and q != r and a and b:
                relation = "identical" if a == b else "shared" if a & b else "disjoint"
                yield (i, j, k), relation


def inventory(rows, prior):
    prior_ids, prior_questions = prior
    counts = Counter()
    eligible = {}
    for row in rows:
        qid = str(row["id"])
        overlap = qid in prior_ids or norm(row["question"]) in prior_questions
        counts["rows"] += 1
        counts["previous_id_or_text"] += overlap
        pairs = dict(pair_candidates(row))
        kinds = set(pairs.values())
        shared = bool(kinds & {"shared", "identical"})
        disjoint = "disjoint" in kinds
        counts["shared_alias"] += shared
        counts["disjoint_aliases"] += disjoint
        counts["both"] += shared and disjoint
        if overlap:
            continue
        counts["disjoint_after_exclusion"] += disjoint
        counts["shared_after_exclusion"] += shared
        counts["identical_alias_sets_after_exclusion"] += "identical" in kinds
        if pairs:
            if qid in eligible:
                raise ValueError(f"Duplicate AmbigQA ID {qid}")
            eligible[qid] = (row, pairs)
    return dict(counts), eligible


def audit_sample(eligible):
    """Sample questions before further exclusions. No outcome-dependent filters."""
    ids = [i for i, (_, pairs) in eligible.items() if "identical" in pairs.values()]
    ids.sort(key=lambda i: order("review", i))
    sample = []
    for qid in ids[:100]:
        row, pairs = eligible[qid]
        matches = [list(key) for key, kind in pairs.items() if kind == "identical"]
        sample.append(dict(id=qid, question=row["question"], title=row["nq_doc_title"],
                           identical=matches, annotations=row["annotations"]))
    return sample


TEMP_REV = "1ef854512fe0f692ca55f92ff2feedf3d7612eda"
TEMP_HASH = {
    "test": "4188a381aba574a3c964dfdf9f7a69fad4999c9fc6f9a6534fec6dcc731c66a6",
    "dev": "d1e5bc51a1e775ed7ea569ff76368c0f54d180b49e81c251a22ff3dc7d57a8b7",
    "train": "e9d837cb75fd1fa35a1609e6397b20ab0ba2f73bda524e2ed8f5a41cab8c1084",
}


def temporal_source(cache_dir):
    rows = {}
    for split, expected in TEMP_HASH.items():
        name = f"temp.{split}.jsonl"
        local = REPO / "research/ask-again-uncertainty/holdout/data/source" / name
        url = f"https://raw.githubusercontent.com/mikejqzhang/SituatedQA/{TEMP_REV}/data/qa_data/{name}"
        cache_path = Path(cache_dir) / "temporal" / name
        if cache_path.exists():
            path = cache_path
        elif local.exists():
            path = local
        else:
            path = download(cache_path, url, expected)
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected temporal source version")
        for line in raw.splitlines():
            row = json.loads(line)
            rows[str(row["id"])] = row["question"]
    return rows


def words(text):
    return " ".join(re.findall(r"[^\W_]+", norm(text)))


def contains(haystack, needle):
    return f" {needle} " in f" {haystack} "


def family_title(title):
    # Film, episode or region variants of an article belong together.
    title = re.sub(r"\s*\([^)]*\)", "", norm(title))
    return words(re.sub(r"^list of ", "", title))


STOP = set("""a an the in at on of for to and or is who which what how when where did do does
was has are have from by will s as last time first it that this season one all us many
had with be he she his her old country most year day world first ever best new series
there top biggest people win won play played plays latest start out can i you long make
released next get called come name song movie get made about go came main role today
sing singers sings number team game current character football place now played tv actor
film film series tv show movie the then book what currently state end start high""".split())


def tokens(text):
    return frozenset(words(text).split()) - STOP


def eligible_pairs(row, pairs):
    """Keep a single parallel-looking, answer-free pair from one human annotation."""
    for index, relation in pairs.items():
        if relation == "shared":
            continue
        a, j, k = index
        qa = row["annotations"]["qaPairs"][a]
        qs = [qa["question"][i] for i in (j, k)]
        aliases = [list(dict.fromkeys(ans.strip() for ans in qa["answer"][i] if norm(ans))) for i in (j, k)]
        canonical = [set(map(words, aa)) for aa in aliases]
        candidates = [words(row["question"]), *map(words, qs)]
        if not all(candidates) or candidates[1] == candidates[2]:
            continue
        if max(len(q.split()) for q in candidates) > 30:
            continue
        if any(not ans or len(ans.split()) > 12 or contains(q, ans)
               for group in canonical for ans in group for q in candidates):
            continue
        if relation == "disjoint":
            # Reject likely short-name or partial-date variants of the same answer.
            if any(contains(x, y) or contains(y, x) for x in canonical[0] for y in canonical[1]):
                continue
        qwords = [set(q.split()) for q in candidates]
        overlap = len(qwords[1] & qwords[2]) / max(len(qwords[1] | qwords[2]), 1)
        retention = min(len(qwords[0] & other) / len(qwords[0]) for other in qwords[1:])
        if retention < .36 or overlap < .35:
            continue
        # Prefer matching question types and parallel clauses. A single kept pair
        # per source prevents questions with many annotations getting extra weight.
        priority = (relation != "identical", -overlap, -retention, sum(map(len, qs)), index)
        yield priority, {"id": str(row["id"]), "title": row["nq_doc_title"],
                         "question": row["question"], "intents": qs, "answers": aliases,
                         "same": relation == "identical", "pair": list(index)}


class Families:
    """Union connected article titles, texts, and near-duplicate content phrases."""
    def __init__(self):
        self.parent = {}
        self.seen = {}
        self.inverted = defaultdict(list)
        self.content = []

    def root(self, qid):
        previous = self.parent.setdefault(qid, qid)
        while previous != self.parent[previous]:
            previous = self.parent[previous]
        self.parent[qid] = previous
        return previous

    def join(self, qid, other):
        a, b = self.root(qid), self.root(other)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def add(self, qid, question, title="", variants=()):
        self.root(qid)
        for key in [("title", family_title(title)), ("question", words(question)),
                    *(("question", words(v)) for v in variants)]:
            if key[1]:
                self.join(qid, self.seen.setdefault(key, qid))
        content = tokens(question)
        if not content:
            return
        counts = Counter(other for token in content for other in self.inverted[token])
        for other, n in counts.items():
            other_id, other_set = self.content[other]
            left, right = len(content), len(other_set)
            if (n >= 2 and n / (left + right - n) >= 0.75) or (n >= 3 and n == min(left, right)):
                self.join(qid, other_id)
        record = len(self.content)
        self.content.append((qid, content))
        for token in content:
            self.inverted[token].append(record)


def candidate_pool(cache_dir):
    rows = read_ambigqa(cache_dir)
    historical = temporal_source(cache_dir)
    counts, eligible = inventory(rows, prior_465(historical))
    sample = audit_sample(eligible)
    blocked = set(historical) | {x["id"] for x in sample}
    families = Families()
    for qid, question in historical.items():
        families.add(qid, question)
    for row in rows:
        variants = [q for group in row["annotations"]["qaPairs"] for q in group["question"]]
        families.add(str(row["id"]), row["question"], row["nq_doc_title"], variants)
    frozen = {families.root(qid) for qid in blocked}
    grouped = defaultdict(list)
    flow = Counter()
    for qid, (row, pairs) in eligible.items():
        family = families.root(qid)
        if qid in blocked:
            flow["blocked_id"] += 1
            continue
        if family in frozen:
            flow["blocked_family"] += 1
            continue
        choices = list(eligible_pairs(row, pairs))
        if not choices:
            flow["no_clean_pair"] += 1
            continue
        priority, candidate = min(choices)
        grouped[family].append((priority, qid, candidate))
    selected = []
    for group, cases in grouped.items():
        _, _, case = min(cases)
        case["family"] = "ambigqa-" + digest(group)[:16]
        selected.append(case)
        flow["duplicate_family"] += len(cases) - 1
    selected.sort(key=lambda x: order("test", x["id"]))
    same = [r for r in selected if r["same"]]
    different = [r for r in selected if not r["same"]]
    flow["eligible_same"] = len(same)
    flow["eligible_different"] = len(different)
    require(sum(flow.values()) == len(eligible), "Candidate accounting mismatch")
    counts.update(source_ids=len({str(r["id"]) for r in rows}),
                  normalized_questions=len({words(r["question"]) for r in rows}),
                  normalized_titles=len({family_title(r["nq_doc_title"]) for r in rows}),
                  temporal_ids_checked=len(historical),
                  multiple_answer_candidates_after_exclusion=len(eligible))
    return sample, same, different, {"inventory": counts, "selection": dict(flow)}


def review_pools(sample, same, different):
    """The extension was fixed at +250 before any model outputs were seen."""
    return {"review100": sample, "shared": same,
            "distinct": different[:450], "distinct-extra": different[450:700]}


def agreement(first, second):
    """Summarize concordance descriptively. Both passes use AI reviewers."""
    n = len(first)
    require(n and n == len(second) and set(first + second) <= set("GPIU"),
            "Incomplete, unequal or invalid review codes")
    table = Counter(a + b for a, b in zip(first, second))
    observed = sum(table[c + c] for c in "GPIU") / n
    expected = sum(first.count(c) * second.count(c) for c in "GPIU") / n**2
    return dict(n=n, first=dict(Counter(first)), second=dict(Counter(second)),
                code_pairs=dict(sorted(table.items())), both_eligible=table["GG"],
                four_way_agreement=round(observed, 6),
                four_way_kappa=round((observed - expected) / (1 - expected), 6)
                if expected < 1 else None,
                eligible_disagreements=first.count("G") + second.count("G") - 2 * table["GG"])


def verify_review(rows, frozen):
    """Bind each decision to its exact ordered public question, pair and golds."""
    require(digest(json.dumps(rows, ensure_ascii=False, indent=2)) == frozen["sha256"],
            "Review pool order or contents changed. Do not reuse the decisions.")
    require(len(rows) == len(frozen["first"]), "Missing decisions")
    return agreement(frozen["first"], frozen["second"])


def unique_aliases(group):
    """Keep one spelling of each normalized source alias, in source order."""
    aliases = {}
    for raw in group:
        if norm(raw):
            aliases.setdefault(norm(raw), " ".join(raw.split()))
    return list(aliases.values())


def cross_credit(group_a, group_b):
    """Would a reference from one branch pass a loose matcher for the other?"""
    for a in group_a:
        x = Counter(words(a).split())
        for b in group_b:
            y = Counter(words(b).split())
            if (contains(words(a), words(b)) or contains(words(b), words(a)) or
                    2 * sum((x & y).values()) >= .6 * (sum(x.values()) + sum(y.values()))):
                return True
    return False


def as_case(row):
    """Preserve the two human rewrites. Do not simulate a user or expose a key."""
    a, j, k = row["pair"]
    qid = row["id"]
    indices = [1, 0] if int(order("swap", qid), 16) % 2 else [0, 1]
    intents = [" ".join(row["intents"][i].split()) for i in indices]
    answers = [unique_aliases(row["answers"][i]) for i in indices]
    left, right = [set(map(norm, group)) for group in answers]
    require(left and right and ((left == right) if row["same"] else left.isdisjoint(right)),
            f"Answer relation mismatch for {qid}")
    require(words(intents[0]) != words(intents[1]), f"Duplicate rewrites for {qid}")
    require(not any(contains(words(q), words(alias))
                    for q in [row["question"], *intents]
                    for group in answers for alias in group), f"Answer cue in {qid}")
    return dict(id="ambigqa-" + qid, source="ambigqa", family=row["family"], split="test",
                question=" ".join(row["question"].split()), intents=intents,
                answers=answers, same=row["same"], records=[], keys=[],
                meta=dict(source_id=qid, parent_nq_id=qid, source_split="full/train",
                          revision=REV, attribution=ATTRIBUTION, license=LICENSE,
                          nq_doc_title=row["title"], annotation=a,
                          qa_indices=[(j, k)[i] for i in indices],
                          evidence="closed-book", user_reply=False,
                          review="both AI passes retained the source interpretation pair"))


def screen(pools, lock, historical):
    review = {k: verify_review(pools[k], lock["ratings"][k]) for k in POOLS}
    review["combined_test_candidates"] = agreement(
        *("".join(lock["ratings"][k][who] for k in POOLS[1:]) for who in ["first", "second"]))
    audit_ids = {x["id"] for x in pools["review100"]}
    test_candidates = {r["id"] for k in POOLS[1:] for r in pools[k]}
    blocked = set(historical) | audit_ids
    require(not test_candidates & blocked, "Audit or temporal ID in test candidate pool")
    require(len(test_candidates) == review["combined_test_candidates"]["n"],
            "Repeated test candidate")
    related = {}
    for qid, linked, label in lock["links"]:
        require(qid in test_candidates and linked in blocked and label,
                f"Unknown entity or timeline link for {qid}")
        related[qid] = "audit" if linked in audit_ids else "temporal"
    # Some separate NQ article titles still point to one franchise, team or
    # named answer. Keep one per group using the original same-first rule.
    selected = {r["id"]: r for k in POOLS[1:] for r in pools[k]}
    duplicates = set()
    grouped = set()
    for name, members in lock["within_test_entities"]:
        require(len(set(members)) >= 2 and not grouped.intersection(members)
                and set(members) <= test_candidates and name, "Invalid within-test entity group")
        grouped.update(members)
        first = min(members, key=lambda i: (not selected[i]["same"], order("test", i)))
        duplicates.update(i for i in members if i != first)
    result = []
    for k in POOLS[1:]:
        frozen = lock["ratings"][k]
        flow = Counter()
        for row, a, b in zip(pools[k], frozen["first"], frozen["second"], strict=True):
            qid = row["id"]
            if a != "G" or b != "G":
                flow["excluded_by_review"] += 1
            elif qid in related:
                flow[f"additional_{related[qid]}_links"] += 1
            elif not row["same"] and cross_credit(*row["answers"]):
                flow["cross_branch_alias_F1_or_containment"] += 1
            elif qid in duplicates:
                flow["repeated_entity"] += 1
            else:
                result.append(as_case(row))
                flow["retained"] += 1
        require(sum(flow.values()) == len(pools[k]), f"Unaccounted cases in {k}")
        review[k]["selection"] = dict(flow)
    result.sort(key=lambda r: order("test", r["meta"]["source_id"]))
    retained = {r["meta"]["source_id"] for r in result}
    require(all(len(retained.intersection(group)) == 1 for _, group in lock["within_test_entities"]),
            "Expected exactly one retained member per reviewed entity")
    require(len(result) == len({r["family"] for r in result}), "Repeated test family")
    return result, review


def prepare(cache_dir, *, write_review=False):
    """Build closed-book cases and diagnostics using only public sources and a lock."""
    sample, same, different, report = candidate_pool(cache_dir)
    pools = review_pools(sample, same, different)
    lock = read_lock()
    rows, review = screen(pools, lock, temporal_source(cache_dir))
    if write_review:
        for name, group in pools.items():
            path = Path(cache_dir) / "transfer" / f"{name}.json"
            path.write_bytes(json.dumps(group, ensure_ascii=False, indent=2).encode("utf-8"))
    n_same = sum(row["same"] for row in rows)
    report.update(
        source=ATTRIBUTION, source_url=URL, parquet_sha256=TRAIN_HASH,
        revision=REV, license=LICENSE,
        license_url="https://creativecommons.org/licenses/by-sa/3.0/",
        exclusion_sources=dict(archive_sha256_lf=ARCHIVE,
                               temporal_revision=TEMP_REV, temporal_sha256_lf=TEMP_HASH,
                               temporal_license="CC-BY-SA-4.0",
                               temporal_source="https://github.com/mikejqzhang/SituatedQA"),
        seed=SEED, blind_review=review,
        unreviewed_disjoint_reserve=len(different) - 700,
        transfer_lock_sha256=digest(canonical(lock)),
        result_sha256=digest(canonical(rows)),
        test=dict(families=len(rows), same=n_same, different=len(rows) - n_same,
                  unresolved_questions=len({words(r["question"]) for r in rows}),
                  disambiguated_questions=len({words(q) for r in rows for q in r["intents"]}),
                  unique_answer_sets=len({tuple(sorted(map(norm, g))) for r in rows
                                          for g in r["answers"]}),
                  distinct_titles=len({family_title(r["meta"]["nq_doc_title"]) for r in rows}),
                  visible_evidence=0, observed_user_replies=0),
        notes=[
            "Sample the first 100 by seeded SHA-256 order among the 420 historical candidates.",
            "Reserve their linked families and all public temporal IDs, including unselected ones.",
            "The article and text graph covers exact requests, all rewrites and token overlap.",
            "Additional entity links are conservative AI judgements with an example source ID.",
            "Within-test entity links collapse named answers, teams and franchises across articles.",
            "Keep one per linked group, preferring shared answers then seeded order.",
            "Two AI passes inspect the same public annotations independently of reader outcomes.",
            "G is plausible under source keys, P paraphrase, I incompatible, U uncertain.",
            "Both G required for the fixed 215 shared and 450 + 250 disjoint candidate panels.",
            "Drop disjoint keys with cross-credit under token containment or token F1 >= 0.6.",
            "These are full rewritten questions, not observed replies or verified user preferences.",
            "Answer keys may be stale or incomplete. No independent factual adjudication was done.",
            "Topic overlap and missed paraphrases remain possible. Original pilot IDs unavailable.",
            "No claims about pretraining exposure or the number of positive gains before inference.",
        ])
    return rows, report


def build(cache_dir: Path) -> list[dict]:
    return prepare(cache_dir)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE.parent / "cache")
    parser.add_argument("--audit", type=Path, help="Write the aggregate JSON audit")
    parser.add_argument("--review", action="store_true", help="Regenerate preselected blind panels")
    args = parser.parse_args()
    _, report = prepare(args.cache, write_review=args.review)
    content = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.audit:
        args.audit.write_bytes(content.encode("utf-8"))
    print(content)


if __name__ == "__main__":
    main()
