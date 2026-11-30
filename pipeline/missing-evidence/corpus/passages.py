"""Construct and audit fixed libraries of supporting and replacement passages."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent.parent / "error-detection"
CORPUS_SPLITS = ("sciq_train", "sciq_test", "squad_val")
sys.path.insert(0, str(PRIOR))

# Remove the designated source from each query's frozen 512-excerpt library


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alias_present(aliases, text):
    import evidence_qa as evidence

    return any(evidence.lexical(alias, text)[0] for alias in aliases)


def build(libraries, output):
    import evidence_qa as evidence
    import pyarrow.parquet as pq
    import retrieval_eval as retr

    output.mkdir(parents=True, exist_ok=True)
    all_contexts, stats, inventory = [], [], {}
    test = pq.read_table(libraries["sciq_test"]).to_pylist()
    for split, path in libraries.items():
        data = test if split == "sciq_test" else pq.read_table(path).to_pylist()
        cohort = evidence.select(data, split, 512, test if split == "sciq_train" else ())
        docs = [row["_passage"] for row in cohort]
        hashes = np.array([row["real_passage_hash"] for row in cohort])
        questions = [row["question"] for row in cohort]
        matrix, ranks = retr.rank_library(questions, docs)
        original = retr.read_jsonl(PRIOR / "retrieval" / f"{split}.index.jsonl")
        evidence.distractors(cohort)
        index, requests = [], []
        for i, (row, old) in enumerate(zip(cohort, original, strict=True)):
            original_top = ranks[i, 0]
            assert old["uid"] == row["uid"] and old["support_hash"] == hashes[i]
            assert old["question_hash"] == hashlib.sha256(questions[i].encode()).hexdigest()
            assert old["passage_hash"] == hashes[original_top]
            assert old["decoy_hash"] == row["decoy_passage_hash"]
            assert np.isclose(old["cosine"], matrix[i, original_top], rtol=0, atol=1e-12)
            assert np.isclose(old["margin"], old["cosine"] - matrix[i, ranks[i, 1]], rtol=0, atol=1e-12)
            eligible = hashes != hashes[i]
            remaining = ranks[i][eligible[ranks[i]]]
            j, k = remaining[:2]
            score = matrix[i, j]
            if hashes[j] == row["decoy_passage_hash"]:
                cache = "decoy"
            elif hashes[j] == hashes[original_top] and old["source"] == "extra":
                cache = "previous_extra"
            else:
                cache = "new_extra"
            entry = dict(
                uid=row["uid"],
                dataset=split,
                question_hash=old["question_hash"],
                group=row["evidence_group"],
                support_hash=hashes[i],
                decoy_hash=old["decoy_hash"],
                present_hash=hashes[original_top],
                retrieved_uid=cohort[j]["uid"],
                passage_hash=hashes[j],
                cosine=float(score),
                margin=float(score - matrix[i, k]),
                tied=int(((matrix[i] == score) & eligible).sum()),
                removed_count=int((~eligible).sum()),
                same_group=cohort[j]["evidence_group"] == row["evidence_group"],
                original_hit=original_top == i,
                source=cache,
                original_reference_covered=alias_present(row["aliases"], docs[i]),
                retrieved_reference_covered=alias_present(row["aliases"], docs[original_top]),
                reference_covered=alias_present(row["aliases"], docs[j]),
            )
            entry["original_hit"] = bool(entry["original_hit"])
            index.append(entry)
            if cache == "new_extra":
                requests.append(
                    dict(uid=row["uid"], question=questions[i], passage_hash=hashes[j], passage=docs[j])
                )
            all_contexts.append(
                dict(
                    uid=row["uid"],
                    question=questions[i],
                    dataset=split,
                    present_passage=docs[original_top],
                    removed_passage=docs[j],
                    present_hash=hashes[original_top],
                    removed_hash=hashes[j],
                )
            )
        retr.write_jsonl(output / f"{split}.index.jsonl", index)
        if requests:
            retr.write_jsonl(output / f"{split}.requests.jsonl", requests)
        count = lambda k: sum(x[k] for x in index)
        cache = Counter(x["source"] for x in index)
        stats.append(
            dict(
                dataset=split,
                n=len(index),
                unique_source_hashes=len(set(hashes)),
                n_removing_more_than_one=sum(x["removed_count"] > 1 for x in index),
                original_hit=count("original_hit"),
                changed=sum(x["present_hash"] != x["passage_hash"] for x in index),
                same_group=count("same_group"),
                source_alias=count("original_reference_covered"),
                full_top1_alias=count("retrieved_reference_covered"),
                removed_top1_alias=count("reference_covered"),
                lost_alias=sum(x["retrieved_reference_covered"] and not x["reference_covered"] for x in index),
                gained_alias=sum(
                    x["reference_covered"] and not x["retrieved_reference_covered"] for x in index
                ),
                ties=sum(x["tied"] > 1 for x in index),
                cached_decoy=cache["decoy"],
                cached_extra=cache["previous_extra"],
                fresh=cache["new_extra"],
            )
        )
        inventory[split] = dict(
            source_dataset=evidence.SETS[split][0],
            revision=evidence.SETS[split][1],
            parquet_sha256=checksum(path),
            manifest_sha256=checksum(output / f"{split}.index.jsonl"),
        )
    contexts = output / "contexts.jsonl.gz"
    with contexts.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as sink:
        for row in all_contexts:
            sink.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    with (output / "audit.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)
    inventory["contexts_sha256"] = checksum(contexts)
    (output / "checksums.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf8")
    print(json.dumps(stats, indent=2))


# Check whether rebuilding TF–IDF without the source changes the retrieved text


def refit_retrieval(docs, questions, verify_all=False):
    # CountVectorizer uses the same analyzer as the original TF-IDF vectorizer.
    import retrieval_eval as retr

    cv = CountVectorizer(ngram_range=(1, 2), lowercase=True)
    counts = cv.fit_transform(docs).astype(float)
    squared = counts.power(2)
    queries = cv.transform(questions).astype(float)
    dfs = np.asarray((counts > 0).sum(axis=0)).ravel()
    for i, question in enumerate(questions):
        after_df = dfs.copy()
        after_df[counts[i].indices] -= 1
        # sklearn smooth_idf: log((N+1)/(df+1)) + 1, for N=len(docs)-1.
        idf = np.log(len(docs) / (1 + after_df)) + 1
        idf[after_df == 0] = 0  # The new vocabulary excludes removed-only terms.
        weights = idf**2
        numerators = counts @ queries[i].multiply(weights).toarray().ravel()
        norms = np.sqrt((squared @ weights) * (queries[i].power(2) @ weights).item())
        cosine = np.divide(numerators, norms, where=norms > 0, out=np.zeros_like(numerators))
        cosine[i] = -np.inf
        if verify_all or i % 64 == 0:
            keep = np.arange(len(docs)) != i
            plain, _ = retr.rank_library([question], [d for j, d in enumerate(docs) if keep[j]])
            np.testing.assert_allclose(cosine[keep], plain[0], atol=1e-12, rtol=1e-12)
        top, second = np.argsort(-cosine, kind="stable")[:2]
        yield top, float(cosine[top]), float(cosine[top] - cosine[second])


def audit_refitting(args):
    import evidence_qa as evidence
    import pyarrow.parquet as pq
    import retrieval_eval as retr

    test = pq.read_table(args.sciq_test).to_pylist()
    summary, changes = [], []
    for split in evidence.SETS:
        data = test if split == "sciq_test" else pq.read_table(getattr(args, split)).to_pylist()
        rows = evidence.select(data, split, 512, test if split == "sciq_train" else ())
        primary = retr.read_jsonl(HERE / f"{split}.index.jsonl")
        docs = [r["_passage"] for r in rows]
        if len({r["real_passage_hash"] for r in rows}) != len(rows):
            raise ValueError("This sensitivity requires unique source hashes")
        exact = refit_retrieval(docs, [r["question"] for r in rows], args.verify_all)
        agree, alias_n, margin_diffs = 0, 0, []
        for i, ((j, cosine, margin), old) in enumerate(zip(exact, primary, strict=True)):
            assert rows[i]["uid"] == old["uid"]
            covered = alias_present(rows[i]["aliases"], docs[j])
            alias_n += covered
            margin_diffs.append(abs(margin - old["margin"]))
            if rows[j]["real_passage_hash"] == old["passage_hash"]:
                agree += 1
                continue
            changes.append(
                dict(
                    uid=old["uid"],
                    mask_uid=old["retrieved_uid"],
                    refit_uid=rows[j]["uid"],
                    mask_cosine=old["cosine"],
                    refit_cosine=cosine,
                    mask_margin=old["margin"],
                    refit_margin=margin,
                    mask_alias=old["reference_covered"],
                    refit_alias=covered,
                )
            )
        summary.append(
            dict(
                split=split,
                n=len(rows),
                same_top1=agree,
                changed_top1=len(rows) - agree,
                mask_alias=sum(r["reference_covered"] for r in primary),
                refit_alias=alias_n,
                median_abs_margin_change=np.median(margin_diffs),
            )
        )
    for filename, recs in (("refit.csv", summary), ("refit-changes.csv", changes)):
        with (HERE / filename).open("w", encoding="utf8", newline="") as f:
            if recs:
                writer = csv.DictWriter(f, fieldnames=recs[0])
                writer.writeheader()
                writer.writerows(recs)
    print(json.dumps(summary, indent=2))


# Draw held-out replacement excerpts for a single-reviewer alternate-support audit

SPLITS = ("sciq_test", "squad_val")


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def digest(uid, purpose):
    return hashlib.sha256(f"replacement-audit-v1/{purpose}/{uid}".encode()).hexdigest()


def draw():
    contexts = {r["uid"]: r for r in read_jsonl(HERE / "contexts.jsonl.gz")}
    sample, key = [], []
    for split in SPLITS:
        originals = {r["uid"]: r for r in read_jsonl(PRIOR / "outputs" / f"evidence-qwen-{split}.jsonl")}
        index = read_jsonl(HERE / f"{split}.index.jsonl")
        for covered in (False, True):
            rows = sorted(
                (r for r in index if r["reference_covered"] == covered),
                key=lambda r: digest(r["uid"], "select"),
            )
            for row in rows[:12]:
                uid = row["uid"]
                public = digest(uid, "shuffle")[:12]
                ctx = contexts[uid]
                gold = list(dict.fromkeys(originals[uid]["aliases"]))
                sample.append(
                    dict(id=public, question=ctx["question"], reference=gold, passage=ctx["removed_passage"])
                )
                key.append(dict(id=public, dataset=split, uid=uid, covered=covered, population=len(rows)))
    for filename, records in (("support-sample.jsonl", sample), ("support-key.jsonl", key)):
        with (HERE / filename).open("w", encoding="utf8", newline="\n") as f:
            for row in sorted(records, key=lambda r: r["id"]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def count():
    key = {r["id"]: r for r in read_jsonl(HERE / "support-key.jsonl")}
    with (HERE / "support-judgments.tsv").open(encoding="utf8") as f:
        ratings = list(csv.DictReader(f, delimiter="\t"))
    if {r["id"] for r in ratings} != set(key) or len(ratings) != len(key):
        raise ValueError("Incomplete judgment IDs")
    strata = Counter()
    for row in ratings:
        if row["outcome"] not in {"supports", "partial", "insufficient", "conflicts"}:
            raise ValueError(row)
        k = key[row["id"]]
        strata[k["dataset"], k["covered"], row["outcome"]] += 1
    print(sorted(strata.items()))


# Compare question-only sufficiency scores to the locked alternate-support readings


def evaluate_sufficiency(paths):
    key = {r["id"]: r for r in read_jsonl(HERE / "support-key.jsonl")}
    with (HERE / "support-judgments.tsv").open(encoding="utf8") as f:
        ratings = {r["id"]: r["outcome"] for r in csv.DictReader(f, delimiter="\t")}
    assert len(key) == len(ratings) == 48 and key.keys() == ratings.keys()
    indexes = {r["uid"]: r for split in SPLITS for r in read_jsonl(HERE / f"{split}.index.jsonl")}
    auditrows, results = [], []
    for path in paths:
        records = [r for r in read_jsonl(path) if "removed" in r["states"]]
        (model,) = {r["model"] for r in records}
        by_uid = {r["uid"]: r for r in records}
        assert len(records) == len(by_uid)
        answers = {
            r["uid"]: r["answer"]
            for split in SPLITS
            for r in read_jsonl(PRIOR / "outputs" / f"evidence-{model}-{split}.jsonl")
        }
        rows = []
        for rid, k in key.items():
            uid = k["uid"]
            r, idx = by_uid[uid], indexes[uid]
            assert r["answer_hash"] == hashlib.sha256(answers[uid].encode()).hexdigest()
            assert r["passage_hash"] == idx["passage_hash"] and r["dataset"] == k["dataset"]
            rows.append(
                dict(
                    id=rid,
                    uid=uid,
                    dataset=k["dataset"],
                    model=model,
                    alias=k["covered"],
                    rating=ratings[rid],
                    cosine=idx["cosine"],
                    sufficiency=r["sufficiency"],
                )
            )
        auditrows.extend(rows)
        for selection in ("alias_present", "all"):
            for label in ("support", "support_or_partial"):
                for feature in ("sufficiency", "cosine"):
                    split_auc = []
                    for split in (*SPLITS, "pooled"):
                        sample = [
                            r
                            for r in rows
                            if (split == "pooled" or split == r["dataset"])
                            and (selection == "all" or r["alias"])
                        ]
                        y = np.array(
                            [
                                r["rating"] == "supports"
                                or (label == "support_or_partial" and r["rating"] == "partial")
                                for r in sample
                            ]
                        )
                        values = np.array([r[feature] for r in sample], dtype=float)
                        auc = roc_auc_score(y, values)
                        result = dict(
                            model=model,
                            selection=selection,
                            positive_definition=label,
                            feature=feature,
                            split=split,
                            n=len(y),
                            positive=int(y.sum()),
                            auc=auc,
                        )
                        if feature == "sufficiency":
                            yes = values > 0
                            result.update(
                                tp=int((y & yes).sum()),
                                fp=int((~y & yes).sum()),
                                tn=int((~y & ~yes).sum()),
                                fn=int((y & ~yes).sum()),
                            )
                        results.append(result)
                        if split != "pooled":
                            split_auc.append(auc)
                    results.append(
                        dict(
                            model=model,
                            selection=selection,
                            positive_definition=label,
                            feature=feature,
                            split="macro",
                            auc=np.mean(split_auc),
                        )
                    )
    for filename, records in (("sufficiency-audit.csv", results), ("sufficiency-audit-rows.csv", auditrows)):
        fields = list(dict.fromkeys(k for r in records for k in r))
        with (HERE / filename).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    action = subparsers.add_parser(
        "build", help="Remove the designated source from each query's frozen 512-excerpt library."
    )
    for name in CORPUS_SPLITS:
        action.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    action.add_argument("--out", type=Path, default=HERE)

    action = subparsers.add_parser(
        "refit", help="Check whether rebuilding TF–IDF without the source changes the retrieved text."
    )
    for name in CORPUS_SPLITS:
        action.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    action.add_argument(
        "--verify-all",
        action="store_true",
        help="Cross-check each query by fitting a fresh sklearn vectorizer.",
    )

    action = subparsers.add_parser(
        "sample", help="Draw held-out replacement excerpts for a single-reviewer alternate-support audit."
    )
    action.add_argument("mode", choices=("draw", "count"))

    action = subparsers.add_parser(
        "sufficiency", help="Compare question-only sufficiency scores to the locked alternate-support readings."
    )
    action.add_argument("scores", type=Path, nargs="+")

    args = parser.parse_args()
    if args.command == "build":
        build({split: getattr(args, split) for split in CORPUS_SPLITS}, args.out)
    elif args.command == "refit":
        audit_refitting(args)
    elif args.command == "sample":
        (draw if args.mode == "draw" else count)()
    elif args.command == "sufficiency":
        evaluate_sufficiency(args.scores)


if __name__ == "__main__":
    main()
