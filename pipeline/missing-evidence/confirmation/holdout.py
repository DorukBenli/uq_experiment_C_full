"""Construct, score and evaluate the independent SciQ confirmation cohort."""

import argparse
import gzip
import hashlib
import json
import platform
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(PIPE / "error-detection")]

import confidence as cal
import endings as bi

# Build the previously unseen SciQ question cohort and its paired passages


def read_cohort_records(path):
    return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines()]


def build(parquet):
    import evidence_qa as evidence
    import pyarrow.parquet as pq
    import retrieval_eval as retrieval

    data = pq.read_table(parquet).to_pylist()
    previous = {
        s: read_cohort_records(PIPE / "error-detection" / "outputs" / f"evidence-qwen-{s}.jsonl")
        for s in ("sciq_train", "sciq_test")
    }
    legacy = read_cohort_records(PIPE / "termination" / "experiments" / "sciq-confirmation" / "questions.jsonl")
    forbidden_q = {evidence.norm(r["question"]) for rows in previous.values() for r in rows}
    forbidden_p = {r["real_passage_hash"] for rows in previous.values() for r in rows}
    for r in legacy:
        row = data[r["id"]]
        assert evidence.norm(row["question"]) == evidence.norm(r["question"])
        forbidden_q.add(evidence.norm(r["question"]))
        forbidden_p.add(evidence.passage_key(evidence.excerpt(row["support"])[0]))
    seen_q, seen_p = set(forbidden_q), set(forbidden_p)
    ids = list(range(len(data)))
    random.Random(830227).shuffle(ids)
    rows, docs = [], []
    for i in ids:
        row = data[i]
        q = row["question"].strip()
        p = evidence.excerpt(row["support"])[0]
        qk, pk = evidence.norm(q), evidence.passage_key(p)
        if not qk or not p or qk in seen_q or pk in seen_p or not evidence.norm(row["correct_answer"]):
            continue
        seen_q.add(qk)
        seen_p.add(pk)
        rows.append(
            dict(
                uid=f"sciq_test:{i}",
                question=q,
                aliases=[row["correct_answer"]],
                source_hash=pk,
                evidence_group="sciq:" + pk,
            )
        )
        docs.append(p)
        if len(rows) == 256:
            break
    assert len(rows) == 256
    doc_uids = [r["uid"] for r in rows]
    for r in sorted(
        previous["sciq_test"],
        key=lambda r: hashlib.sha256(("fresh-sciq-padding-v1/" + r["uid"]).encode()).digest(),
    )[:256]:
        raw = data[r["index"]]
        text = evidence.excerpt(raw["support"])[0]
        assert evidence.passage_key(text) == r["real_passage_hash"]
        docs.append(text)
        doc_uids.append(r["uid"])
    keys = [evidence.passage_key(p) for p in docs]
    assert len(docs) == len(set(keys)) == len(set(doc_uids)) == 512
    sim, ranks = retrieval.rank_library([r["question"] for r in rows], docs)
    for i, r in enumerate(rows):
        ranked = ranks[i]
        for state, ordered in (("present", ranked), ("removed", ranked[ranked != i])):
            j, k = ordered[:2]
            r[state] = dict(
                passage=docs[j],
                passage_hash=keys[j],
                passage_uid=doc_uids[j],
                retrieval_cosine=float(sim[i, j]),
                retrieval_margin=float(sim[i, j] - sim[i, k]),
            )
    path = HERE / "cohort.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as dest:
        for r in rows:
            dest.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
    metadata = dict(
        dataset=evidence.SCIQ,
        seed=830227,
        n=len(rows),
        library_n=len(keys),
        background_uids=doc_uids[256:],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        parquet_sha256=hashlib.sha256(parquet.read_bytes()).hexdigest(),
        eligible_no_support_overlap=not bool({r["source_hash"] for r in rows} & forbidden_p),
        eligible_no_question_overlap=not bool({evidence.norm(r["question"]) for r in rows} & forbidden_q),
        intact_hits=sum(r["present"]["passage_hash"] == r["source_hash"] for r in rows),
    )
    path.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    print(metadata["n"], metadata["intact_hits"], metadata["sha256"])


# Generate and score 256 prospective SciQ answers under frozen retrieval states

EXPECTED = "a27c717f21f402782c8d29a695201490091a6eb4b87a26d51a2dc95ee7192553"


STATES = ("present", "removed")


COMPONENTS = ("mean_lp", "sum_lp", "verify", "contains", "overlap")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bar_tasks(generated, cohort, tok, events):
    import evidence_scoring as boundary
    import runner

    unique = {}
    for gen, item in zip(generated, cohort, strict=True):
        for state in STATES:
            ctx = item[state]
            unique[gen["uid"], ctx["passage_hash"]] = dict(
                uid=gen["uid"], question=gen["question"], answer=gen["answer"], passage=ctx["passage"]
            )
    rows = list(unique.values())
    tasks = boundary.make_boundary_tasks(rows, tok, events)
    lookup = {key: i for i, key in enumerate(unique)}
    for gen in generated:
        i = len(rows)
        lookup[gen["uid"], "closed"] = i
        rows.append(dict(bar_replay=False, bar_mean_lp=None, bar_literal=None, bar_printed=None))
        encoded = runner.encode_replay(tok, runner.prompt(gen["question"], "bar"), gen["answer"])
        if encoded:
            ids, n = encoded
            tasks.append((ids + events["bar_exact"], n, len(ids), i))
    tasks.sort(key=lambda task: len(task[0]))
    return rows, tasks, lookup


def bar_features(row):
    return dict(
        bar_mean_lp=row["bar_mean_lp"],
        bar_printed=row["bar_printed"],
        bar_literal=row["bar_literal"],
        bar_missing=not row["bar_replay"],
    )


def score_confirmation(a):
    import evidence_qa as evidence
    import evidence_scoring as boundary
    import runner
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if (
        not torch.cuda.is_available()
        or a.batch < 1
        or a.out.exists()
        or a.out.with_suffix(".meta.json").exists()
    ):
        raise ValueError("Expected CUDA, a positive batch size and a new output file")
    if sha(a.cohort) != EXPECTED:
        raise ValueError("The confirmation cohort differs from the locked manifest")
    with gzip.open(a.cohort, "rt", encoding="utf8") as f:
        cohort = [json.loads(line) for line in f]
    if len(cohort) != 256 or len({r["uid"] for r in cohort}) != 256:
        raise ValueError("Expected 256 unique queries")
    for row in cohort:
        assert row["source_hash"] != row["removed"]["passage_hash"]
        assert all(evidence.passage_key(row[s]["passage"]) == row[s]["passage_hash"] for s in STATES)
    generated = [
        dict(
            uid=r["uid"],
            question=r["question"],
            aliases=[],
            _passage=r["present"]["passage"],
            _decoy=r["removed"]["passage"],
        )
        for r in cohort
    ]
    start = time.monotonic()
    name, rev = runner.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=rev, torch_dtype=dtype, device_map={"": "cuda"}
    ).eval()
    events, eos = runner.vocabulary(tok, model)
    runner.generate(generated, model, tok, events, eos, a.batch)
    evidence.score(generated, model, tok, a.batch)
    rows, tasks, lookup = bar_tasks(generated, cohort, tok, events)
    boundary.score_boundary_batches(tasks, rows, model, tok, events, a.batch)
    torch.cuda.synchronize()
    output = []
    for gen, item in zip(generated, cohort, strict=True):
        uid = gen["uid"]
        labels = runner.archive.labels(gen["answer"], item["aliases"])
        base = {
            k: gen[k]
            for k in (
                "uid",
                "question",
                "answer",
                "n_tokens",
                "gen_mean_lp",
                "gen_mean_entropy",
                "empty",
                "capped",
                "none_mean_lp",
                "none_sum_lp",
                "none_verify",
            )
        }
        closed = bar_features(rows[lookup[uid, "closed"]])
        r = dict(
            **base,
            model=a.model,
            aliases=item["aliases"],
            evidence_group=item["evidence_group"],
            source_hash=item["source_hash"],
            unclean=not gen["clean"],
            no_replay=gen["none_mean_lp"] is None,
            **labels,
            **{"closed_" + k: v for k, v in closed.items()},
        )
        for state in STATES:
            ctx = item[state]
            prefix = (
                "real"
                if state == "present" or ctx["passage_hash"] == item["present"]["passage_hash"]
                else "decoy"
            )
            r[state] = dict(
                passage_hash=ctx["passage_hash"],
                retrieval_cosine=ctx["retrieval_cosine"],
                retrieval_margin=ctx["retrieval_margin"],
                **{"ctx_" + k: gen[prefix + "_" + k] for k in COMPONENTS},
                **bar_features(rows[lookup[uid, ctx["passage_hash"]]]),
            )
        output.append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    partial = a.out.with_name(a.out.name + ".partial")
    with partial.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as dst:
        for r in output:
            dst.write((json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n").encode())
    partial.replace(a.out)
    meta = dict(
        n=len(output),
        model=name,
        revision=rev,
        model_key=a.model,
        gpu=torch.cuda.get_device_name(),
        dtype=str(dtype),
        batch=a.batch,
        seconds=time.monotonic() - start,
        cohort_sha256=sha(a.cohort),
        bar_unique=len(rows),
        bar_replayable=len(tasks),
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        sources={
            f.name: sha(f)
            for f in map(
                Path, [__file__, evidence.__file__, boundary.__file__, runner.__file__, runner.archive.__file__]
            )
        },
        sha256=sha(a.out),
    )
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(json.dumps(meta), flush=True)


# Apply immutable SciQ-source delimiter heads to a disjoint SciQ confirmation cohort


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def read_scores(path):
    loader = gzip.open if path.suffix == ".gz" else open
    with loader(path, "rt", encoding="utf8") as stream:
        return [json.loads(s) for s in stream if s.strip()]


def evaluate_confirmation(a):
    # This routine intentionally exposes no fitting call or source label lookup.
    heads = json.loads(a.heads.read_text(encoding="utf8"))
    primary_path = cal.HERE / "boundary/heads.json"
    seal = json.loads((cal.HERE / "confirmation/frozen-source.json").read_text(encoding="utf8"))
    identity_seal = json.loads((cal.HERE / "confirmation/frozen-identity.json").read_text(encoding="utf8"))
    if digest_file(primary_path) != seal["source_heads_sha256"]:
        raise ValueError("Previously frozen primary heads changed")
    if digest_file(a.heads) != identity_seal["combined_heads_sha256"]:
        raise ValueError("Previously frozen joint head artifact changed")
    primary_heads = json.loads(primary_path.read_text(encoding="utf8"))
    qwen_path = cal.HERE / "confirmation/frozen-identity-qwen.json"
    if digest_file(qwen_path) != identity_seal["qwen_heads_sha256"]:
        raise ValueError("Previously frozen Qwen identity heads changed")
    qwen_frozen = json.loads(qwen_path.read_text(encoding="utf8"))
    for key, group in heads.items():
        if any(group[name] != primary_heads[key][name] for name in ("content", "printed")):
            raise ValueError(f"Primary confirmation parameters differ from their frozen source at {key}")
        if key.startswith("qwen_") and group != qwen_frozen[key]:
            raise ValueError(f"Qwen identity parameters differ from frozen source at {key}")
    old_q, old_sources = set(), set()
    for split in ("sciq_train", "sciq_test", "squad_val"):
        for r in read_scores(cal.EARLIER / "outputs" / f"evidence-qwen-{split}.jsonl"):
            old_q.add(normalize(r["question"]))
            old_sources.add(r["real_passage_hash"])
    outputs = {}
    identities = {}
    input_digests = {}
    for path in a.inputs:
        data = read_scores(path)
        models = {r["model"] for r in data}
        if len(models) != 1 or len(data) != 256:
            raise ValueError(f"Expected one checkpoint and 256 rows in {path}")
        model = models.pop()
        if model in identities:
            raise ValueError("Duplicate checkpoint supplied")
        new_q = {normalize(r["question"]) for r in data}
        new_sources = {r["source_hash"] for r in data}
        if (
            len(new_q) != len(data)
            or len(new_sources) != len(data)
            or new_q & old_q
            or new_sources & old_sources
        ):
            raise ValueError("Unexpected duplicate or development overlap")
        identities[model] = sorted((r["uid"], r["question"], r["source_hash"]) for r in data)
        views = []
        for state in ("present", "removed"):
            frame = pd.DataFrame(
                [{**{k: v for k, v in r.items() if k not in ("present", "removed")}, **r[state]} for r in data]
            )
            if state == "removed" and (frame.passage_hash == frame.source_hash).any():
                raise ValueError("Source paragraph survived removal")
            views.append(frame)
        evaluated = bi.evaluate_pair(model, "sciq_confirmation", views, heads, a.boot)
        for k, v in evaluated.items():
            outputs.setdefault(k, []).extend(v)
        input_digests[model] = digest_file(path)
    if len(identities) > 1 and identities["qwen"] != identities["llama"]:
        raise ValueError("Checkpoints scored different questions")
    bi.write_tables(a.out, outputs)
    (a.out / "inputs.json").write_text(
        json.dumps(
            dict(
                heads_sha256=digest_file(a.heads),
                frozen_primary_heads_sha256=seal["source_heads_sha256"],
                inputs_sha256=input_digests,
                new_questions=len(identities[next(iter(identities))]),
                overlap_with_prior_qa_questions=0,
                overlap_with_prior_qa_source_hashes=0,
            ),
            indent=2,
        ),
        encoding="utf8",
    )


# Exploratory raw delimiter AUROC on the fresh questions after primary scoring


def evaluate_raw_auroc():
    rows = []
    for model in ("qwen", "llama"):
        obs = read_scores(HERE / f"{model}.jsonl.gz")
        eligible = [r for r in obs if not any(r[st]["bar_missing"] for st in ("present", "removed"))]
        w = cal.bootstrap_weights([r["evidence_group"] for r in eligible], 2000)
        for label in cal.OUTCOMES:
            y = np.array([int(r[label]) for r in eligible])
            out = {}
            for k in ("bar_printed", "bar_literal", "bar_mean_lp"):
                preds = tuple(np.array([r[st][k] for r in eligible]) for st in ("present", "removed"))
                out[k] = bi.raw_auc_rates(y, preds, w)
            for rate in (0, 0.5, 1):
                delta = out["bar_printed"][rate] - out["bar_literal"][rate]
                rows.append(
                    dict(
                        model=model,
                        split="sciq_confirmation",
                        label=label,
                        rate=rate,
                        n=len(y),
                        printed_auc=out["bar_printed"][rate][0],
                        literal_auc=out["bar_literal"][rate][0],
                        content_auc=out["bar_mean_lp"][rate][0],
                        **cal.stats(delta),
                    )
                )
    pd.DataFrame(rows).to_csv(HERE / "results/exploratory-raw.csv", index=False)


# Post-hoc resampling precision check of fresh SciQ paired Brier contrasts


def evaluate_intervals():
    data = pd.read_csv(HERE / "results/predictions.csv.gz")
    summaries = []
    count = 100_000
    for (model, label), df in data.groupby(["model", "label"]):
        changes = {}
        for name, ref in (("printed", "content"), ("identity_printed", "identity")):
            first = df[df.method == name].set_index("uid").sort_index()
            second = df[df.method == ref].set_index("uid").reindex(first.index)
            np.testing.assert_array_equal(first.y, second.y)
            y = first.y.to_numpy()
            a = ((first.present - y) ** 2 + (first.removed - y) ** 2) / 2
            b = ((second.present - y) ** 2 + (second.removed - y) ** 2) / 2
            changes[name] = np.asarray(a - b)
        arr = np.column_stack(list(changes.values()))
        n = len(arr)
        rng = np.random.default_rng(9031706)
        dist = np.zeros((count, arr.shape[1]))
        for start in range(0, count, 4096):
            size = min(4096, count - start)
            ix = rng.integers(n, size=(size, n))
            dist[start : start + size] = arr[ix].mean(1)
        for j, name in enumerate(changes):
            mean = float(arr[:, j].mean())
            std = float(arr[:, j].std(ddof=1) / np.sqrt(n))
            lo, hi = np.quantile(dist[:, j], [0.025, 0.975])
            radius = t.ppf(0.975, n - 1) * std
            summaries.append(
                dict(
                    model=model,
                    label=label,
                    method=name,
                    n=n,
                    draws=count,
                    seed=9031706,
                    estimate=mean,
                    percentile_lo=lo,
                    percentile_hi=hi,
                    paired_t_lo=mean - radius,
                    paired_t_hi=mean + radius,
                    bootstrap_fraction_above_zero=(dist[:, j] >= 0).mean(),
                )
            )
    pd.DataFrame(summaries).to_csv(HERE / "results/interval-sensitivity.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    action = subparsers.add_parser(
        "build", help="Build the previously unseen SciQ question cohort and its paired passages."
    )
    action.add_argument("test_parquet", type=Path)

    action = subparsers.add_parser(
        "score", help="Generate and score 256 prospective SciQ answers under frozen retrieval states."
    )
    action.add_argument("--model", choices=("qwen", "llama"), required=True)
    action.add_argument("--cohort", type=Path, default=HERE / "cohort.jsonl.gz")
    action.add_argument("--batch", type=int, default=12)
    action.add_argument("--out", type=Path, required=True)

    action = subparsers.add_parser(
        "evaluate", help="Apply immutable SciQ-source delimiter heads to a disjoint SciQ confirmation cohort."
    )
    action.add_argument("--inputs", nargs="+", type=Path, required=True)
    action.add_argument("--heads", type=Path, default=cal.HERE / "boundary-identity/heads.json")
    action.add_argument("--out", type=Path, required=True)
    action.add_argument("--boot", type=int, default=2000)

    subparsers.add_parser(
        "raw-auroc", help="Exploratory raw delimiter AUROC on the fresh questions after primary scoring."
    )

    subparsers.add_parser(
        "intervals", help="Post-hoc resampling precision check of fresh SciQ paired Brier contrasts."
    )

    args = parser.parse_args()
    if args.command == "build":
        build(args.test_parquet)
    elif args.command == "score":
        score_confirmation(args)
    elif args.command == "evaluate":
        evaluate_confirmation(args)
    elif args.command == "raw-auroc":
        evaluate_raw_auroc()
    elif args.command == "intervals":
        evaluate_intervals()


if __name__ == "__main__":
    main()
