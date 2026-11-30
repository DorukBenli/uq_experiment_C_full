"""Score and analyze BoolQ choices under source withdrawal and reversed prompt order."""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# Score a binary answer before and after evidence retrieval on a pinned BoolQ cohort

DATA = "google/boolq"


REV = "35b264d03638db9f4ce671b711558bf7ff0f80d5"


CHECKPOINTS = {
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "llama": ("unsloth/Meta-Llama-3.1-8B", "e9a141a2091ea561b96483212645a2a05e6f99fc"),
}


DEMO = (
    "Answer the question with Yes or No.\n"
    "Question: Is water a liquid at room temperature?\nAnswer: Yes\n"
    "Question: Does a triangle have four sides?\nAnswer: No\n"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def load_splits(parquet_dir):
    from datasets import load_dataset

    if parquet_dir is None:
        ds = load_dataset(DATA, revision=REV)
        return {s: list(ds[s]) for s in ("train", "validation")}
    import pyarrow.parquet as pq

    data = {}
    for name in ("train", "validation"):
        paths = sorted(parquet_dir.rglob(name + "*.parquet"))
        if not paths:
            raise FileNotFoundError(f"Expected {name}*.parquet below {parquet_dir}")
        data[name] = [r for path in paths for r in pq.read_table(path).to_pylist()]
    return data


def cohorts(data, n):
    held_questions = {key(r["question"]) for r in data["validation"]}
    held_passages = {key(r["passage"]) for r in data["validation"]}
    splits = {}
    for split, items in data.items():
        seen_q = set(held_questions) if split == "train" else set()
        seen_p = set(held_passages) if split == "train" else set()
        order = sorted(range(len(items)), key=lambda i: digest(f"boolq-fixed-answer-v1|{split}|{i}".encode()))
        out = []
        for i in order:
            r = items[i]
            q, passage = (" ".join(r[col].split()) for col in ("question", "passage"))
            qk, pk = key(q), key(passage)
            if not qk or not pk or qk in seen_q or pk in seen_p:
                continue
            if not isinstance(r["answer"], (bool, np.bool_)):
                raise ValueError("BoolQ answer must be a human binary label")
            seen_q.add(qk)
            seen_p.add(pk)
            out.append(
                dict(
                    uid=f"{split}:{i}",
                    split=split,
                    question=q,
                    passage=passage,
                    question_hash=digest(qk.encode()),
                    source_hash=digest(pk.encode()),
                    label_yes=int(r["answer"]),
                )
            )
            if len(out) == n:
                break
        if len(out) != n:
            raise ValueError(f"Only {len(out)} eligible rows in {split}")
        splits[split] = out
    return splits


def retrieve(rows):
    enc = TfidfVectorizer(ngram_range=(1, 2), norm="l2")
    mat = enc.fit_transform([r["passage"] for r in rows])
    scores = (enc.transform([r["question"] for r in rows]) @ mat.T).toarray()
    ranking = np.argsort(-scores, axis=1, kind="stable")
    for i, r in enumerate(rows):
        ordered = ranking[i]
        for state, order in (("intact", ordered), ("removed", ordered[ordered != i])):
            j, k = order[:2]
            r[state + "_idx"] = int(j)
            r[state + "_uid"] = rows[j]["uid"]
            r[state + "_cosine"] = float(scores[i, j])
            r[state + "_gap"] = float(scores[i, j] - scores[i, k])


def prompt(question, passage=""):
    extra = f"Passage: {passage}\n" if passage else ""
    return DEMO + extra + f"Question: {question.rstrip('?')}?\nAnswer:"


def margins(tasks, model, tokenizer, bs):
    import torch

    targets = [tokenizer.encode(word, add_special_tokens=False) for word in (" Yes", " No")]
    if not all(len(t) == 1 for t in targets) or targets[0] == targets[1]:
        raise ValueError(f"Expected distinct, one-token continuations: {targets}")
    answer_ids = [t[0] for t in targets]
    seqs = sorted(
        ((slot, tokenizer.encode(x, add_special_tokens=True)) for slot, x in tasks), key=lambda x: len(x[1])
    )
    # Every prompt ends at the same literal boundary. Verify context-sensitive tokenization.
    sample = tasks[0][1]
    base = tokenizer.encode(sample, add_special_tokens=True)
    for word, t in zip((" Yes", " No"), answer_ids):
        assert tokenizer.encode(sample + word, add_special_tokens=True) == base + [t]
    result = {}
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.inference_mode():
        for start in range(0, len(seqs), bs):
            batch = seqs[start : start + bs]
            width = max(len(ids) for _, ids in batch)
            lengths = torch.tensor([len(ids) for _, ids in batch], device=model.device)
            ids = torch.tensor([seq + [pad] * (width - len(seq)) for _, seq in batch], device=model.device)
            mask = (torch.arange(width, device=model.device)[None] < lengths[:, None]).long()
            hidden = model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(batch), device=model.device), lengths - 1]
            logits = model.get_output_embeddings()(last)[:, answer_ids].float()
            for (slot, _), value in zip(batch, (logits[:, 0] - logits[:, 1]).tolist()):
                result[slot] = value
    return result, answer_ids, max(len(ids) for _, ids in seqs)


def score_choices(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or args.batch < 1 or args.n < 3:
        raise ValueError("Need a GPU, positive batch size and at least three documents.")
    meta_path = args.out.with_name(args.out.name + ".meta.json")
    if args.out.exists() or meta_path.exists():
        raise FileExistsError(args.out)
    then = time.monotonic()
    rows_by_split = cohorts(load_splits(args.parquet_dir), args.n)
    checkpoint, revision = CHECKPOINTS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, revision=revision, torch_dtype=dtype, device_map={"": "cuda"}
    ).eval()
    all_rows, task_counts, widths = [], {}, {}
    for split, rows in rows_by_split.items():
        retrieve(rows)
        prompts = {}
        for i, r in enumerate(rows):
            prompts[i, -1] = prompt(r["question"])
            for state in ("intact", "removed"):
                j = r[state + "_idx"]
                prompts[i, j] = prompt(r["question"], rows[j]["passage"])
        vals, token_ids, width = margins(list(prompts.items()), model, tokenizer, args.batch)
        for i, r in enumerate(rows):
            closed = vals[i, -1]
            r["yes"] = int(closed >= 0)
            r["correct"] = int(r["yes"] == r["label_yes"])
            sign = 1 if r["yes"] else -1
            r["closed_margin"] = closed * sign
            for state in ("intact", "removed"):
                r[state + "_margin"] = sign * vals[i, r.pop(state + "_idx")]
            r["model"] = args.model
            del r["passage"]
        all_rows.extend(rows)
        task_counts[split], widths[split] = len(prompts), width
        print(f"Scored {len(rows)} {split} answers, {len(prompts)} unique prompts", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".partial")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(args.out)
    torch.cuda.synchronize()
    meta = dict(
        model=checkpoint,
        model_revision=revision,
        dataset=DATA,
        revision=REV,
        uid_source_sha256=digest("\n".join(r["uid"] + " " + r["source_hash"] for r in all_rows).encode()),
        selected_question_sha256=digest("\n".join(r["question_hash"] for r in all_rows).encode()),
        sha256=digest(args.out.read_bytes()),
        num_per_split=args.n,
        unique_prompts=task_counts,
        max_prompt_tokens=widths,
        token_ids_yes_no=token_ids,
        gpu=torch.cuda.get_device_name(),
        dtype=str(dtype),
        batch=args.batch,
        seconds=time.monotonic() - then,
        versions={
            p: importlib.metadata.version(p) for p in ("torch", "transformers", "datasets", "scikit-learn")
        },
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(meta)


# Reverse only demonstration order while scoring each previously frozen BoolQ answer


def reverse_prompt(question, passage=""):
    original = prompt(question, passage)
    samples = DEMO.splitlines(keepends=True)
    if len(samples) != 5 or samples[2] != "Answer: Yes\n" or samples[4] != "Answer: No\n":
        raise ValueError("The pinned two-demonstration prompt changed")
    swapped = "".join(samples[:1] + samples[3:5] + samples[1:3])
    return swapped + original[len(DEMO) :]


def score_reversed_order(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = time.monotonic()
    if not torch.cuda.is_available() or args.batch < 1:
        raise ValueError("This replay requires CUDA and a positive batch size")
    meta_path = args.out.with_name(args.out.name + ".meta.json")
    if args.out.exists() or meta_path.exists():
        raise FileExistsError(args.out)
    base_meta = json.loads(args.reference.with_name(args.reference.name + ".meta.json").read_text())
    if digest(args.reference.read_bytes()) != base_meta["sha256"]:
        raise ValueError("Original JSONL archive digest mismatch")
    with gzip.open(args.reference, "rt", encoding="utf-8") as f:
        base = {r["uid"]: r for r in map(json.loads, f)}
    if not len(base) == 1024 or {r["model"] for r in base.values()} != {args.model}:
        raise ValueError("Expected 1024 original answers for the selected checkpoint")
    source = cohorts(load_splits(args.parquet_dir), 512)
    checkpoint, rev = CHECKPOINTS[args.model]
    assert base_meta["model_revision"] == rev and base_meta["revision"] == REV
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, revision=rev, torch_dtype=dtype, device_map={"": "cuda"}
    ).eval()
    output, counts, widths = [], {}, {}
    for split, rows in source.items():
        retrieve(rows)
        prompts = {}
        for i, r in enumerate(rows):
            orig = base[r["uid"]]
            fields = (
                "question_hash",
                "source_hash",
                "label_yes",
                "intact_uid",
                "removed_uid",
                "intact_cosine",
                "removed_cosine",
                "intact_gap",
                "removed_gap",
            )
            if any(r[k] != orig[k] for k in fields):
                raise ValueError(f"Replay differs from original retrieval or benchmark at {r['uid']}")
            prompts[i, -1] = reverse_prompt(r["question"])
            for s in score_states:
                j = r[s + "_idx"]
                prompts[i, j] = reverse_prompt(r["question"], rows[j]["passage"])
        prompt_margins, token_ids, width = margins(list(prompts.items()), model, tokenizer, args.batch)
        if token_ids != base_meta["token_ids_yes_no"]:
            raise ValueError("Answer tokens changed")
        counts[split], widths[split] = len(prompts), width
        for i, r in enumerate(rows):
            orig = base[r["uid"]]
            sign = 1 if orig["yes"] else -1
            rec = dict(
                uid=r["uid"],
                model=args.model,
                yes=orig["yes"],
                correct=orig["correct"],
                reversed_argmax_yes=int(prompt_margins[i, -1] >= 0),
                closed_margin=sign * prompt_margins[i, -1],
            )
            for s in score_states:
                rec[s + "_margin"] = sign * prompt_margins[i, r[s + "_idx"]]
            output.append(rec)
        print(f"Scored reversed verifier on {len(rows)} frozen {split} answers", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")
    with gzip.open(partial, "wt", encoding="utf-8", newline="\n") as f:
        for row in output:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    partial.replace(args.out)
    torch.cuda.synchronize()
    meta = dict(
        model=checkpoint,
        model_revision=rev,
        revision=REV,
        original_sha256=base_meta["sha256"],
        sha256=digest(args.out.read_bytes()),
        unique_prompts=counts,
        max_prompt_tokens=widths,
        token_ids_yes_no=token_ids,
        gpu=torch.cuda.get_device_name(),
        dtype=str(dtype),
        batch=args.batch,
        seconds=time.monotonic() - start,
        versions={
            p: importlib.metadata.version(p) for p in ("torch", "transformers", "scikit-learn", "datasets")
        },
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(meta)


score_states = ("intact", "removed")


# Fit frozen BoolQ confidence predictors and evaluate paired evidence interventions

ENDPOINTS = ("intact", "removed")


MODELS = ("qwen", "llama")


METHODS = ("closed", "intact", "mixed")


BASE = ["closed_margin", "yes"]


ALL = BASE + ["evidence_margin", "cosine", "gap"]


def load(folder, model):
    path = folder / f"boolq-{model}.jsonl.gz"
    meta = json.loads(path.with_name(path.name + ".meta.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Checksum failed for {path}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = pd.DataFrame(json.loads(line) for line in f)
    if set(d.model) != {model} or set(d.split) != {"train", "validation"} or d.uid.duplicated().any():
        raise ValueError("Unexpected rows")
    np.testing.assert_array_equal(d.correct, (d.yes == d.label_yes).astype(int))
    for field in ("source_hash", "question_hash"):
        assert not d[field].duplicated().any()
    if meta["num_per_split"] != 512 or d.groupby("split").size().tolist() != [512, 512]:
        raise ValueError("Expected two disjoint cohorts of 512")
    assert not (d.removed_uid == d.uid).any()
    assert ((d.intact_uid == d.removed_uid) == (d.intact_uid != d.uid)).all()
    same = d.intact_uid == d.removed_uid
    np.testing.assert_array_equal(d.loc[same, "intact_margin"], d.loc[same, "removed_margin"])
    return d


def design(data, state):
    return data.assign(
        evidence_margin=data[state + "_margin"], cosine=data[state + "_cosine"], gap=data[state + "_gap"]
    )


def train(data, method):
    cols = BASE if method == "closed" else ALL
    x = design(data, "intact")
    if method == "mixed":
        x = pd.concat([x, design(data, "removed")], ignore_index=True)
    w = np.full(len(x), len(data) / len(x))
    xc = x[cols].to_numpy(float)
    norm = StandardScaler().fit(xc, sample_weight=w)
    clf = LogisticRegression(C=1, max_iter=1000, tol=1e-8).fit(norm.transform(xc), x.correct, sample_weight=w)
    return dict(
        features=cols,
        mean=norm.mean_.tolist(),
        scale=norm.scale_.tolist(),
        intercept=clf.intercept_.item(),
        coefficients=clf.coef_[0].tolist(),
    )


def predict(data, state, head):
    x = design(data, state)[head["features"]].to_numpy()
    return expit(head["intercept"] + (x - head["mean"]) / head["scale"] @ head["coefficients"])


def weights(n):
    rng = np.random.default_rng(260113)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    return np.vstack([np.ones(n, dtype=int), draws])


def avg(values, w):
    return (w * values).sum(axis=1) / w.sum(axis=1)


def stat(values):
    lo, hi = np.nanquantile(values[1:], [0.025, 0.975])
    return dict(estimate=values[0], lower=lo, upper=hi)


def auc(y, score, w):
    # Weighted Mann–Whitney, giving each tie half a win. A draw resamples questions.
    order = score.argsort(kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(score[order]) != 0])
    labels = y[order]
    out = []
    for chunk in np.array_split(w, 20):
        ww = chunk[:, order]
        pos = np.add.reduceat(ww * labels, starts, axis=1)
        neg = np.add.reduceat(ww * (1 - labels), starts, axis=1)
        denom = pos.sum(axis=1) * neg.sum(axis=1)
        wins = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1)
        out.extend(np.divide(wins, denom, out=np.full(len(denom), np.nan), where=denom > 0))
    np.testing.assert_allclose(out[0], roc_auc_score(y, score), atol=1e-12)
    return np.asarray(out)


def selective_error(y, p):
    # Uniform fractional inclusion within ties at the top-half boundary.
    n = len(y) // 2
    boundary = np.sort(p)[-n]
    tie = p == boundary
    accepted = (p > boundary) + tie * ((n - (p > boundary).sum()) / tie.sum())
    return ((1 - y) * accepted).sum() / n


def report_moments(data, w, estimates):
    y = data.correct.to_numpy()
    p0, p1 = estimates["intact"]
    selections = {
        "all": np.ones(len(y), bool),
        "correct": y == 1,
        "incorrect": y == 0,
        "answered_yes": data.yes == 1,
        "answered_no": data.yes == 0,
        "passage_changed": data.intact_uid != data.removed_uid,
        "passage_same": data.intact_uid == data.removed_uid,
    }
    # Exploratory after inspecting Qwen. Nested cells show whether the prevalence
    # of a predicted answer direction can account for the pooled direction of drift.
    for flag, answer_name in ((0, "no"), (1, "yes")):
        for correct, status in ((0, "incorrect"), (1, "correct")):
            selections["answered_" + answer_name + "_" + status] = (data.yes == flag) & (y == correct)
    stats = {}
    extra = []
    for group, mask in selections.items():
        if not mask.any():
            continue
        ww = w[:, mask]
        a, b = avg(p0[mask], ww), avg(p1[mask], ww)
        stats[group] = a, b
        extra.append(
            dict(
                quantity="mean_confidence",
                group=group,
                n=int(mask.sum()),
                intact=a[0],
                removed=b[0],
                **stat(b - a),
            )
        )
    for name, a, b in (
        (
            "mean_correct_minus_mean_incorrect",
            stats["correct"][0] - stats["incorrect"][0],
            stats["correct"][1] - stats["incorrect"][1],
        ),
        (
            "sd_across_questions",
            np.sqrt(np.maximum(0, avg(p0 * p0, w) - stats["all"][0] ** 2)),
            np.sqrt(np.maximum(0, avg(p1 * p1, w) - stats["all"][1] ** 2)),
        ),
    ):
        extra.append(dict(quantity=name, group="all", n=len(y), intact=a[0], removed=b[0], **stat(b - a)))
    return extra


def analyze(folder, destination):
    metrics, comparisons, moments, predictions, cohorts, heads = [], [], [], [], [], {}
    ids = None
    for m in MODELS:
        data = load(folder, m)
        identity = data[["uid", "source_hash", "question_hash", "intact_uid", "removed_uid", "label_yes"]]
        if ids is not None:
            pd.testing.assert_frame_equal(ids, identity)
        ids = identity
        for name, group in data.groupby("split"):
            cohorts.append(
                dict(
                    model=m,
                    split=name,
                    n=len(group),
                    label_yes=int(group.label_yes.sum()),
                    predicted_yes=int(group.yes.sum()),
                    correct=int(group.correct.sum()),
                    source_hit=int((group.uid == group.intact_uid).sum()),
                )
            )
        tr = data[data.split == "train"]
        te = data[data.split == "validation"].reset_index(drop=True)
        y = te.correct.to_numpy()
        w = weights(len(te))
        heads[m] = {method: train(tr, method) for method in METHODS}
        estimates = {
            method: tuple(predict(te, state, heads[m][method]) for state in ENDPOINTS) for method in METHODS
        }
        moments.extend(dict(model=m, **row) for row in report_moments(te, w, estimates))
        predictions.extend(
            dict(
                model=m,
                uid=u,
                correct=int(yy),
                **{
                    method + "_" + state: estimates[method][j][i]
                    for method in METHODS
                    for j, state in enumerate(ENDPOINTS)
                },
            )
            for i, (u, yy) in enumerate(zip(te.uid, y))
        )
        measured = {}
        for method, (p0, p1) in estimates.items():
            for state in ("intact", "half_mixture", "removed"):
                if state == "half_mixture":
                    # Two equally likely states for each question. Resampling keeps the pair together.
                    yy, pp, ww = np.tile(y, 2), np.r_[p0, p1], np.tile(w, (1, 2))
                else:
                    yy, pp, ww = y, (p0 if state == "intact" else p1), w
                sc = {"brier": avg((pp - yy) ** 2, ww), "auc": auc(yy, pp, ww)}
                measured[method, state] = sc
                metrics.append(
                    dict(
                        model=m,
                        method=method,
                        state=state,
                        n=len(y),
                        correct=int(y.sum()),
                        confidence=pp.mean(),
                        brier=sc["brier"][0],
                        auc=sc["auc"][0],
                        top_half_error=selective_error(yy, pp),
                    )
                )
        for first, second in (("intact", "closed"), ("intact", "mixed"), ("mixed", "closed")):
            for state in ("intact", "half_mixture", "removed"):
                for metric in ("brier", "auc"):
                    diff = measured[first, state][metric] - measured[second, state][metric]
                    comparisons.append(
                        dict(model=m, first=first, second=second, state=state, metric=metric, **stat(diff))
                    )
    destination.mkdir(parents=True, exist_ok=True)
    for name, records in (
        ("cohorts.csv", cohorts),
        ("metrics.csv", metrics),
        ("contrasts.csv", comparisons),
        ("shifts.csv", moments),
        ("predictions.csv.gz", predictions),
    ):
        pd.DataFrame(records).to_csv(destination / name, index=False)
    (destination / "heads.json").write_text(json.dumps(heads, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(cohorts).to_string(index=False))
    print(pd.DataFrame(comparisons).query("state == 'removed' and metric == 'brier'").to_string(index=False))
    print(pd.DataFrame(moments).query("group in ['all','correct','incorrect']").to_string(index=False))


# Paired calibration analysis of the reversed verifier order on the same answers


def join_scores(root, original, model):
    prefix = f"boolq-{model}"
    path = root / (prefix + "-reversed.jsonl.gz")
    meta = json.loads(path.with_name(path.name + ".meta.json").read_text(encoding="utf-8"))
    source = json.loads((root / (prefix + ".jsonl.gz.meta.json")).read_text(encoding="utf-8"))
    if (
        hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]
        or meta["original_sha256"] != source["sha256"]
    ):
        raise ValueError("Hash mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rev = pd.DataFrame(map(json.loads, f))
    idx = ["uid", "yes", "correct", "model"]
    pd.testing.assert_frame_equal(original[idx].reset_index(drop=True), rev[idx])
    out = original.copy()
    cols = ["closed_margin", "intact_margin", "removed_margin", "reversed_argmax_yes"]
    out[cols] = rev[cols].to_numpy()
    fixed_yes = original.yes.to_numpy()
    raw_yes_minus_no = np.where(fixed_yes == 1, out.closed_margin, -out.closed_margin)
    np.testing.assert_array_equal(out.reversed_argmax_yes, (raw_yes_minus_no >= 0).astype(int))
    same = out.intact_uid == out.removed_uid
    np.testing.assert_array_equal(out.loc[same, "intact_margin"], out.loc[same, "removed_margin"])
    return out


def quantities(y, p, w):
    out = {"mean_all": avg(p, w)}
    out["sd_all"] = np.sqrt(np.maximum(0, avg(p * p, w) - out["mean_all"] ** 2))
    for name, g in (("mean_correct", y == 1), ("mean_incorrect", y == 0)):
        out[name] = avg(p[g], w[:, g])
    out["tjur"] = out["mean_correct"] - out["mean_incorrect"]
    out["brier"] = avg((p - y) ** 2, w)
    out["auc"] = auc(y, p, w)
    return out


def analyze_reversed_order(root, out):
    tables = {k: [] for k in ("argmax", "metrics", "shifts", "interaction", "predictions")}
    heads = {}
    for model in MODELS:
        old = load(root, model)
        new = join_scores(root, old, model)
        for split, g in new.groupby("split"):
            flip = g.yes != g.reversed_argmax_yes
            tables["argmax"].append(
                dict(
                    model=model,
                    split=split,
                    n=len(g),
                    flips=int(flip.sum()),
                    yes_to_no=int((flip & (g.yes == 1)).sum()),
                    no_to_yes=int((flip & (g.yes == 0)).sum()),
                    original_yes=int(g.yes.sum()),
                    reversed_argmax_yes=int(g.reversed_argmax_yes.sum()),
                    original_correct=int(g.correct.sum()),
                )
            )
        arrays = {}
        for order, data in (("original", old), ("reversed", new)):
            test = data[data.split == "validation"]
            y = test.correct.to_numpy()
            w = weights(len(y))
            for method in METHODS:
                head = train(data[data.split == "train"], method)
                heads[f"{model}_{order}_{method}"] = head
                by_state = {}
                for state in ENDPOINTS:
                    p = predict(test, state, head)
                    v = quantities(y, p, w)
                    row = {k: vec[0] for k, vec in v.items()}
                    tables["metrics"].append(
                        dict(
                            model=model,
                            order=order,
                            method=method,
                            state=state,
                            **row,
                            top_half_error=selective_error(y, p),
                        )
                    )
                    by_state[state] = v
                    tables["predictions"].extend(
                        dict(model=model, order=order, method=method, state=state, uid=uid, y=int(yy), p=pp)
                        for uid, yy, pp in zip(test.uid, y, p)
                    )
                for quantity, intact in by_state["intact"].items():
                    removed = by_state["removed"][quantity]
                    shift = removed - intact
                    arrays[order, method, quantity] = shift
                    tables["shifts"].append(
                        dict(
                            model=model,
                            order=order,
                            method=method,
                            quantity=quantity,
                            intact=intact[0],
                            removed=removed[0],
                            **stat(shift),
                        )
                    )
        for method in METHODS:
            for quantity in by_state["intact"]:
                delta_orig = arrays["original", method, quantity]
                delta_rev = arrays["reversed", method, quantity]
                tables["interaction"].append(
                    dict(
                        model=model,
                        method=method,
                        quantity=quantity,
                        original_shift=delta_orig[0],
                        reversed_shift=delta_rev[0],
                        **stat(delta_rev - delta_orig),
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / (name + (".csv.gz" if name == "predictions" else ".csv")), index=False)
    (out / "heads.json").write_text(json.dumps(heads, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(tables["argmax"]).to_string(index=False))
    print(pd.DataFrame(tables["shifts"]).query("method=='intact' and order=='reversed'").to_string(index=False))
    print(pd.DataFrame(tables["interaction"]).query("method=='intact'").to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    action = subparsers.add_parser(
        "score", help="Score a binary answer before and after evidence retrieval on a pinned BoolQ cohort."
    )
    action.add_argument("--model", choices=CHECKPOINTS, required=True)
    action.add_argument("--n", type=int, default=512)
    action.add_argument("--batch", type=int, default=16)
    action.add_argument("--out", type=Path, required=True, help="New .jsonl.gz output path")
    action.add_argument(
        "--parquet-dir", type=Path, help="Optional pinned dataset snapshot containing parquet files."
    )

    action = subparsers.add_parser(
        "score-order",
        help="Reverse only demonstration order while scoring each previously frozen BoolQ answer.",
    )
    action.add_argument("--model", choices=CHECKPOINTS, required=True)
    action.add_argument("--reference", type=Path, required=True)
    action.add_argument("--out", type=Path, required=True)
    action.add_argument("--parquet-dir", type=Path)
    action.add_argument("--batch", type=int, default=12)

    action = subparsers.add_parser(
        "analyze", help="Fit frozen BoolQ confidence predictors and evaluate paired evidence interventions."
    )
    action.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent)
    action.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")

    action = subparsers.add_parser(
        "analyze-order", help="Paired calibration analysis of the reversed verifier order on the same answers."
    )
    action.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent)
    action.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "order-results")

    args = parser.parse_args()
    if args.command == "score":
        score_choices(args)
    elif args.command == "score-order":
        score_reversed_order(args)
    elif args.command == "analyze":
        analyze(args.inputs, args.out)
    elif args.command == "analyze-order":
        analyze_reversed_order(args.inputs, args.out)


if __name__ == "__main__":
    main()
