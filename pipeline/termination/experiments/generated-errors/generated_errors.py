"""Generate open QA completions and evaluate correctness discrimination under agreement."""
import argparse
import hashlib
import json
import math
import random
import re
import string
import time
from pathlib import Path

import numpy as np

MODELS = ["Qwen/Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B"]
DATA = "google-research-datasets/nq_open"
DATA_REV = "5dd9790a83002ad084ddeb7c420dc716852c6f28"
PREFIX = (
    "Question: What is the capital of the Indian state of Tamil Nadu?\nAnswer: chennai\n"
    "Question: Who rules Narnia following the reign of High King Peter in the Chronicles of Narnia series by C.S. Lewis?\nAnswer: prince caspian\n"
    "Question: Which motor manufacturer builds the 'Movano' range of vans and mini-buses?\nAnswer: vauxhall\n"
    "Question: In which BBC magazine style TV programme do John Craven, Julia Bradbury and Matt Baker take part?\nAnswer: countryfile\n"
    "Question: Search for Extra-Terrestrial Intelligence (SETI) is the collective name for a number of activities to search for extra-terrestrial life using scientific methods to search for what, specifically?\nAnswer: electromagnetic transmissions\n"
)


def canonical(s, remove_articles=True):
    s = s.casefold().translate(str.maketrans("", "", string.punctuation))
    if remove_articles:
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def labels(answer, aliases):
    pred = canonical(answer)
    gold = [x for a in aliases if (x := canonical(a))]
    exact = bool(pred and pred in gold)
    contained = bool(pred and any(" " + g + " " in " " + pred + " " for g in gold))
    return {"exact": exact, "containment": contained}


def select(dataset, n):
    indices = list(range(len(dataset)))
    random.Random(0).shuffle(indices)
    seen = {canonical(dataset[i]["question"], False) for i in indices[:1400]}
    selected = []
    for i in indices[1400:]:
        row = dataset[i]
        question = row["question"].strip()
        key = canonical(question, False)
        if not key or key in seen or not any(canonical(a) for a in row["answer"]):
            continue
        seen.add(key)
        selected.append({"index": i, "question": question, "aliases": row["answer"]})
        if len(selected) == n:
            return selected
    raise ValueError(f"Only {len(selected)} questions satisfy the selection rules.")


def boundary_result(path, tokenizer, eos, stop_set):
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    for j, token in enumerate(path):
        if token not in stop_set:
            continue
        prev = decode(path[:j])
        if token in eos:
            return j, prev.strip(), "eos", bool(prev.strip())
        whole = decode(path[:j+1])
        if "\n" not in whole:
            return j, whole.strip(), "ambiguous", False
        visible = whole.split("\n", 1)[0]
        if not whole.startswith(prev) or "\n" in prev:
            return j, visible.strip(), "ambiguous", False
        kind = "lf" if visible == prev else "merged_lf"
        return j, visible.strip(), kind, bool(visible.strip()) and kind == "lf"
    return len(path), decode(path).strip(), "cap", False


def inspect_vocab(tokenizer, model):
    size = model.config.vocab_size
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    eos.add(tokenizer.eos_token_id)
    eos.discard(None)
    line, literal = set(), set()
    # Some Qwen output heads have extra unassigned token IDs.
    # Decode only IDs in the tokenizer. Those unassigned outputs are retained in the softmax denominator.
    ids = sorted(i for i in set(tokenizer.get_vocab().values()) if 0 <= i < size)
    for start in range(0, len(ids), 2048):
        batch = ids[start:start + 2048]
        texts = tokenizer.batch_decode([[i] for i in batch], clean_up_tokenization_spaces=False)
        for i, text in zip(batch, texts):
            if "\n" in text:
                line.add(i)
            if text == "\n":
                literal.add(i)
    assert literal and len(line) < size and eos
    return eos, line | eos, literal


def generate(args):
    import importlib.metadata
    import torch
    from datasets import load_dataset
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    revision = args.revision or model_info(args.model).sha
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, torch_dtype=dtype,
                                                 device_map={"": "cuda"}).eval()
    dataset = load_dataset(DATA, split="validation", revision=DATA_REV)
    rows = select(dataset, args.n)
    prompts = [PREFIX + f"Question: {r['question'].rstrip('?')}?\nAnswer:" for r in rows]
    eos, stop_set, literal = inspect_vocab(tokenizer, model)
    stop_ids = torch.tensor(sorted(stop_set), device="cuda")
    lf_ids = torch.tensor(sorted(literal), device="cuda")
    stop_mask = torch.zeros(model.config.vocab_size, dtype=torch.bool, device="cuda")
    stop_mask[stop_ids] = True

    class StopOnLine(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return stop_mask[input_ids[:, -1]]

    for row in rows:
        row["draws"] = []
    for draw in range(5):
        # One RNG stream per draw. Fixed item order and batch size are recorded for replay.
        torch.manual_seed(5013 + draw)
        for start_index in range(0, len(rows), args.batch):
            window = slice(start_index, start_index + args.batch)
            enc = tokenizer(prompts[window], padding=True, return_tensors="pt").to("cuda")
            sampled = draw > 0
            sampling = {"temperature": .7, "top_p": .95, "top_k": 0} if sampled else {}
            with torch.inference_mode():
                out = model.generate(**enc, do_sample=sampled, max_new_tokens=18,
                    stopping_criteria=StoppingCriteriaList([StopOnLine()]),
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=sorted(eos),
                    return_dict_in_generate=True, output_logits=not sampled, **sampling)
            seqs = out.sequences[:, enc.input_ids.shape[1]:].tolist()
            for b, (row, ids) in enumerate(zip(rows[window], seqs)):
                j, visible, kind, clean = boundary_result(ids, tokenizer, eos, stop_set)
                actual = ids[:j+1] if j < len(ids) else ids
                result = {"text": visible, "path": actual, "termination": kind,
                          "empty": not bool(visible), "clean_boundary": clean, **labels(visible, row["aliases"])}
                if sampled:
                    row["draws"].append(result)
                    continue
                content = []
                for t in range(j):
                    logits = out.logits[t][b].float()
                    content.append((logits[ids[t]] - logits.logsumexp(0)).item())
                result.update(content_logprobs=content, pre_boundary_tokens=j,
                    content_token_count=j if kind not in ("merged_lf", "ambiguous") else None,
                    mean_content_logp=float(np.mean(content)) if clean and content else None,
                    stop_prob=None, literal_lf_prob=None)
                if clean:
                    logits = out.logits[j][b].float()
                    norm = logits.logsumexp(0)
                    result["stop_prob"] = math.exp((logits[stop_ids].logsumexp(0) - norm).item())
                    result["literal_lf_prob"] = math.exp((logits[lf_ids].logsumexp(0) - norm).item())
                row["greedy"] = result
            del out
        print(f"{args.model}: completed draw {draw+1}/5 ({len(rows)} questions)", flush=True)
    for row in rows:
        g = canonical(row["greedy"]["text"])
        row["agree4"] = bool(g and all(canonical(s["text"]) == g for s in row["draws"]))
        row["all_uncapped"] = all(s["termination"] != "cap" for s in [row["greedy"]] + row["draws"])
    metadata = {"model": args.model, "model_revision": revision, "dtype": str(dtype),
        "dataset": DATA, "dataset_revision": DATA_REV, "dataset_fingerprint": dataset._fingerprint,
        "n": len(rows), "batch": args.batch, "draw_seeds": list(range(5013, 5018)), "selection_seed": 0,
        "eos_ids": sorted(eos), "stop_ids": sorted(stop_set), "literal_lf_ids": sorted(literal),
        "temperature": .7, "top_p": .95, "top_k": 0, "max_new_tokens": 18,
        "prompt_sha256": hashlib.sha256(PREFIX.encode()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "packages": {p: importlib.metadata.version(p) for p in
                     ["torch", "transformers", "numpy", "datasets", "huggingface-hub", "accelerate"]},
        "gpu": torch.cuda.get_device_name(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": time.monotonic() - start}
    write(args.out, {"metadata": metadata, "rows": rows})


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


SCORES = ["stop_prob", "literal_lf_prob", "mean_content_logp", "shorter"]


def auc(y, score):
    from scipy.stats import rankdata
    n1 = y.sum()
    n0 = len(y) - n1
    if not n0 or not n1:
        return np.nan
    return (rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def interval(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None


def arrays(rows, label):
    greedy = [r["greedy"] for r in rows]
    y = np.array([g[label] for g in greedy], dtype=bool)
    x = np.array([[g[s] for s in SCORES[:3]] + [-g["content_token_count"]] for g in greedy]).reshape(-1, 4)
    return y, x


def estimate(groups, label):
    data = [arrays(rows, label) for rows in groups]
    n = len(groups[0])
    counts = [int(y.sum()) for y, _ in data]
    if n < 30 or any(min(k,n-k) < 8 for k in counts):
        return {"n": n, "correct": counts, "eligible_for_auc": False}
    rng = np.random.default_rng(8321)
    samples = rng.integers(n, size=(2000,n))
    models = []
    distributions = []
    points = []
    for y, x in data:
        point = np.array([auc(y, column) for column in x.T])
        # Each bootstrap resample is common to all score and model contrasts.
        boot = np.array([[auc(y[ids], col[ids]) for col in x.T] for ids in samples])
        distributions.append(boot)
        points.append(point)
        models.append({
            "auc": {s: {"point": float(point[j]), "ci95": interval(boot[:, j])} for j,s in enumerate(SCORES)},
            "stop_minus_other": {s: {"point": float(point[0]-point[j]), "ci95": interval(boot[:,0]-boot[:,j])}
                                 for j,s in enumerate(SCORES) if j}})
    result = {"n": n, "correct": counts, "eligible_for_auc": True, "models": models}
    if len(groups) == 2:
        result["first_minus_second_model_auc"] = {
            s: {"point": float(points[0][j]-points[1][j]), "ci95": interval(distributions[0][:,j]-distributions[1][:,j])}
            for j,s in enumerate(SCORES)}
    return result


def describe(rows):
    from collections import Counter
    result = {}
    for name, subset in {"all": rows, "agree4": [r for r in rows if r["agree4"]],
            "agree4_uncapped": [r for r in rows if r["agree4"] and r["all_uncapped"]]}.items():
        result[name] = {"n": len(subset), "exact": sum(r["greedy"]["exact"] for r in subset),
            "containment": sum(r["greedy"]["containment"] for r in subset),
            "clean_boundary": sum(r["greedy"]["clean_boundary"] for r in subset),
            "empty": sum(r["greedy"]["empty"] for r in subset),
            "any_draw_capped": sum(not r["all_uncapped"] for r in subset),
            "greedy_termination": dict(Counter(r["greedy"]["termination"] for r in subset))}
    return result


def analyze(args):
    records = [json.loads(p.read_text(encoding="utf8")) for p in args.inputs]
    if not 1 <= len(records) <= 2:
        raise ValueError("Pass one or two independent model output files.")
    row_sets = [r["rows"] for r in records]
    models = [r["metadata"]["model"] for r in records]
    keys = [[(r["index"], r["question"], r["aliases"]) for r in rows] for rows in row_sets]
    if len(set(models)) != len(models) or any(k != keys[0] for k in keys):
        raise ValueError("Comparisons require distinct models and identical question and alias order.")
    results = {"model_order": models, "coverage": {m: describe(rows) for m,rows in zip(models,row_sets)}, "auc": {}}
    for group_name, agree in [("all_clean", False), ("agree4_clean", True)]:
        eligible = [[r["greedy"]["clean_boundary"] and (not agree or r["agree4"]) for r in rows] for rows in row_sets]
        for label in ("exact", "containment"):
            for m, rows, valid in zip(models, row_sets, eligible):
                selected = [r for r,keep in zip(rows, valid) if keep]
                results["auc"][f"{m}/{group_name}/{label}"] = estimate([selected], label)
            if len(records) == 2:
                shared = np.asarray(eligible).all(axis=0)
                selected = [[r for r,keep in zip(rows,shared) if keep] for rows in row_sets]
                results["auc"][f"paired/{group_name}/{label}"] = estimate(selected, label)
    write(args.out, results)


def enough(y):
    return len(y) >= 30 and min(int(y.sum()), len(y)-int(y.sum())) >= 8


def assign(rows):
    def question_hash(index):
        value = "UQ-NQ-incremental-8321|" + canonical(rows[index]["question"], remove_articles=False)
        return hashlib.sha256(value.encode("utf8")).digest()
    order = sorted(range(len(rows)), key=question_hash)
    fold = np.empty(len(rows), dtype=int)
    fold[order] = np.arange(len(order)) % 4
    return fold


def predict(x, y, fold, check_counts=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    predictions = np.empty((len(y),2))
    for index in range(4):
        train = fold != index
        held = ~train
        if not held.any() or np.unique(y[train]).size < 2 or (check_counts and not enough(y[train])):
            return None
        scaler = StandardScaler().fit(x[train])
        train_x, held_x = scaler.transform(x[train]), scaler.transform(x[held])
        for j, nfeatures in enumerate((2,3)):
            model = LogisticRegression(C=1., solver="lbfgs", max_iter=200)
            model.fit(train_x[:,:nfeatures], y[train])
            predictions[held,j] = model.decision_function(held_x[:,:nfeatures])
    return predictions


def estimates(y, pred, mask):
    if np.unique(y[mask]).size < 2:
        return np.full(3, np.nan)
    base, added = (auc(y[mask], pred[mask,j]) for j in (0,1))
    return np.array([base, added, added-base])


def run_model(rows, fold, samples):
    eligible = np.array([r["greedy"]["clean_boundary"] for r in rows])
    agreement = np.array([r["agree4"] for r in rows])
    x = np.full((len(rows),3), np.nan)
    for i in np.flatnonzero(eligible):
        g = rows[i]["greedy"]
        prob = np.clip(g["stop_prob"], 1e-12, 1.-1e-12)
        x[i] = (g["content_token_count"], g["mean_content_logp"], np.log(prob) - np.log1p(-prob))
    if not np.isfinite(x[eligible]).all():
        raise ValueError("Missing feature for eligible greedy answer.")
    output = {}
    for label in ("exact","containment"):
        y = np.array([r["greedy"][label] for r in rows], dtype=bool)
        oof = predict(x[eligible], y[eligible], fold[eligible], check_counts=True)
        result = {"clean_rows": int(eligible.sum()), "total_rows": len(rows),
            "training_counts_by_held_fold": [{"n": int((eligible & (fold!=i)).sum()),
                                              "correct": int(y[eligible & (fold!=i)].sum())} for i in range(4)],
            "groups": {}}
        for name, query in (("all_clean", eligible), ("agree4_clean", eligible & agreement)):
            result["groups"][name] = {"n": int(query.sum()), "correct": int(y[query].sum()),
                                      "eligible_for_auc": bool(oof is not None and enough(y[query]))}
        output[label] = result
        if oof is None:
            continue
        groups = {name: is_agreement for name,is_agreement in [("all_clean",False),("agree4_clean",True)]
                  if result["groups"][name]["eligible_for_auc"]}
        if not groups:
            continue
        point, boot = {}, {}
        for name, conditional in groups.items():
            mask = agreement[eligible] if conditional else np.ones(eligible.sum(), bool)
            point[name] = estimates(y[eligible], oof, mask)
            boot[name] = np.full((len(samples),3), np.nan)
        for b, sample in enumerate(samples):
            ids = sample[eligible[sample]]
            pred = predict(x[ids], y[ids], fold[ids])
            if pred is None:
                continue
            for name, conditional in groups.items():
                group = agreement[ids] if conditional else np.ones(len(ids), bool)
                boot[name][b] = estimates(y[ids], pred, group)
        for name in groups:
            result["groups"][name]["bootstrap_valid"] = int(np.isfinite(boot[name][:,2]).sum())
            for j,metric in enumerate(("baseline_auc","augmented_auc","delta_auc")):
                result["groups"][name][metric] = {"point": float(point[name][j]), "ci95": interval(boot[name][:,j])}
        print(f"{label}: built {len(samples)} paired bootstrap draws", flush=True)
    return output


def analyze_additive(args):
    from threadpoolctl import threadpool_limits
    records = [json.loads(p.read_text(encoding="utf8")) for p in args.inputs]
    first = records[0]["rows"]
    key = lambda r: (r["index"], r["question"], r["aliases"])
    if any([key(r) for r in rec["rows"]] != [key(r) for r in first] for rec in records):
        raise ValueError("All inputs must have identical question and alias order.")
    models = [rec["metadata"]["model"] for rec in records]
    if len(set(models)) != len(models):
        raise ValueError("Each input must be a different checkpoint.")
    fold = assign(first)
    rng = np.random.default_rng(8321)
    strata = [np.flatnonzero(fold == f) for f in range(4)]
    samples = np.concatenate([rng.choice(s, (args.boot, len(s))) for s in strata], axis=1)
    with threadpool_limits(limits=1):
        summary = {m: run_model(r["rows"], fold, samples) for m,r in zip(models,records)}
    write(args.out, {"summary": summary, "bootstrap_draws": args.boot, "seed": 8321,
        "fold_by_nq_index": {r["index"]: int(f) for r,f in zip(first,fold)},
        "input_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.inputs]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("--model", choices=MODELS, default=MODELS[0])
    run.add_argument("--revision")
    run.add_argument("--n", type=int, default=192)
    run.add_argument("--batch", type=int, default=16)
    run.add_argument("--out", type=Path, required=True)
    score = sub.add_parser("analyze")
    score.add_argument("inputs", nargs="+", type=Path)
    score.add_argument("--out", type=Path, required=True)
    additive = sub.add_parser("additive", help="Cross-fit a stop-probability augmentation")
    additive.add_argument("inputs", nargs="+", type=Path)
    additive.add_argument("--out", type=Path, required=True)
    additive.add_argument("--boot", type=int, default=1000)
    args = p.parse_args()
    if args.mode == "run":
        if min(args.n, args.batch) < 1:
            p.error("Use positive n and batch.")
        generate(args)
    elif args.mode == "analyze":
        analyze(args)
    else:
        if args.boot < 1:
            p.error("Choose at least one bootstrap draw.")
        analyze_additive(args)


if __name__ == "__main__":
    main()
