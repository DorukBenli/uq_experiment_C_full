"""Test a fixed, archive-trained one-token correctness score on balanced BoolQ assignments."""
import argparse
import csv
import hashlib
import json
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

MODEL = "unsloth/Meta-Llama-3.1-8B"
MODEL_REV = "e9a141a2091ea561b96483212645a2a05e6f99fc"
SAE = "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x"
SAE_REV = "8dbc1d85edfced43081c03c38b05514dbab1368b"
FOLDER = "Llama3_1-8B-Base-L24R-8x"
DATA_REV = "35b264d03638db9f4ce671b711558bf7ff0f80d5"
SEED = 73403
IDS = [22805,310,10624,10675,20821,11810,13017,17809,32135,3560]
CONTEXTS = ("passage", "question_only")
ANSWERS = ("no", "yes")
HEADER = ("Answer each question with yes or no.\n"
          "Question: Does a calendar week have seven days?\nAnswer: yes\n"
          "Question: Is a triangle a four-sided polygon?\nAnswer: no\n")


def normalized(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def prompt(row, context):
    question = row["question"].strip().rstrip("?") + "?"
    passage = "Passage: " + row["passage"].strip() + "\n" if context == "passage" else ""
    return HEADER + passage + "Question: " + question + "\nAnswer:"


def choose(dataset, tokenizer, count, excluded):
    rng = random.Random(SEED)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    classes = {False: [], True: []}
    seen_q, seen_p = set(), set()
    counts = Counter()
    for i in indices:
        if i in excluded:
            counts["archive_overlap"] += 1
            continue
        row = dataset[i]
        label = bool(row["answer"])
        if len(classes[label]) == count:
            counts["class_already_full"] += 1
            continue
        q, p = normalized(row["question"]), normalized(row["passage"])
        if not q or not p:
            counts["empty_question_or_passage"] += 1
            continue
        if q in seen_q or p in seen_p:
            counts["duplicate_question_or_passage"] += 1
            continue
        sequences = {}
        for context in CONTEXTS:
            text = prompt(row, context)
            prefix = tokenizer.encode(text)
            for a, word in enumerate(ANSWERS):
                ids = tokenizer.encode(text + " " + word)
                if len(ids) == len(prefix)+1 and ids[:-1] == prefix:
                    sequences[context,a] = ids
        if len(sequences) != 4:
            counts["candidate_not_single_appended_token"] += 1
            continue
        seen_q.add(q)
        seen_p.add(p)
        classes[label].append((i, sequences))
        counts["selected"] += 1
        if all(len(c) == count for c in classes.values()):
            break
    if any(len(c) != count for c in classes.values()):
        raise ValueError("Insufficient eligible unique examples.")
    return list(zip(classes[False], classes[True])), dict(counts)


def coefficient_table(path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf8") as fp:
            rows = [r for r in csv.DictReader(fp) if r["dataset"] == "trivia_qa"]
    else:
        record = json.loads(path.read_text(encoding="utf8"))
        rows = record if isinstance(record,list) else record["features"]
    index = {int(r["feature"]): r for r in rows}
    if set(index) != set(IDS) or len(rows) != len(IDS):
        raise ValueError("Coefficients do not match the ten archived feature IDs.")
    values = np.array([[float(index[i][k]) for k in ("sign","train_mean","train_std_plus_epsilon")]
                       for i in IDS], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values[:,2] <= 0) or not np.all(values[:,0] == 1):
        raise ValueError("Unexpected training moments or signs for the archived primary selection.")
    return values


def encoder(config_path, checkpoint_path):
    import torch
    from safetensors import safe_open
    cfg = json.loads(Path(config_path).read_text())
    assert cfg["hook_point_in"] == "blocks.24.hook_resid_post" and not cfg["apply_decoder_bias_to_pre_encoder"]
    scale = cfg["d_model"]**.5 / cfg["dataset_average_activation_norm"]["in"]
    with safe_open(checkpoint_path, framework="pt") as ck:
        w = ck.get_tensor("encoder.weight")[IDS].T.contiguous() * scale
        b = ck.get_tensor("encoder.bias")[IDS]
        norm = ck.get_tensor("decoder.weight")[:, IDS].float().norm(dim=0)
    threshold = (cfg["jump_relu_threshold"] * scale / norm).to(w.dtype)
    # CPU BF16 matmul mirrors the archive-audit reconstruction used to estimate these coefficients.
    def encode(h):
        cache = h.to(torch.float16).to("cpu", dtype=w.dtype)
        pre = cache @ w + b
        return torch.where(pre > threshold, pre, 0).float().numpy()
    return encode


def success(margins):
    return (1 + np.sign(margins)) / 2


def oof_rank(margins, folds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fitted = np.empty(len(margins))
    for f in range(4):
        train = margins[folds != f]
        x = np.vstack((train,-train))
        y = np.repeat([1,0], len(train))
        transform = StandardScaler(with_mean=False).fit(x)
        model = LogisticRegression(C=1., fit_intercept=False, solver="lbfgs").fit(transform.transform(x), y)
        fitted[folds==f] = model.decision_function(transform.transform(margins[folds==f]))
    return fitted


def summarize(rows, n):
    methods = ("top10","two","other_eight","length","answer_logp","newline_logp")
    pair_ids = list(range(n))
    index = {(r["pair"],r["context"],r["true"],r["candidate"]):r for r in rows}
    assert len(index) == len(rows) == 8*n
    draws = np.random.default_rng(SEED).integers(n, size=(4000,n))
    folds = np.arange(n) % 4  # Pairs are already shuffled within both labels.
    def estimate(x):
        return {"mean": float(np.mean(x)), "ci95": np.quantile(x[draws].mean(1), [.025,.975]).tolist()}
    store = {}
    for c in CONTEXTS:
        scores = {m: np.array([[[index[p,c,q,a][m] for a in (0,1)] for q in (0,1)] for p in pair_ids], dtype=float)
                  for m in methods}
        margins = {}
        by_answer = {}
        for m,v in scores.items():
            no = v[:,0,0] - v[:,1,0]
            yes = v[:,1,1] - v[:,0,1]
            margins[m] = (no + yes)/2
            by_answer[m] = {"yes": estimate(success(yes)), "no": estimate(success(no))}
        if n >= 16:
            for suffix, keys in [("token",["answer_logp"]), ("token_top10",["answer_logp","top10"]),
                                 ("token_two",["answer_logp","two"])]:
                margins["oof_"+suffix] = oof_rank(np.stack([margins[k] for k in keys],axis=1), folds)
        acc = {m:success(x) for m,x in margins.items()}
        comparisons = {m+"_minus_answer_logp":estimate(acc[m]-acc["answer_logp"]) for m in ("top10","two","newline_logp")}
        for m in ("oof_token_top10","oof_token_two"):
            if m in acc:
                comparisons[m+"_minus_oof_token"] = estimate(acc[m]-acc["oof_token"])
        store[c] = {"assignment": {m:dict(**estimate(x),ties=int((x==.5).sum())) for m,x in acc.items()},
                    "per_string": by_answer, "differences": comparisons, "per_pair_success": acc}
    changes = {m:estimate(store["passage"]["per_pair_success"][m] - store["question_only"]["per_pair_success"][m])
               for m in store["passage"]["per_pair_success"]}
    for c in CONTEXTS:
        del store[c]["per_pair_success"]
    return {"by_context": store, "passage_minus_question_only": changes,"n_pairs":n,"bootstrap_draws":4000}


def main(args):
    import importlib.metadata
    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    start = time.monotonic()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("This archive transfer requires a GPU with bfloat16 support.")
    if args.out.exists():
        raise FileExistsError(args.out)
    if not 1 <= args.n <= 128 or args.batch < 1:
        raise ValueError("Require 1–128 pairs and positive batch size.")
    coef = coefficient_table(args.coefficients)
    excluded = set(json.loads(args.exclude_indices.read_text()) if args.exclude_indices else [])
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    ds = load_dataset("google/boolq", split="validation", revision=DATA_REV)
    pairs, skipped = choose(ds,tokenizer,args.n,excluded)
    encode = encoder(hf_hub_download(SAE,f"{FOLDER}/hyperparams.json",revision=SAE_REV),
                     hf_hub_download(SAE,f"{FOLDER}/checkpoints/final.safetensors",revision=SAE_REV))
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16,
                                                 device_map={"":"cuda"}).eval()
    lf = tokenizer.encode("\n",add_special_tokens=False)
    assert len(lf)==1
    tasks = []
    for p, paired in enumerate(pairs):
        for label,(row_id,seqs) in enumerate(paired):
            for (context,a),ids in seqs.items():
                tasks.append((ids,p,row_id,context,label,a))
    tasks.sort(key=lambda t:len(t[0]))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    results = []
    with torch.inference_mode():
        for start_index in range(0,len(tasks),args.batch):
            chunk = tasks[start_index:start_index+args.batch]
            width = max(len(t[0]) for t in chunk)
            ids = torch.tensor([t[0]+[pad]*(width-len(t[0])) for t in chunk],device="cuda")
            last = torch.tensor([len(t[0])-1 for t in chunk],device="cuda")
            batch = torch.arange(len(chunk),device="cuda")
            mask = (torch.arange(width,device="cuda")[None,:] <= last[:,None]).long()
            caught = []
            def capture(module, inputs, out):
                h = out[0] if isinstance(out,tuple) else out
                caught.append(h[batch,last])
            handle = model.model.layers[24].register_forward_hook(capture)
            try:
                h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            finally:
                handle.remove()
            assert len(caught)==1
            z = encode(caught[0])
            standardized = (z-coef[:,1])/coef[:,2]*coef[:,0]
            head = model.lm_head(h[batch,last-1]).float().log_softmax(-1)
            lp = head[batch,ids[batch,last]].tolist()
            newline = model.lm_head(h[batch,last]).float().log_softmax(-1)[:,lf[0]].tolist()
            for j,(tokens,p,i,c,q,a) in enumerate(chunk):
                s = standardized[j]
                results.append({"pair":p,"index":i,"context":c,"true":q,"candidate":a,
                    "token_id":tokens[-1],"length":1,"answer_logp":lp[j],"newline_logp":newline[j],
                    "top10":float(s.sum()),"two":float(s[:2].sum()),"other_eight":float(s[2:].sum()),
                    "feature_activations":z[j].tolist()})
    summary = summarize(results,args.n)
    meta = {"dataset":"google/boolq", "revision":DATA_REV,"fingerprint":ds._fingerprint,"split":"validation",
            "model":MODEL,"model_revision":MODEL_REV,"sae":SAE,"sae_revision":SAE_REV,"features":IDS,
            "coefficients_sha256":hashlib.sha256(args.coefficients.read_bytes()).hexdigest(),
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "coefficient_rows_sign_mean_sd":coef.tolist(),"archive_exclusion_indices":sorted(excluded),
            "selection_counts_through_last_selected":skipped,"single_token_excluded":skipped.get("candidate_not_single_appended_token",0),
            "seed":SEED,"gpu":torch.cuda.get_device_name(),"batch":args.batch,"dtype":"bfloat16",
            "gpu_bytes":torch.cuda.max_memory_allocated(),"seconds":time.monotonic()-start,
            "packages":{p:importlib.metadata.version(p) for p in ("torch","datasets","transformers","scikit-learn")}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix+".tmp")
    tmp.write_text(json.dumps({"metadata":meta,"summary":summary,"rows":results},allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(args.out)
    print(json.dumps(summary["by_context"]["passage"]["assignment"]),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coefficients",type=Path,required=True)
    parser.add_argument("--exclude-indices",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--n",type=int,default=128)
    parser.add_argument("--batch",type=int,default=8)
    main(parser.parse_args())
