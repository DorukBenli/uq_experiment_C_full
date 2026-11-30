"""Intervene on LlamaScope decoder directions and audit their answer-ending behavior."""
import argparse
import collections
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np


MODEL = "unsloth/Meta-Llama-3.1-8B"
MODEL_REV = "e9a141a2091ea561b96483212645a2a05e6f99fc"
SAE = "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x"
SAE_REV = "8dbc1d85edfced43081c03c38b05514dbab1368b"
SAE_FOLDER = "Llama3_1-8B-Base-L24R-8x"
DATA = "google-research-datasets/nq_open"
DATA_REV = "5dd9790a83002ad084ddeb7c420dc716852c6f28"
TARGETS = [22805, 310]
FRACTION = 0.05
PREFIX = (
    "Question: What is the capital of the Indian state of Tamil Nadu?\nAnswer: chennai\n"
    "Question: Who rules Narnia following the reign of High King Peter in the Chronicles of Narnia series by C.S. Lewis?\nAnswer: prince caspian\n"
    "Question: Which motor manufacturer builds the 'Movano' range of vans and mini-buses?\nAnswer: vauxhall\n"
    "Question: In which BBC magazine style TV programme do John Craven, Julia Bradbury and Matt Baker take part?\nAnswer: countryfile\n"
    "Question: Search for Extra-Terrestrial Intelligence (SETI) is the collective name for a number of activities to search for extra-terrestrial life using scientific methods to search for what, specifically?\nAnswer: electromagnetic transmissions\n"
)


def features():
    others = [i for i in range(32768) if i not in TARGETS]
    return TARGETS + random.Random(8321).sample(others, 8)


def load_directions(feature_ids):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    cfg_path = hf_hub_download(SAE, f"{SAE_FOLDER}/hyperparams.json", revision=SAE_REV)
    cfg = json.loads(Path(cfg_path).read_text())
    assert cfg["hook_point_out"] == cfg["hook_point_in"] == "blocks.24.hook_resid_post"
    path = hf_hub_download(SAE, f"{SAE_FOLDER}/checkpoints/final.safetensors", revision=SAE_REV)
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        weight = checkpoint.get_tensor("decoder.weight")
        assert tuple(weight.shape) == (cfg["d_model"], cfg["d_sae"]) == (4096, 32768)
        vectors = weight.index_select(1, torch.tensor(feature_ids)).T.float().contiguous()
    norms = vectors.norm(dim=-1)
    assert torch.isfinite(vectors).all() and (norms > 0).all()
    return vectors / norms[:, None], norms.tolist()


def examples(dataset, tokenizer, n):
    indices = list(range(len(dataset)))
    random.Random(0).shuffle(indices)
    seen = set()
    used = 0
    # Deduplicate questions against the archive even when the dataset has repeated rows.
    old_questions = {dataset[index]["question"].strip().casefold() for index in indices[:1000]}
    for index in indices[1000:]:
        row = dataset[index]
        q = row["question"].strip()
        if q.casefold() in old_questions or q.casefold() in seen or not row["answer"]:
            continue
        answer = row["answer"][0].strip()
        if not answer or "\n" in answer or "\r" in answer:
            continue
        prompt = PREFIX + f"Question: {q.rstrip('?')}?\nAnswer:"
        prompt_ids = tokenizer.encode(prompt)
        full = tokenizer.encode(prompt + " " + answer)
        if full[:len(prompt_ids)] != prompt_ids or len(full) < len(prompt_ids) + 2:
            continue
        seen.add(q.casefold())
        middle = len(prompt_ids) + (len(full) - len(prompt_ids)) // 2
        yield index, len(full) - len(prompt_ids), full, middle
        used += 1
        if used == n:
            return
    raise ValueError(f"Requested {n} eligible items, found {used}.")


def make_stop_mask(tokenizer, eos_ids, vocab_size, device):
    import torch
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for start in range(0, vocab_size, 2048):
        ids = list(range(start, min(start + 2048, vocab_size)))
        tokens = tokenizer.batch_decode([[i] for i in ids], clean_up_tokenization_spaces=False)
        mask[start:start + len(ids)] = torch.tensor(["\n" in token for token in tokens])
    mask[eos_ids] = True
    if not 1 < int(mask.sum()) < vocab_size:
        raise ValueError("The tokenizer yielded an invalid stop vocabulary.")
    return mask.to(device)


def edit_last(output, directions):
    h = output[0] if isinstance(output, tuple) else output
    last = h[:, -1].float()
    changed = last + FRACTION * last.norm(dim=-1, keepdim=True) * directions
    patched = h.clone()
    patched[:, -1] = changed.to(h.dtype)
    if isinstance(output, tuple):
        return (patched,) + output[1:]
    return patched


def verify_sham(model, block, ids, directions):
    import torch
    with torch.inference_mode():
        ids = ids.expand(len(directions), -1)
        def logits():
            return model.lm_head(model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]).float()
        raw = logits()
        zeros = torch.zeros_like(directions)
        handle = block.register_forward_hook(lambda mod, args, out: edit_last(out, zeros))
        try:
            difference = (logits() - raw).abs().max().item()
        finally:
            handle.remove()
        if difference != 0.0:
            raise RuntimeError(f"Sham changed unpatched logits; maximum absolute error {difference}")
        return difference


def evaluate_prefix(model, block, ids, batches, mask, next_token):
    import torch
    with torch.inference_mode():
        scores = []
        assert next_token is None or not bool(mask[next_token])
        for batch in batches:
            handle = block.register_forward_hook(lambda mod, args, out: edit_last(out, batch))
            try:
                h = model.model(input_ids=ids.expand(len(batch), -1), use_cache=False).last_hidden_state
                logits = model.lm_head(h[:, -1]).float()
            finally:
                handle.remove()
            stop = torch.logsumexp(logits[:, mask], dim=-1)
            go = torch.logsumexp(logits[:, ~mask], dim=-1)
            signed = stop - go
            cond = None if next_token is None else (logits[:, next_token] - go).tolist()
            for i, logodds in enumerate(signed.tolist()):
                scores.append({"stop_log_odds": logodds,
                               "reference_logp_given_continue": None if cond is None else cond[i]})
        return scores


def summary(rows, feature_ids):
    rng = np.random.default_rng(8321)
    sampling = rng.integers(len(rows), size=(2000, len(rows)))

    def estimate(values):
        boot = values[sampling].mean(axis=1)
        return {"mean": float(values.mean()), "interval95": np.quantile(boot, [.025, .975]).tolist()}

    results = {}
    for stage in ("middle", "final"):
        metrics = ["stop_log_odds"]
        if stage == "middle":
            metrics.append("reference_logp_given_continue")
        for metric in metrics:
            scores = np.asarray([[condition[metric] for condition in row[stage]] for row in rows])
            response = (scores[:, 1::2] - scores[:, 2::2]) / 2
            control = response[:, 2:].mean(1)
            results[f"{stage}/{metric}"] = {
                "sham": estimate(scores[:, 0]),
                "half_difference_by_feature": {
                    str(key): estimate(response[:, j]) for j, key in enumerate(feature_ids)},
                "mean_absolute_control_half_difference": estimate(abs(response[:, 2:]).mean(1)),
                "target_minus_mean_control": {
                    str(key): estimate(response[:, j] - control) for j, key in enumerate(TARGETS)},
                "mean_target_minus_mean_control": estimate(response[:, :2].mean(1) - control),
            }
    return results


def steer_nq(args, parser):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if min(args.batch, args.n) < 1:
        parser.error("Use positive n and batch.")
    if not torch.cuda.is_available():
        parser.error("This run requires a CUDA GPU.")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    feature_ids = features()
    vectors, decoder_norms = load_directions(feature_ids)
    condition_vectors = [torch.zeros_like(vectors[0])]
    conditions = ["sham"]
    for feature, vector in zip(feature_ids, vectors):
        conditions.extend([f"+{feature}", f"-{feature}"])
        condition_vectors.extend([vector, -vector])
    batches = torch.stack(condition_vectors).cuda().split(args.batch)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    dataset = load_dataset(DATA, split="validation", revision=DATA_REV)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REV, torch_dtype=dtype, device_map={"": "cuda"}).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = sorted(set((eos if isinstance(eos, list) else [eos]) + [tokenizer.eos_token_id]))
    mask = make_stop_mask(tokenizer, eos_ids, model.config.vocab_size, "cuda")
    metadata = {
        "model": MODEL, "model_revision": MODEL_REV, "sae": SAE, "sae_revision": SAE_REV,
        "dataset": DATA, "dataset_revision": DATA_REV, "split": "validation",
        "dataset_fingerprint": dataset._fingerprint, "directions": feature_ids,
        "raw_decoder_norms": decoder_norms, "conditions": conditions, "fraction": FRACTION,
        "batch": args.batch, "n": args.n, "seed": 8321, "dataset_sampling_seed": 0,
        "eos_ids": eos_ids, "stop_token_ids": mask.nonzero().flatten().tolist(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dtype": str(dtype), "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in
                     ["torch", "transformers", "numpy", "datasets", "huggingface-hub", "safetensors", "accelerate"]},
    }
    block = model.model.layers[24]
    rows = []
    for index, length, full, mid in examples(dataset, tokenizer, args.n):
        tensor = torch.tensor(full, device="cuda").unsqueeze(0)
        if not rows:
            metadata["sham_max_abs_logit_difference"] = verify_sham(model, block, tensor, batches[0])
        middle = evaluate_prefix(model, block, tensor[:, :mid], batches, mask, full[mid])
        final = evaluate_prefix(model, block, tensor, batches, mask, None)
        rows.append({"nq_row": index, "answer_tokens": length, "middle": middle, "final": final})
        print(f"{len(rows)}/{args.n} questions evaluated", flush=True)
    metadata.update(seconds_including_setup=time.monotonic() - started,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated())
    record = {"metadata": metadata, "summary": summary(rows, feature_ids), "rows": rows}
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(args.out)


def load_paired(path):
    spec = importlib.util.spec_from_file_location("paired_answers_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_pairs(path, paired):
    items = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    index = {p["pair"]: p for p in items}
    assert len(index) == len(items)
    pairs = [index[f"{r}-{i:03d}"] for r in paired.RELATIONS for i in range(12)]
    assert all(p["relation"] == p["pair"].rsplit("-", 1)[0] for p in pairs)
    return pairs


def patch_at(output, directions, last):
    import torch
    h = output[0] if isinstance(output, tuple) else output
    idx = torch.arange(len(last), device=h.device)
    x = h[idx, last].float()
    changed = x + FRACTION * x.norm(dim=-1, keepdim=True) * directions
    out = h.clone()
    out[idx, last] = changed.to(h.dtype)
    return (out,) + output[1:] if isinstance(output, tuple) else out


def project(model, block, tokens, mask, last, directions):
    import torch
    with torch.inference_mode():
        handle = None
        if directions is not None:
            handle = block.register_forward_hook(lambda _m, _i, out: patch_at(out, directions, last))
        try:
            residual = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        finally:
            if handle is not None:
                handle.remove()
        idx = torch.arange(len(last), device=tokens.device)
        return model.lm_head(residual[idx,last]).float()


def logodds(logits, mask):
    import torch
    return torch.logsumexp(logits[:,mask], dim=1) - torch.logsumexp(logits[:,~mask], dim=1)


def summarize_crossed_pairs(pairs, rows, feature_ids):
    pair_ids = [p["pair"] for p in pairs]
    relations = np.asarray([p["relation"] for p in pairs])
    lookup = {(r["pair"], r["q"], r["a"], r["condition"]): r for r in rows}
    assert len(lookup) == len(rows) == 4 * len(pairs) * (1 + 2 * len(feature_ids))
    rng = np.random.default_rng(8321)
    strata = []
    for relation in sorted(set(relations)):
        positions = np.flatnonzero(relations == relation)
        strata.append(rng.choice(positions, size=(4000, len(positions))))
    draws = np.concatenate(strata, axis=1)
    def est(x):
        return {"mean": float(x.mean()), "ci95": np.quantile(x[draws].mean(1), [.025,.975]).tolist()}
    def contrast(x):
        return {"correct": est(x[:,0]), "swapped": est(x[:,1]), "correct_minus_swapped": est(x[:,0]-x[:,1])}
    out = {}
    for event in ("literal_lf", "stop"):
        def condition_vector(pair, condition):
            return [np.mean([lookup[(pair,q,q ^ swap,condition)][event] for q in (0,1)]) for swap in (0,1)]
        sham = np.array([condition_vector(p,"sham") for p in pair_ids])
        effects = np.stack([(np.array([condition_vector(p,f"+{f}") for p in pair_ids]) -
                             np.array([condition_vector(p,f"-{f}") for p in pair_ids])) / 2
                            for f in feature_ids], axis=-1)
        target = effects[:,:,:2].mean(2)
        controls = effects[:,:,2:].mean(2)
        endpoint = target - controls
        out[event] = {
            "sham": contrast(sham), "mean_target_effect": contrast(target), "mean_control_effect": contrast(controls),
            "target_minus_control_effect": contrast(endpoint),
            "by_target_minus_controls": {str(f): contrast(effects[:,:,j]-controls) for j,f in enumerate(TARGETS)},
            "interaction_by_relation": {rel: float((endpoint[:,0]-endpoint[:,1])[relations==rel].mean())
                                         for rel in sorted(set(relations))},
            "per_pair_target_minus_control_correct_minus_swapped": dict(zip(pair_ids, (endpoint[:,0]-endpoint[:,1]).tolist())),
        }
    return out


def steer_crossed_pairs(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.out.exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available() or args.batch < 1:
        raise ValueError("A CUDA GPU and positive batch size are required.")
    start = time.monotonic()
    paired = load_paired(args.paired_script)
    pairs = select_pairs(args.pairs, paired)
    feature_ids = features()
    vectors, norms = load_directions(feature_ids)
    conditions = ["sham"]
    patches = [torch.zeros_like(vectors[0])]
    for f,v in zip(feature_ids, vectors):
        conditions.extend([f"+{f}", f"-{f}"])
        patches.extend([v, -v])
    patches = torch.stack(patches).cuda()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, torch_dtype=dtype,
                                                 device_map={"": "cuda"}).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = sorted(set((eos if isinstance(eos,list) else [eos]) + [tokenizer.eos_token_id]))
    stop = make_stop_mask(tokenizer, eos_ids, model.config.vocab_size, "cuda")
    lf_ids = tokenizer.encode("\n", add_special_tokens=False)
    assert len(lf_ids) == 1 and bool(stop[lf_ids[0]])
    literal_lf = torch.zeros_like(stop)
    literal_lf[lf_ids] = True
    tasks = []
    for p in pairs:
        for q in (0,1):
            prompt = paired.prompt(p[f"q{q}"], "newline")
            prefix = tokenizer.encode(prompt, add_special_tokens=True)
            for a in (0,1):
                ids = tokenizer.encode(prompt + " " + p[f"a{a}"], add_special_tokens=True)
                assert ids[:len(prefix)] == prefix and len(ids) > len(prefix)
                for ci in range(len(conditions)):
                    tasks.append((ids, p["pair"], q, a, ci))
    tasks.sort(key=lambda t: len(t[0]))
    block = model.model.layers[24]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows = []
    for off in range(0,len(tasks),args.batch):
        chunk = tasks[off:off+args.batch]
        width = max(len(ids) for ids,*_ in chunk)
        tokens = torch.tensor([ids+[pad]*(width-len(ids)) for ids,*_ in chunk], device="cuda")
        last = torch.tensor([len(ids)-1 for ids,*_ in chunk], device="cuda")
        mask = (torch.arange(width, device="cuda")[None,:] <= last[:,None]).long()
        dirs = patches[[t[-1] for t in chunk]]
        if off == 0:
            raw = project(model, block, tokens, mask, last, None)
            sham = project(model, block, tokens, mask, last, torch.zeros_like(dirs))
            diff = (raw - sham).abs().max().item()
            if diff != 0.:
                raise AssertionError(f"Zero patch changed logits by {diff}.")
            del raw, sham
        logits = project(model, block, tokens, mask, last, dirs)
        scores = torch.stack([logodds(logits,literal_lf), logodds(logits,stop)], dim=1).tolist()
        for (_,p,q,a,ci), (lf,total) in zip(chunk,scores):
            rows.append({"pair": p,"q": q,"a": a,"condition": conditions[ci],"literal_lf": lf,"stop": total})
        if (off//args.batch) % 20 == 0:
            print(f"{len(rows)}/{len(tasks)} crossed interventions",flush=True)
    meta = {"model": MODEL, "model_revision": MODEL_REV, "sae_revision": SAE_REV,
        "pairs_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest(), "pairs": len(pairs),
        "paired_script_sha256": hashlib.sha256(args.paired_script.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "steer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dtype": str(dtype), "gpu": torch.cuda.get_device_name(), "batch": args.batch,
        "features": feature_ids, "decoder_norms": norms, "fraction": FRACTION, "exact_lf_id": lf_ids[0],
        "stop_ids": stop.nonzero().flatten().tolist(), "sham_max_abs_error": diff,
        "seconds": time.monotonic()-start, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "packages": {p: importlib.metadata.version(p) for p in ("torch","numpy","transformers","huggingface-hub")}}
    record = {"metadata": meta, "summary": summarize_crossed_pairs(pairs, rows, feature_ids), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(args.out)


def pipe_examples(prefix):
    lines = prefix.splitlines(keepends=True)
    assert sum(line.startswith("Answer:") for line in lines) == 5
    return "".join(line[:-1] + "|\n" if line.startswith("Answer:") else line for line in lines)


def event_ids(tokenizer, eos_ids, vocab_size):
    events = {name: [] for name in ("exact_newline", "exact_pipe", "exact_pipe_newline", "newline_start", "pipe_start")}
    for start in range(0, vocab_size, 2048):
        ids = range(start, min(start + 2048, vocab_size))
        decoded = tokenizer.batch_decode([[i] for i in ids], clean_up_tokenization_spaces=False)
        for ident, text in zip(ids, decoded):
            for name, literal in (("exact_newline", "\n"), ("exact_pipe", "|"), ("exact_pipe_newline", "|\n")):
                if text == literal:
                    events[name].append(ident)
            if text.startswith("\n"):
                events["newline_start"].append(ident)
            if text.startswith("|"):
                events["pipe_start"].append(ident)
    events["eos"] = sorted(set(eos_ids))
    assert all(events[key] for key in ("exact_newline", "exact_pipe", "newline_start", "pipe_start", "eos"))
    return {key: value for key, value in events.items() if value}


def condition_scores(model, block, ids, directions, events):
    import torch
    with torch.inference_mode():
        scores = []
        for batch in directions:
            handle = block.register_forward_hook(lambda mod, inp, out: edit_last(out, batch))
            try:
                h = model.model(input_ids=ids.expand(len(batch), -1), use_cache=False).last_hidden_state
                logits = model.lm_head(h[:, -1]).float()
            finally:
                handle.remove()
            # Stable even when an event dominates the distribution. Complement normalization
            # is computed explicitly so that near-unit probabilities retain finite log odds.
            by_event = []
            for mask in events.values():
                yes = torch.logsumexp(logits[:, mask], -1)
                no = torch.logsumexp(logits[:, ~mask], -1)
                by_event.append(yes - no)
            scores.extend(torch.stack(by_event, dim=1).cpu().tolist())
        return scores


def summarize_delimiters(rows, events, feature_ids):
    # Axes: question, format, condition, event. Preserve the same sampled
    # questions in every simple effect and every format-by-event contrast.
    scores = np.asarray([[r["newline"], r["pipe"]] for r in rows])
    response = (scores[:, :, 1::2] - scores[:, :, 2::2]) / 2
    centered = response[:, :, :2] - response[:, :, 2:].mean(axis=2, keepdims=True)
    rng = np.random.default_rng(8321)
    boot = rng.integers(len(rows), size=(2000, len(rows)))

    def estimate(values):
        rep = values[boot].mean(axis=1)
        return {"mean": float(values.mean()), "interval95": np.quantile(rep, [0.025, 0.975]).tolist()}

    def by_target(values):
        result = {str(fid): estimate(values[:, i]) for i, fid in enumerate(TARGETS)}
        result["target_mean"] = estimate(values.mean(axis=1))
        return result

    result = {"effects": {}, "between_formats": {}, "event_contrasts": {}}
    for k, event in enumerate(events):
        for f, fmt in enumerate(("newline", "pipe")):
            result["effects"][f"{fmt}/{event}"] = {
                "sham_log_odds": estimate(scores[:, f, 0, k]),
                "half_difference_by_feature": {str(v): estimate(response[:, f, i, k]) for i, v in enumerate(feature_ids)},
                "target_minus_mean_control": by_target(centered[:, f, :, k]),
                "mean_absolute_control_half_difference": estimate(abs(response[:, f, 2:, k]).mean(axis=1)),
            }
        result["between_formats"][event] = {
            "pipe_minus_newline_sham_log_odds": estimate(scores[:, 1, 0, k] - scores[:, 0, 0, k]),
            "pipe_minus_newline_target_effect": by_target(centered[:, 1, :, k] - centered[:, 0, :, k]),
        }
    for a, b in (("exact_pipe", "exact_newline"), ("pipe_start", "newline_start")):
        diff = centered[..., events.index(a)] - centered[..., events.index(b)]
        result["event_contrasts"][f"{a}_minus_{b}"] = {
            "newline_format": by_target(diff[:, 0]), "pipe_format": by_target(diff[:, 1]),
            "pipe_format_minus_newline_format": by_target(diff[:, 1] - diff[:, 0]),
        }
    return result


def compare_delimiters(args, parser):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.skip < 0 or min(args.n, args.batch) < 1:
        parser.error("Use nonnegative skip, positive n and positive batch.")
    if not torch.cuda.is_available() or args.out.exists():
        parser.error("A CUDA runtime and a new output path are required.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    dataset = load_dataset(DATA, split="validation", revision=DATA_REV)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REV, torch_dtype=dtype, device_map={"": "cuda"}).eval()
    block = model.model.layers[24]
    feat = features()
    vectors, norms = load_directions(feat)
    dirs = torch.stack([torch.zeros_like(vectors[0])] + [sign * v for v in vectors for sign in (1, -1)]).cuda().split(args.batch)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    events = event_ids(tok, [x for x in eos + [tok.eos_token_id] if x is not None], model.config.vocab_size)
    masks = {}
    for name, ids in events.items():
        mask = torch.zeros(model.config.vocab_size, dtype=torch.bool, device="cuda")
        mask[ids] = True
        masks[name] = mask
    prefix_pipe = pipe_examples(PREFIX)
    metadata = {
        "model": MODEL, "model_revision": MODEL_REV, "sae": SAE, "sae_revision": SAE_REV,
        "dataset": DATA, "dataset_revision": DATA_REV, "dataset_fingerprint": dataset._fingerprint,
        "skip": args.skip, "n": args.n, "batch": args.batch, "feature_ids": feat, "raw_decoder_norms": norms,
        "conditions": ["sham"] + [f"{sign}{v}" for v in feat for sign in ("+", "-")],
        "fraction": FRACTION, "selection_seed": 8321, "question_seed": 0, "bootstrap_seed": 8321,
        "event_names": list(events), "event_ids": events,
        "newline_prefix": PREFIX, "pipe_prefix": prefix_pipe, "torch_dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy", "datasets", "safetensors", "accelerate", "huggingface-hub")},
        "source_hashes": {Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "sham_max_abs_logit_difference": {},
    }
    rows = []
    sample = examples(dataset, tok, args.skip + args.n)
    for index, n_answer, full, _mid in itertools.islice(sample, args.skip, args.skip + args.n):
        item = dataset[index]
        question = item["question"].strip()
        suffix = f"Question: {question.rstrip('?')}?\nAnswer:"
        pipe_prompt = prefix_pipe + suffix
        answer = item["answer"][0].strip()
        full_pipe = tok.encode(pipe_prompt + " " + answer)
        assert full_pipe == tok.encode(pipe_prompt) + full[-n_answer:]
        row = {"nq_row": index, "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
               "answer_tokens": n_answer, "answer_token_ids": full[-n_answer:]}
        for label, token_ids in (("newline", full), ("pipe", full_pipe)):
            input_ids = torch.tensor(token_ids, device="cuda").unsqueeze(0)
            if not rows:
                metadata["sham_max_abs_logit_difference"][label] = verify_sham(model, block, input_ids, dirs[0])
            row[label] = condition_scores(model, block, input_ids, dirs, masks)
        rows.append(row)
        print(f"{len(rows)}/{args.n} delimiter pairs", flush=True)
    assert len(rows) == args.n and len({r["nq_row"] for r in rows}) == args.n
    metadata.update(seconds_including_setup=time.monotonic() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    record = {"metadata": metadata, "summary": summarize_delimiters(rows, list(events), feat), "rows": rows}
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)


def has_lf(token):
    # Neuronpedia serializes actual LF in these LlamaScope token strings.
    return "\n" in token


def summarize_display(data):
    seen = set()
    counts = collections.defaultdict(collections.Counter)
    for example in data["activations"]:
        tokens = example["tokens"]
        peak = example["maxValueTokenIndex"]
        if not tokens or example["maxValue"] <= 0:
            continue
        assert 0 <= peak < len(tokens) and len(tokens) == len(example["values"])
        assert abs(example["values"][peak] - example["maxValue"]) < 0.01
        group = "top" if example["binMin"] == -1 else "binned"
        signature = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        for name in ("all", group):
            bucket = counts[name]
            bucket["positive_windows"] += 1
            key = (name, signature)
            if key in seen:
                continue
            seen.add(key)
            bucket["unique_windows"] += 1
            bucket["peak_contains_lf"] += has_lf(tokens[peak])
            if peak + 1 < len(tokens):
                bucket["visible_next"] += 1
                bucket["next_contains_lf"] += has_lf(tokens[peak + 1])
            if peak > 0:
                bucket["visible_previous"] += 1
                bucket["previous_contains_lf"] += has_lf(tokens[peak - 1])
    return dict(counts)


def analyze_displays(args):
    import requests
    records = []
    for feature in features():
        url = f"https://www.neuronpedia.org/api/feature/llama3.1-8b/24-llamascope-res-32k/{feature}"
        response = requests.get(url, timeout=25)
        response.raise_for_status()
        data = response.json()
        assert str(data["index"]) == str(feature) and data["layer"] == "24-llamascope-res-32k"
        records.append({
            "feature": feature, "role": "target" if feature in TARGETS else "control",
            "url": url, "response_sha256": hashlib.sha256(response.content).hexdigest(),
            "activation_fraction_reported": data.get("frac_nonzero"),
            "positive_lf_logit_tokens_in_first_10": sum(map(has_lf, (data.get("pos_str") or [])[:10])),
            "number_positive_logit_tokens_read": len((data.get("pos_str") or [])[:10]),
            "display": summarize_display(data),
        })
    args.out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    nq = commands.add_parser("nq", help="Steer middle and final answer positions on NQ-Open")
    nq.add_argument("--n", type=int, default=32)
    nq.add_argument("--batch", type=int, default=4, help="Intervention conditions per forward pass")
    nq.add_argument("--out", type=Path, required=True)
    crossed = commands.add_parser("crossed", help="Test factual selectivity on reciprocal PopQA pairs")
    paired_directory = Path(__file__).resolve().parent.parent / "paired-answers"
    crossed.add_argument("--pairs", type=Path, default=paired_directory / "pairs.jsonl")
    crossed.add_argument("--paired-script", type=Path, default=paired_directory / "paired.py")
    crossed.add_argument("--batch", type=int, default=32)
    crossed.add_argument("--out", type=Path, required=True)
    swap = commands.add_parser("delimiter", help="Cross demonstrated delimiters and feature interventions")
    swap.add_argument("--skip", type=int, default=32)
    swap.add_argument("--n", type=int, default=64)
    swap.add_argument("--batch", type=int, default=7)
    swap.add_argument("--out", required=True, type=Path)
    displays = commands.add_parser("displays", help="Inspect current and next tokens in public feature examples")
    displays.add_argument("--out", required=True, type=Path)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv.insert(0, "nq")
    args = parser.parse_args(argv)
    if args.command == "nq":
        steer_nq(args, nq)
    elif args.command == "crossed":
        steer_crossed_pairs(args)
    elif args.command == "delimiter":
        compare_delimiters(args, swap)
    else:
        analyze_displays(args)


if __name__ == "__main__":
    main()
