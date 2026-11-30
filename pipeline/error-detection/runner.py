"""Greedy open-QA answers, crossed counterfactual replay, and balanced verification."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


try:
    import generated_errors as archive
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "termination/experiments/generated-errors"))
    import generated_errors as archive


MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "smol": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
    "llama": ("unsloth/Meta-Llama-3.1-8B", "e9a141a2091ea561b96483212645a2a05e6f99fc"),
}
DATA = {
    "nq": (archive.DATA, archive.DATA_REV, "validation"),
    "wq": ("stanfordnlp/web_questions", "0e473cbe21d1e91ec18da343644498be6a3f5454", "test"),
}
VERDICT = (" True", " False")
VERIFY_DEMOS = (
    ("What planet do people live on?", "Earth", "True"),
    ("What do bees make?", "granite", "False"),
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def demo_prefix(fmt):
    if fmt == "nl":
        return archive.PREFIX
    return "".join(line.rstrip("\n") + "|\n" if line.startswith("Answer:") else line
                   for line in archive.PREFIX.splitlines(keepends=True))


def prompt(question, fmt):
    return demo_prefix(fmt) + f"Question: {question.rstrip('?')}?\nAnswer:"


def verifier(question, answer, reverse):
    choices = "False or True" if reverse else "True or False"
    instruction = f"Decide whether the proposed answer correctly answers the question. Respond with {choices}.\n"
    def example(q, a):
        return f"Question: {q}\nProposed answer: {a}\nJudgment ({choices}):"
    demos = "".join(example(q, a) + " " + label + "\n" for q, a, label in VERIFY_DEMOS)
    return instruction + demos + example(question.rstrip("?") + "?", answer)


def cohort(dataset, name, n):
    if name == "nq":
        return archive.select(dataset, n)
    indices = list(range(len(dataset)))
    random.Random(73406).shuffle(indices)
    seen, rows = set(), []
    for i in indices:
        item = dataset[i]
        q = item["question"].strip()
        key = archive.canonical(q, False)
        if not key or key in seen or not any(archive.canonical(a) for a in item["answers"]):
            continue
        seen.add(key)
        rows.append({"index": i, "question": q, "aliases": item["answers"]})
        if len(rows) == n:
            return rows
    raise ValueError(f"Only {len(rows)} eligible questions.")


def swaps(rows):
    def key(i):
        q = archive.canonical(rows[i]["question"], False)
        return q.split()[0], len(q), rows[i]["index"]
    order = sorted(range(len(rows)), key=key)
    result = {}
    offset = 0
    while offset < len(order):
        size = 3 if len(order) - offset == 3 else 2
        block = order[offset:offset+size]
        assert len(block) == size
        for j, i in enumerate(block):
            result[i] = (block[(j+1) % size], min(block))
        offset += size
    assert sorted(i for i, _ in result.values()) == list(range(len(rows)))
    return result


def vocabulary(tok, model):
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    eos.add(tok.eos_token_id)
    eos.discard(None)
    sets = {k: [] for k in ("nl_exact", "nl_start", "bar_exact", "bar_start", "bar_nl_start", "contains_nl")}
    valid = sorted(i for i in set(tok.get_vocab().values()) if i < model.config.vocab_size)
    for off in range(0, len(valid), 2048):
        ids = valid[off:off+2048]
        texts = tok.batch_decode([[i] for i in ids], clean_up_tokenization_spaces=False)
        for i, s in zip(ids, texts):
            cond = (s == "\n", s.startswith("\n"), s == "|", s.startswith("|"), s.startswith("|\n"), "\n" in s)
            for name, keep in zip(sets, cond):
                if keep:
                    sets[name].append(i)
    if len(sets["bar_exact"]) != 1 or not sets["nl_exact"] or not eos:
        raise ValueError("Unexpected delimiter or EOS vocabulary in the pinned tokenizer.")
    sets["stop"] = sorted(set(sets["contains_nl"]) | eos)
    return sets, sorted(eos)


def pad_right(batch, tok, device):
    lengths = torch.tensor([len(ids) for ids in batch], device=device)
    width = max(map(len, batch))
    data = torch.tensor([ids + [tok.pad_token_id]*(width-len(ids)) for ids in batch], device=device)
    mask = (torch.arange(width, device=device)[None] < lengths[:, None]).long()
    return data, mask


@torch.inference_mode()
def generate(rows, model, tok, events, eos, bs):
    from transformers import StoppingCriteria, StoppingCriteriaList
    dev = model.device
    stop = set(events["stop"])
    stop_mask = torch.zeros(model.config.vocab_size, device=dev, dtype=torch.bool)
    stop_mask[list(stop)] = True

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            return stop_mask[input_ids[:, -1]]

    for off in range(0, len(rows), bs):
        part = rows[off:off+bs]
        enc = tok([prompt(r["question"], "nl") for r in part], padding=True, return_tensors="pt").to(dev)
        generated = model.generate(**enc, do_sample=False, max_new_tokens=18, pad_token_id=tok.pad_token_id,
            eos_token_id=eos, stopping_criteria=StoppingCriteriaList([Stop()]),
            return_dict_in_generate=True, output_logits=True)
        paths = generated.sequences[:, enc.input_ids.shape[1]:]
        realized, entropy = [], []
        for t, v in enumerate(generated.logits):
            lp = v.float().log_softmax(-1)
            realized.append(lp.gather(1, paths[:, t:t+1]).squeeze(1))
            entropy.append(-(lp.exp() * lp).sum(1))
        realized = torch.stack(realized, 1).tolist()
        entropy = torch.stack(entropy, 1).tolist()
        for b, (r, ids) in enumerate(zip(part, paths.tolist())):
            n, text, kind, clean = archive.boundary_result(ids, tok, set(eos), stop)
            content = realized[b][:n]
            ent = entropy[b][:n]
            r.update(answer=text, termination=kind, clean=clean, empty=not bool(text), capped=kind=="cap",
                     n_tokens=n, gen_ids=ids[:min(n+1, len(ids))],
                     gen_mean_lp=sum(content)/n if n else None, gen_min_lp=min(content) if n else None,
                     gen_mean_entropy=sum(ent)/n if n else None, **archive.labels(text, r["aliases"]))
        del generated
    print("Greedy generation complete", flush=True)


def encode_replay(tok, ctx, answer):
    prefix = tok.encode(ctx, add_special_tokens=True)
    whole = tok.encode(ctx+" "+answer, add_special_tokens=True)
    if not answer or len(whole) <= len(prefix) or whole[:len(prefix)] != prefix:
        return None
    return whole, len(prefix)


@torch.inference_mode()
def replay(rows, model, tok, events, mapping, bs):
    tasks = []
    metrics = ("mean_lp", "sum_lp", "literal", "start", "printed", "stop")
    for i,r in enumerate(rows):
        r["replay_ok"] = True
        for ctx, j in (("own", i), ("swap", mapping[i][0])):
            for fmt in ("nl", "bar"):
                label = f"{ctx}_{fmt}"
                for m in metrics:
                    r[label+"_"+m] = None
                encoded = encode_replay(tok, prompt(rows[j]["question"], fmt), r["answer"])
                if encoded is None:
                    r["replay_ok"] = False
                    continue
                whole, prefix = encoded
                # Appending the bare-bar ID lets one forward score both steps of | + LF.
                sequence = whole + events["bar_exact"] if fmt == "bar" else whole
                tasks.append((sequence, prefix, len(whole), i, label, fmt))
    tasks.sort(key=lambda x:len(x[0]))
    head = model.get_output_embeddings()
    for off in range(0, len(tasks), bs):
        part = tasks[off:off+bs]
        input_ids, mask = pad_right([t[0] for t in part], tok, model.device)
        h = model.base_model(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
        positions = [(b,k) for b, (s,p,*_) in enumerate(part) for k in range(p-1, len(s))]
        b_idx, p_idx = zip(*positions)
        lp = head(h[list(b_idx), list(p_idx)]).float().log_softmax(-1)
        cursor = 0
        for b, (s,p,end,i,label,fmt) in enumerate(part):
            n = end-p
            content = lp[cursor+torch.arange(n, device=model.device), input_ids[b,p:end]]
            after = lp[cursor+n]
            exact = after[events[fmt+"_exact"]].logsumexp(0)
            family = after[events[fmt+"_start"]].logsumexp(0)
            printed = family
            if fmt == "bar":
                split = exact + lp[cursor+n+1, events["nl_start"]].logsumexp(0)
                joined = after[events["bar_nl_start"]].logsumexp(0)
                printed = torch.logaddexp(joined, split)
            all_stop = after[events["stop"]].logsumexp(0)
            values = torch.stack([content.mean(), content.sum(), exact, family, printed, all_stop]).tolist()
            if values[2] > values[3] + 1e-5 or values[4] > values[3] + 1e-5:
                raise ValueError("Unexpected delimiter family nesting.")
            rows[i].update({label+"_"+k:v for k,v in zip(metrics,values)})
            cursor += len(s)-p+1
        assert cursor == len(lp)
    print("Counterfactual replay complete", flush=True)


@torch.inference_mode()
def verify(rows, model, tok, mapping, bs):
    tasks = []
    for i,r in enumerate(rows):
        for name,j in (("verify",i),("verify_swap",mapping[i][0])):
            for reverse, order in ((False,"tf"), (True,"ft")):
                ctx = verifier(rows[j]["question"], r["answer"], reverse)
                prefix = tok.encode(ctx, add_special_tokens=True)
                scored = [tok.encode(ctx + verdict, add_special_tokens=True) for verdict in VERDICT]
                if any(s[:len(prefix)] != prefix or len(s) <= len(prefix) for s in scored):
                    raise ValueError("Verifier labels disturb the prompt-token boundary")
                if all(len(s) == len(prefix)+1 for s in scored):
                    tasks.append((prefix, len(prefix), [s[-1] for s in scored], i, name+"_"+order, 0))
                else:
                    for sign,s in zip((1,-1),scored):
                        tasks.append((s[:-1],len(prefix),s[len(prefix):],i,name+"_"+order,sign))
    tasks.sort(key=lambda x:len(x[0]))
    for off in range(0,len(tasks),bs):
        part=tasks[off:off+bs]
        ids,mask=pad_right([x[0] for x in part],tok,model.device)
        h=model.base_model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        needed=[(b,k) for b,(s,p,*_) in enumerate(part) for k in range(p-1,len(s))]
        ix,jx=zip(*needed)
        lp=model.get_output_embeddings()(h[list(ix),list(jx)]).float().log_softmax(-1)
        cursor=0
        for s,p,targets,i,label,sign in part:
            if sign == 0:
                value = (lp[cursor,targets[0]]-lp[cursor,targets[1]]).item()
            else:
                coords = torch.arange(len(targets),device=model.device)+cursor
                value = sign*lp[coords,targets].sum().item()
            rows[i][label] = rows[i].get(label,0.0) + value
            cursor += len(s)-p+1
        assert cursor == len(lp)
    for r in rows:
        for name in ("verify","verify_swap"):
            r[name]=(r[name+"_tf"]+r[name+"_ft"])/2
    print("Balanced verification complete",flush=True)


@torch.inference_mode()
def score_file(source, destination, model, tok, encode, coefs, batch):
    started = time.monotonic()
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    by_id = {r["uid"]: r for r in records}
    assert len(by_id) == len(records) and {r["model"] for r in records} == {"llama"}
    tasks, scored = [], []
    for index, r in enumerate(records):
        item = {"uid": r["uid"]}
        for ctx, qid in (("own", r["uid"]), ("swap", r["swapped_uid"])):
            for part in ("two", "eight"):
                item[f"{ctx}_{part}"] = None
            sequence = encode_replay(tok, prompt(by_id[qid]["question"], "nl"), r["answer"])
            if sequence is not None:
                ids, prefix = sequence
                tasks.append((ids, prefix, index, ctx))
        scored.append(item)
    tasks.sort(key=lambda x: len(x[0]))
    block = model.model.layers[24]
    for start in range(0, len(tasks), batch):
        chunk = tasks[start:start + batch]
        data, mask = pad_right([v[0] for v in chunk], tok, model.device)
        captured = []

        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            means = torch.stack([h[b, prefix:len(ids)].float().mean(0)
                                 for b, (ids, prefix, _, _) in enumerate(chunk)])
            captured.append(means)

        handle = block.register_forward_hook(hook)
        try:
            model.model(input_ids=data, attention_mask=mask, use_cache=False)
        finally:
            handle.remove()
        assert len(captured) == 1
        z = encode(captured[0])
        s = (z - coefs[:, 1]) * (coefs[:, 0] / coefs[:, 2])
        assert s.shape == (len(chunk), 10) and np.isfinite(s).all()
        for b, (_, _, index, ctx) in enumerate(chunk):
            scored[index].update({f"{ctx}_two": float(s[b, :2].sum()),
                                  f"{ctx}_eight": float(s[b, 2:].sum()),
                                  f"{ctx}_activations": z[b].tolist()})
    path = destination / (source.stem + "-sae.jsonl")
    payload = "".join(json.dumps(r, allow_nan=False) + "\n" for r in scored).encode()
    path.write_bytes(payload)
    return {"source": source.name, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "output": path.name, "output_sha256": hashlib.sha256(payload).hexdigest(),
            "n": len(records), "n_own_swap_prefixes": len(tasks), "seconds": time.monotonic() - started}


def generate_cohort(a):
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if a.n<2 or a.batch<1 or not torch.cuda.is_available():
        a.parser.error("Use a CUDA runtime, at least two rows, and a positive batch size.")
    if a.out.exists() or a.out.with_suffix(".meta.json").exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    checkpoint,rev=MODELS[a.model]
    dataset,dsrev,split=DATA[a.dataset]
    ds=load_dataset(dataset,revision=dsrev,split=split)
    rows=cohort(ds,a.dataset,a.n)
    mapping=swaps(rows)
    for i,r in enumerate(rows):
        r.update(uid=f"{a.dataset}:{r['index']}",dataset=a.dataset,model=a.model,
                 swapped_uid=f"{a.dataset}:{rows[mapping[i][0]]['index']}",swap_block=f"{a.dataset}:{mapping[i][1]}")
    tok=AutoTokenizer.from_pretrained(checkpoint,revision=rev)
    tok.padding_side="left"
    if tok.pad_token_id is None:
        tok.pad_token_id=tok.eos_token_id
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=AutoModelForCausalLM.from_pretrained(checkpoint,revision=rev,torch_dtype=dtype,device_map={"":"cuda"}).eval()
    events,eos=vocabulary(tok,model)
    times={}
    for name,func,args in [
        ("generation",generate,(rows,model,tok,events,eos,a.batch)),
        ("replay",replay,(rows,model,tok,events,mapping,a.batch)),
        ("verifier",verify,(rows,model,tok,mapping,a.batch)),
    ]:
        t=time.monotonic()
        func(*args)
        torch.cuda.synchronize()
        times[name]=time.monotonic()-t
    meta={"model":checkpoint,"revision":rev,"dataset":dataset,"dataset_revision":dsrev,"split":split,
          "dataset_fingerprint":ds._fingerprint,"n":len(rows),"batch":a.batch,"gpu":torch.cuda.get_device_name(),
          "dtype":str(dtype),"peak_gib":torch.cuda.max_memory_allocated()/2**30,"seconds":time.monotonic()-start,
          "times":times,"eos":eos,"events":events,"script_sha256":sha(Path(__file__).read_bytes()),
          "archive_util_sha256":sha(Path(archive.__file__).read_bytes()),"cohort_sha256":sha(
          "\n".join(f"{r['uid']} {r['swapped_uid']}" for r in rows).encode()),"versions":{
          k:importlib.metadata.version(k) for k in ["torch","datasets","transformers","tokenizers","huggingface-hub"]}}
    tmp=a.out.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows),encoding="utf-8",newline="\n")
    tmp.replace(a.out)
    meta["output_sha256"]=sha(a.out.read_bytes())
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps({k:meta[k] for k in ("model","dataset","n","gpu","seconds","times","output_sha256")}),flush=True)


def replay_sae(a):

    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        import boolq_transfer as frozen
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "termination/experiments/binary-transfer"))
        import boolq_transfer as frozen

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("LlamaScope replay requires a bfloat16-capable GPU")
    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    paths = [a.out / (s.stem + "-sae.jsonl") for s in a.inputs]
    meta_path = a.out / "llama-sae.meta.json"
    if any(path.exists() for path in paths + [meta_path]):
        raise FileExistsError("Use a fresh output directory")
    coefs = frozen.coefficient_table(a.calibration)
    hp, ckpt = [hf_hub_download(frozen.SAE, f"{frozen.FOLDER}/{f}", revision=frozen.SAE_REV)
                for f in ("hyperparams.json", "checkpoints/final.safetensors")]
    encode = frozen.encoder(hp, ckpt)
    tok = AutoTokenizer.from_pretrained(frozen.MODEL, revision=frozen.MODEL_REV)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(frozen.MODEL, revision=frozen.MODEL_REV,
            torch_dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    results = [score_file(s, a.out, model, tok, encode, coefs, a.batch) for s in a.inputs]
    meta = {"model": frozen.MODEL, "revision": frozen.MODEL_REV, "sae": frozen.SAE,
            "sae_revision": frozen.SAE_REV, "feature_ids": frozen.IDS, "coefs": coefs.tolist(),
            "calibration_sha256": hashlib.sha256(a.calibration.read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "results": results, "gpu": torch.cuda.get_device_name(), "batch": a.batch,
            "seconds": time.monotonic() - started, "peak_gib": torch.cuda.max_memory_allocated()/2**30}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(results), flush=True)


def main():
    root_parser = argparse.ArgumentParser(description=__doc__)
    commands = root_parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("generate", help='Generate and verify closed-book answers')
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--dataset",choices=DATA,required=True)
    p.add_argument("--n",type=int,default=768)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--out",required=True,type=Path)
    p.set_defaults(handler=generate_cohort, parser=p)

    p = commands.add_parser("sae-replay", help='Apply the frozen ProbeDrift detector to generated answers and their question swaps')
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=12)
    p.set_defaults(handler=replay_sae)

    # Accept the original single-command invocation as well.
    argv = sys.argv[1:]
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["generate", *argv]
    args = root_parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    main()
