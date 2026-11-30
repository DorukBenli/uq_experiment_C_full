"""Score passage sufficiency, answer status and printed endings on fixed answers."""

import argparse
import gzip
import hashlib
import json
import platform
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "error-detection"))

# Score question-only sufficiency and three evidence relations for each fixed answer

CHECKPOINTS = {
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "llama": ("unsloth/Meta-Llama-3.1-8B", "e9a141a2091ea561b96483212645a2a05e6f99fc"),
}


SUFF_PREFIX = (
    "Does the passage give enough information to answer the question? Use Yes or No.\n"
    "Passage: The library opened in 1912.\nQuestion: When did the library open?\nEnough: Yes\n"
    "Passage: The bridge is made of stone.\nQuestion: Who built the bridge?\nEnough: No\n"
    "Passage: The winner was Mira.\nQuestion: Who won?\nEnough: Yes\n"
)


REL_PREFIX = (
    "Judge the proposed answer using only the passage. Use Yes if supported, No if contradicted, "
    "or Unknown if the passage does not settle the answer.\n"
    "Passage: The library opened in 1912.\nQuestion: When did the library open?\nAnswer: 1912\nVerdict: Yes\n"
    "Passage: The bridge is made of stone.\nQuestion: Who built the bridge?\nAnswer: Ana\nVerdict: Unknown\n"
    "Passage: The winner was Mira alone.\nQuestion: Who won?\nAnswer: Theo\nVerdict: No\n"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def passage_hash(passage):
    normalized = " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", passage).casefold()))
    return digest(normalized.encode())


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare(contexts, answers):
    by_uid = {row["uid"]: row for row in answers}
    if len(by_uid) != len(answers) or set(by_uid) != {r["uid"] for r in contexts}:
        raise ValueError("Answer and context question IDs must match exactly.")
    unique = {}
    for row in contexts:
        uid = row["uid"]
        record = by_uid[uid]
        if record["question"] != row["question"] or record["dataset"] != row["dataset"]:
            raise ValueError(f"Question identity mismatch for {uid}")
        for state in ("present", "removed"):
            sha = row[state + "_hash"]
            passage = row[state + "_passage"]
            if sha != passage_hash(passage):
                raise ValueError(f"Passage identity mismatch for {uid}")
            key = (uid, sha)
            if key not in unique:
                answer = record["answer"]
                unique[key] = dict(
                    uid=uid,
                    model=record["model"],
                    dataset=record["dataset"],
                    passage_hash=sha,
                    answer_hash=digest(answer.encode()),
                    states=[],
                    passage=passage,
                    question=row["question"],
                    answer=answer,
                )
            unique[key]["states"].append(state)
    return list(unique.values())


def make_status_tasks(rows, tokenizer):
    tasks = []
    for i, row in enumerate(rows):
        item = f"Passage: {row['passage']}\nQuestion: {row['question']}"
        cases = [
            (SUFF_PREFIX + item + "\nEnough:", (" Yes", " No"), "suff"),
            (
                REL_PREFIX + item + f"\nAnswer: {row['answer']}\nVerdict:",
                (" Yes", " No", " Unknown"),
                "relation",
            ),
        ]
        for prompt, labels, kind in cases:
            ids = tokenizer.encode(prompt, add_special_tokens=True)
            # A contextual check guards against tokenization changes at the answer boundary.
            endings = [tokenizer.encode(prompt[-12:] + t, add_special_tokens=False) for t in labels]
            tail = tokenizer.encode(prompt[-12:], add_special_tokens=False)
            if any(len(s) != len(tail) + 1 or s[:-1] != tail for s in endings):
                raise ValueError(f"Invalid label boundary for {kind}")
            tasks.append((ids, [s[-1] for s in endings], i, kind))
    return sorted(tasks, key=lambda task: len(task[0]))


def score_status_prompts(tasks, rows, model, tokenizer, batch):
    import torch

    with torch.inference_mode():
        for start in range(0, len(tasks), batch):
            part = tasks[start : start + batch]
            lengths = [len(t[0]) for t in part]
            ids = torch.full((len(part), max(lengths)), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, (encoded, _, _, _) in enumerate(part):
                ids[i, : len(encoded)] = torch.as_tensor(encoded)
                mask[i, : len(encoded)] = 1
            hidden = model.base_model(
                input_ids=ids.to(model.device), attention_mask=mask.to(model.device), use_cache=False
            ).last_hidden_state
            h = hidden[
                torch.arange(len(part), device=model.device), torch.as_tensor(lengths, device=model.device) - 1
            ]
            logit = model.get_output_embeddings()(h).float()
            for i, (_, labels, index, kind) in enumerate(part):
                choices = logit[i, labels].tolist()
                if kind == "suff":
                    rows[index]["sufficiency"] = choices[0] - choices[1]
                else:
                    rows[index]["support_unknown"] = choices[0] - choices[2]
                    rows[index]["contradict_unknown"] = choices[1] - choices[2]


def run_status(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or args.batch < 1 or args.out.exists():
        raise ValueError("An NVIDIA GPU, positive batch size and fresh output path are required.")
    start = time.monotonic()
    answers = [r for p in args.answers for r in read_rows(p)]
    if any(r["model"] != args.model for r in answers):
        raise ValueError("Model identity mismatch")
    rows = prepare(read_rows(args.contexts), answers)
    name, revision = CHECKPOINTS[args.model]
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=dtype, device_map={"": "cuda"}
    ).eval()
    tasks = make_status_tasks(rows, tok)
    print(f"{len(rows)} unique pairs, {len(tasks)} prompts", flush=True)
    score_status_prompts(tasks, rows, model, tok, args.batch)
    torch.cuda.synchronize()
    for r in rows:
        for key in ("passage", "question", "answer"):
            del r[key]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(args.out), "wb", mtime=0) as stream:
        for r in rows:
            stream.write((json.dumps(r, allow_nan=False) + "\n").encode())
    meta = dict(
        model=name,
        revision=revision,
        gpu=torch.cuda.get_device_name(),
        dtype=str(dtype),
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        batch=args.batch,
        n_pairs=len(rows),
        n_prompts=len(tasks),
        seconds=time.monotonic() - start,
        contexts=digest(args.contexts.read_bytes()),
        answers={p.name: digest(p.read_bytes()) for p in args.answers},
        script=digest(Path(__file__).read_bytes()),
        sha256=digest(args.out.read_bytes()),
    )
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(json.dumps(meta), flush=True)


# GPU replay of the original demonstrated bar/newline ending after a fixed answer


def make_boundary_tasks(rows, tok, events):
    import runner

    tasks = []
    for i, r in enumerate(rows):
        q = r["question"].rstrip("?") + "?"
        end = f"Question: {q}\nAnswer:"
        prompt = runner.prompt(q, "bar")
        if not prompt.endswith(end):
            raise ValueError("Unexpected prompt ending")
        prompt = prompt[: -len(end)] + f"Passage: {r['passage']}\n" + end
        encoded = runner.encode_replay(tok, prompt, r["answer"])
        r.update(bar_replay=False, bar_literal=None, bar_printed=None, bar_mean_lp=None)
        if encoded is not None:
            whole, start = encoded
            tasks.append((whole + events["bar_exact"], start, len(whole), i))
    return sorted(tasks, key=lambda task: len(task[0]))


def score_boundary_batches(tasks, rows, model, tok, events, batch):
    import torch

    with torch.inference_mode():
        import runner

        for off in range(0, len(tasks), batch):
            part = tasks[off : off + batch]
            data, mask = runner.pad_right([t[0] for t in part], tok, model.device)
            h = model.base_model(input_ids=data, attention_mask=mask, use_cache=False).last_hidden_state
            places = [(b, k) for b, (s, start, _, _) in enumerate(part) for k in range(start - 1, len(s))]
            bx, px = zip(*places)
            lp = model.get_output_embeddings()(h[list(bx), list(px)]).float().log_softmax(-1)
            offset = 0
            for b, (s, start, end, i) in enumerate(part):
                n = end - start
                token_lp = lp[offset + torch.arange(n, device=model.device), data[b, start:end]]
                boundary = lp[offset + n]
                bare = boundary[events["bar_exact"]].logsumexp(0)
                split = bare + lp[offset + n + 1, events["nl_start"]].logsumexp(0)
                joined = boundary[events["bar_nl_start"]].logsumexp(0)
                full = torch.logaddexp(joined, split)
                family = boundary[events["bar_start"]].logsumexp(0)
                if full > family + 1e-5 or bare > family + 1e-5:
                    raise ValueError("Delimiter probabilities violate family nesting")
                values = torch.stack([bare, full, token_lp.mean()]).tolist()
                rows[i].update(
                    bar_replay=True, bar_literal=values[0], bar_printed=values[1], bar_mean_lp=values[2]
                )
                offset += len(s) - start + 1
            if offset != len(lp):
                raise AssertionError("Unexpected token positions")


def run_ending(a):
    import runner
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or a.batch < 1 or a.out.exists():
        raise ValueError("A GPU, positive batch size, and new output file are required.")
    start = time.monotonic()
    answers = [r for f in a.answers for r in read_rows(f)]
    if any(r["model"] != a.model for r in answers):
        raise ValueError("Inconsistent checkpoint")
    rows = prepare(read_rows(a.contexts), answers)
    name, rev = runner.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=rev, torch_dtype=dtype, device_map={"": "cuda"}
    ).eval()
    events, _ = runner.vocabulary(tok, model)
    tasks = make_boundary_tasks(rows, tok, events)
    print(f"{len(rows)} unique pairs, {len(tasks)} replayable prompts", flush=True)
    score_boundary_batches(tasks, rows, model, tok, events, a.batch)
    torch.cuda.synchronize()
    for row in rows:
        for key in ("passage", "question", "answer"):
            del row[key]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(a.out), "wb", mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
    meta = dict(
        model=name,
        revision=rev,
        gpu=torch.cuda.get_device_name(),
        dtype=str(dtype),
        batch=a.batch,
        pairs=len(rows),
        replayable=len(tasks),
        seconds=time.monotonic() - start,
        events={k: events[k] for k in ("bar_exact", "bar_start", "bar_nl_start", "nl_start")},
        contexts_sha256=digest(a.contexts.read_bytes()),
        answers={f.name: digest(f.read_bytes()) for f in a.answers},
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        script_sha256=digest(Path(__file__).read_bytes()),
        runner_sha256=digest(Path(runner.__file__).read_bytes()),
        sha256=digest(a.out.read_bytes()),
    )
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(
        json.dumps({k: meta[k] for k in ("model", "pairs", "replayable", "gpu", "seconds", "sha256")}),
        flush=True,
    )


# Replay the same bar-delimited answer without supplying a passage


def run_closed_ending(a):
    import runner
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or a.batch < 1 or a.out.exists():
        raise ValueError("A CUDA GPU, positive batch and fresh file are required")
    start = time.monotonic()
    data = [r for path in a.answers for r in read_rows(path)]
    if len({r["uid"] for r in data}) != len(data) or any(r["model"] != a.model for r in data):
        raise ValueError("Duplicate answer or mismatched checkpoint")
    name, rev = runner.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=rev, torch_dtype=dtype, device_map={"": "cuda"}
    ).eval()
    events, _ = runner.vocabulary(tok, model)
    rows, tasks = [], []
    for i, r in enumerate(data):
        rows.append(
            dict(
                uid=r["uid"],
                model=a.model,
                dataset=r["dataset"],
                question_hash=digest(r["question"].encode()),
                answer_hash=digest(r["answer"].encode()),
                bar_replay=False,
                bar_printed=None,
                bar_literal=None,
                bar_mean_lp=None,
            )
        )
        encoded = runner.encode_replay(tok, runner.prompt(r["question"], "bar"), r["answer"])
        if encoded is not None:
            whole, n = encoded
            tasks.append((whole + events["bar_exact"], n, len(whole), i))
    tasks.sort(key=lambda t: len(t[0]))
    score_boundary_batches(tasks, rows, model, tok, events, a.batch)
    torch.cuda.synchronize()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(a.out), "wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, allow_nan=False) + "\n").encode())
    meta = dict(
        model=name,
        revision=rev,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        dtype=str(dtype),
        n=len(rows),
        replayable=len(tasks),
        batch=a.batch,
        seconds=time.monotonic() - start,
        script_sha256=digest(Path(__file__).read_bytes()),
        scorer_sha256=digest(Path(sys.modules[score_boundary_batches.__module__].__file__).read_bytes()),
        runner_sha256=digest(Path(runner.__file__).read_bytes()),
        answers={f.name: digest(f.read_bytes()) for f in a.answers},
        sha256=digest(a.out.read_bytes()),
    )
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(json.dumps(meta), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    action = subparsers.add_parser(
        "status", help="Score question-only sufficiency and three evidence relations for each fixed answer."
    )
    action.add_argument("--contexts", type=Path, required=True)
    action.add_argument("--answers", type=Path, required=True, nargs="+")
    action.add_argument("--model", choices=CHECKPOINTS, required=True)
    action.add_argument("--batch", type=int, default=16)
    action.add_argument("--out", type=Path, required=True)

    action = subparsers.add_parser(
        "ending", help="GPU replay of the original demonstrated bar/newline ending after a fixed answer."
    )
    action.add_argument("--model", choices=("qwen", "llama"), required=True)
    action.add_argument("--contexts", type=Path, required=True)
    action.add_argument("--answers", type=Path, nargs="+", required=True)
    action.add_argument("--out", type=Path, required=True)
    action.add_argument("--batch", type=int, default=12)

    action = subparsers.add_parser(
        "closed-ending", help="Replay the same bar-delimited answer without supplying a passage."
    )
    action.add_argument("--model", choices=("qwen", "llama"), required=True)
    action.add_argument("--answers", type=Path, nargs="+", required=True)
    action.add_argument("--batch", type=int, default=12)
    action.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "status":
        run_status(args)
    elif args.command == "ending":
        run_ending(args)
    elif args.command == "closed-ending":
        run_closed_ending(args)


if __name__ == "__main__":
    main()
