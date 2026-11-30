"""Generate ProbeDrift or replication answers and cache their activations or AlignScores."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import re
import string

import numpy as np


BASE_MODEL = "unsloth/Meta-Llama-3.1-8B"
LONG_SOURCES = {"pubmed_qa", "med_quad", "xsum", "cnn_dailymail", "samsum"}
DEMONSTRATIONS = (
    "Question: What is the capital of the Indian state of Tamil Nadu?\nAnswer: chennai\n"
    "Question: Who rules Narnia following the reign of High King Peter in the Chronicles of Narnia series by C.S. Lewis?\nAnswer: prince caspian\n"
    "Question: Which motor manufacturer builds the 'Movano' range of vans and mini-buses?\nAnswer: vauxhall\n"
    "Question: In which BBC magazine style TV programme do John Craven, Julia Bradbury and Matt Baker take part?\nAnswer: countryfile\n"
    "Question: Search for Extra-Terrestrial Intelligence (SETI) is the collective name for a number of activities to search for extra-terrestrial life using scientific methods to search for what, specifically?\nAnswer: electromagnetic transmissions\n"
)


def normalize(text):
    text = text.lower().strip().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def grade_answer(answer, references):
    """Original archive label: alias containment or token F1 of at least one half."""
    answer = normalize(answer)
    tokens = answer.split()
    best = 0.0
    for reference in references if isinstance(references, list) else [references]:
        reference = normalize(str(reference))
        if reference and (reference == answer or re.search(r"\b" + re.escape(reference) + r"\b", answer)):
            return 1, 1.0
        ref_tokens = reference.split()
        overlap = sum((Counter(tokens) & Counter(ref_tokens)).values())
        if overlap:
            precision, recall = overlap / len(tokens), overlap / len(ref_tokens)
            best = max(best, 2 * precision * recall / (precision + recall))
    return int(best >= 0.5), best


def prompt_id(text):
    return hashlib.md5(text.encode()).hexdigest()[:16]


def archive_prompts(args):
    from probe_drift import get_datasets

    prompts, membership = {}, {}
    for dataset in args.datasets.split(","):
        for setting in args.settings.split(","):
            train, evaluation = get_datasets(eval_dataset=dataset, ood_setting=setting, instruct=False)
            for split, records in (("train", train), ("eval", evaluation)):
                indices = []
                for i, (text, gold, source) in enumerate(zip(records.x, records.y, records.source_ids)):
                    if args.limit > 0 and i >= args.limit:
                        break
                    key = prompt_id(text)
                    prompts.setdefault(key, dict(id=key, text=text, gold=gold, source=source))
                    indices.append(key)
                membership[f"{dataset}|{setting}|{split}"] = indices
    order = sorted(prompts)
    (args.out / "membership.json").write_text(json.dumps(dict(order=order, membership=membership)))
    return [prompts[key] for key in order]


def replication_prompts(args):
    from datasets import load_dataset

    prompts = []
    for source, dataset, split in (
        ("nq_open", "google-research-datasets/nq_open", "validation"),
        ("popqa", "akariasai/PopQA", "test"),
        ("web_questions", "stanfordnlp/web_questions", "test"),
    ):
        records = load_dataset(dataset, split=split)
        order = list(range(len(records)))
        random.Random(0).shuffle(order)
        for index in order[: args.n]:
            item = records[index]
            question = item["question"].strip()
            if source == "nq_open":
                question = question.rstrip("?") + "?"
                gold = list(item["answer"])
            elif source == "popqa":
                gold = json.loads(item["possible_answers"])
            else:
                gold = list(item["answers"])
            text = DEMONSTRATIONS + f"Question: {question}\nAnswer: "
            prompts.append(dict(id=prompt_id(text), text=text, gold=gold, source=source, q=question))
    return prompts


def batches(prompts, args):
    batch = []
    for prompt in sorted(prompts, key=lambda p: (p["source"] in LONG_SOURCES, len(p["text"]))):
        long_answer = prompt["source"] in LONG_SOURCES
        if batch and (
            len(batch) == args.batch
            or (batch[0]["source"] in LONG_SOURCES) != long_answer
            or (args.command == "cache" and len(prompt["text"]) * (len(batch) + 1) > args.char_budget)
        ):
            yield batch
            batch = []
        batch.append(prompt)
    if batch:
        yield batch


def generate_batch(model, tokenizer, texts, max_new, layers):
    import torch

    encoded = tokenizer([text.rstrip(" ") for text in texts], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        sequences = model.generate(
            **encoded,
            max_new_tokens=max_new,
            do_sample=False,
            stop_strings=["\n"],
            tokenizer=tokenizer,
            pad_token_id=tokenizer.pad_token_id,
        )
        prefix = encoded.input_ids.shape[1]
        continuation = sequences[:, prefix:]
        lengths, answers = [], []
        for row in continuation:
            ids = row.tolist()
            end = len(ids)
            for i, token in enumerate(ids):
                if token in (tokenizer.eos_token_id, tokenizer.pad_token_id) or "\n" in tokenizer.decode(
                    ids[: i + 1]
                ).lstrip("\n"):
                    end = i
                    break
            lengths.append(max(end, 1))
            answers.append(tokenizer.decode(ids[:end], skip_special_tokens=True).strip())

        activations = {}

        def capture(layer):
            def record(module, inputs, output):
                activations[layer] = output[0] if isinstance(output, tuple) else output

            return record

        with ExitStack() as hooks:
            for layer in layers:
                hooks.enter_context(model.model.layers[layer].register_forward_hook(capture(layer)))
            mask = torch.cat([encoded.attention_mask, torch.ones_like(continuation)], 1)
            model.model(input_ids=sequences, attention_mask=mask, use_cache=False)
        arrays = {}
        for layer, hidden in activations.items():
            arrays[f"L{layer}_last"] = hidden[:, prefix - 1].float().cpu().numpy().astype(np.float16)
            means = [hidden[i, prefix : prefix + n].float().mean(0).cpu().numpy() for i, n in enumerate(lengths)]
            arrays[f"L{layer}_mean"] = np.stack(means).astype(np.float16)
    return answers, arrays


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.command == "cache"
    prompts = archive_prompts(args) if archive else replication_prompts(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    layers = [int(layer) for layer in args.layers.split(",")]
    shard_size = args.shard if archive else max(1, len(prompts))
    for start in range(0, len(prompts), shard_size):
        directory = args.out / f"shard_{start:06d}" if archive else args.out
        if archive and (directory / "done").exists():
            continue
        directory.mkdir(exist_ok=True)
        rows, arrays = [], {}
        for batch in batches(prompts[start : start + shard_size], args):
            cap = args.max_new_long if archive and batch[0]["source"] in LONG_SOURCES else args.max_new
            predictions, activations = generate_batch(model, tokenizer, [p["text"] for p in batch], cap, layers)
            for item, pred in zip(batch, predictions):
                correct, f1 = grade_answer(pred, item["gold"])
                row = dict(id=item["id"], source=item["source"])
                if "q" in item:
                    row["q"] = item["q"]
                row.update(pred=pred, gold=item["gold"], correct=correct, f1=f1)
                rows.append(row)
            for name, values in activations.items():
                arrays.setdefault(name, []).append(values)
        with (directory / "rows.jsonl").open("w") as output:
            output.writelines(json.dumps(row) + "\n" for row in rows)
        for name, parts in arrays.items():
            np.save(directory / name, np.concatenate(parts))
        (directory / "done").write_text("ok")
        message = f"{directory}: {len(rows)} rows"
        print(message, flush=True)
        if archive:
            with (args.out / "log.txt").open("a") as log:
                print(message, file=log)


def align_scores(rows, scorer, max_aliases, chunk):
    def safe(text):
        return text if any(char.isalnum() for char in text) else "none"

    pairs = []
    for i, row in enumerate(rows):
        aliases = row["gold"] if isinstance(row["gold"], list) else [row["gold"]]
        pairs.extend((i, safe(str(alias)), safe(row["pred"])) for alias in aliases[:max_aliases])
    best = [0.0] * len(rows)
    for start in range(0, len(pairs), chunk):
        indices, contexts, claims = zip(*pairs[start : start + chunk])
        try:
            scores = scorer.score(contexts=list(contexts), claims=list(claims))
        except Exception as exc:
            print(f"Scoring individually after failed batch: {exc!r}", flush=True)
            scores = []
            for context, claim in zip(contexts, claims):
                try:
                    scores.append(scorer.score(contexts=[context], claims=[claim])[0])
                except Exception:
                    scores.append(0.0)
        for i, value in zip(indices, scores):
            best[i] = max(best[i], float(value))
    return best


def align(args):
    import nltk

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    from alignscore import AlignScore

    cache = args.command == "align-cache"
    inputs = sorted(args.run.glob("shard_*/rows.jsonl")) if cache else [args.run / "rows.jsonl"]
    destination = args.run / "align.jsonl"
    done = set()
    if cache and destination.exists():
        with destination.open() as stream:
            done = {json.loads(line)["id"] for line in stream}
    rows = []
    for path in inputs:
        with path.open() as stream:
            rows.extend(row for row in map(json.loads, stream) if row["id"] not in done)
    scorer = AlignScore(
        model="roberta-large",
        batch_size=64,
        device="cuda:0",
        ckpt_path=str(args.checkpoint),
        evaluation_mode="nli_sp",
        verbose=False,
    )
    scores = align_scores(rows, scorer, args.max_aliases, 2048 if cache else 1024)
    with destination.open("a" if cache else "w") as stream:
        for row, score in zip(rows, scores):
            stream.write(json.dumps(dict(id=row["id"], align=score)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache", help="generate the sharded ProbeDrift cache")
    replication = commands.add_parser(
        "replicate", help="generate the external NQ-Open, PopQA and WebQuestions panel"
    )
    for p in (cache, replication):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--max_new", type=int, default=24)
        p.set_defaults(run_command=generate)
    cache.add_argument("--model", required=True)
    cache.add_argument("--layers", default="8,12,16,20,24,28")
    cache.add_argument("--batch", type=int, default=16)
    cache.add_argument("--datasets", default="sciq,trivia_qa,qa")
    cache.add_argument("--settings", default="ID,OOD_ONE_DATASET_SAME_TASK")
    cache.add_argument("--limit", type=int, default=-1)
    cache.add_argument("--shard", type=int, default=512)
    cache.add_argument("--max_new_long", type=int, default=128)
    cache.add_argument("--char_budget", type=int, default=60000)
    replication.add_argument("--model", default=BASE_MODEL)
    replication.add_argument("--layers", default="16,24")
    replication.add_argument("--batch", type=int, default=32)
    replication.add_argument("--n", type=int, default=1000)
    for command in ("align-cache", "align-replication"):
        p = commands.add_parser(
            command,
            help=f"label {'the ProbeDrift cache' if command == 'align-cache' else 'the replication'} with AlignScore",
        )
        p.add_argument("--run", required=command == "align-cache", default=Path("/content/rep"), type=Path)
        p.add_argument("--max_aliases", type=int, default=5)
        p.add_argument("--checkpoint", type=Path, default=Path("/content/ckpt/AlignScore-large.ckpt"))
        p.set_defaults(run_command=align)
    args = parser.parse_args()
    args.run_command(args)


if __name__ == "__main__":
    main()
