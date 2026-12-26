"""Resumable direct and resolved generation, prompt probes and policy controls."""
from collections import Counter
from pathlib import Path
import argparse
import json
import os
import sys
import time
import numpy as np
import torch

from queues import ROOT, requests
from dialogues import canonical, digest, neutral, policy_choice
from reader import Reader, PINS, fingerprint, seconds, save_vectors

VERSION = "greedy-1"


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
    temp.replace(path)


def annotate(reader, jobs):
    for j in jobs:
        j["tokens"] = reader.encode(j["messages"])
    # Prompts of different experimental roles never set each other's padding.
    jobs.sort(key=lambda j: (j["level"], len(j["tokens"]), j["pid"]))


def batches(jobs, batch, budget=24000):
    level = None
    buf = []
    for job in jobs:
        if buf and (len(buf) >= batch or level != job["level"]
                    or (len(buf) + 1) * len(job["tokens"]) > budget):
            yield buf
            buf = []
        level = job["level"]
        buf.append(job)
    if buf:
        yield buf


def validate(reader, prompts):
    print("Checking native and hook layer indices", flush=True)
    checks = reader.check_hidden([prompts[0], prompts[-1]])
    h1, v1 = reader.greedy(prompts[:4], [16], limit=32)
    h2, v2 = reader.greedy(prompts[:4], [16], limit=32)
    checks.update(repeat_text=sum(x["tokens"] == y["tokens"] for x, y in zip(h1, h2)),
                  repeat_n=len(h1), same_hidden=torch.equal(v1[16], v2[16]))
    if checks["repeat_text"] != len(h1) or not checks["same_hidden"]:
        raise ValueError(f"Identical inputs did not reproduce {checks}")
    # Independently compare against the model library, with sampling disabled.
    ids, mask, _ = reader.padded(prompts[:4])
    with torch.inference_mode():
        seq = reader.net.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                  max_new_tokens=32, pad_token_id=reader.pad, use_cache=True,
                                  eos_token_id=sorted(reader.ends), top_p=1., temperature=1., top_k=0)
    completions = []
    for row in seq[:, ids.shape[1]:].tolist():
        i = next((i for i, t in enumerate(row) if t in reader.ends), len(row))
        completions.append(row[:i])
    checks["library_tokens_same"] = sum(ids == x["tokens"] for ids, x in zip(completions, h1))
    if checks["library_tokens_same"] != len(h1):
        print("Native decoding requires review", checks, flush=True)
    print("Preflight", checks, flush=True)
    return checks


def process(reader, rows, kind, test):
    prompts = [j["tokens"] for j in rows]
    indices = reader.layers if kind == "direct" else [16] if kind == "single" else []
    start = seconds()
    answers, vectors = reader.greedy(prompts, indices)
    greedy_time = seconds() - start
    extra = {}
    policy_tokens = 0
    if kind == "direct":
        for key in ("forward", "reverse"):
            options = [reader.encode(policy_choice(j["messages"], key == "reverse")) for j in rows]
            policy_tokens += sum(map(len, options))
            scores, _ = reader.choices(options)
            extra[key] = scores
        # Keep the unconstrained answer text, including compound questions.
        unforced = [reader.encode(neutral(j["messages"])) for j in rows]
        policy_tokens += sum(map(len, unforced))
        free, _ = reader.greedy(unforced, limit=32)
        for i, item in enumerate(answers):
            item["choice_logits"] = [extra[tag][i].tolist() for tag in ("forward", "reverse")]
            item["unconstrained"] = free[i]
            item["policy_tokens"] = sum(len(reader.encode(policy_choice(rows[i]["messages"], r)))
                                        for r in (False, True)) + len(unforced[i])
    seconds_total = seconds() - start
    for item, row in zip(answers, rows):
        item.update(pid=row["pid"], level=kind, prompt_tokens=len(row["tokens"]),
                    tokens_sha256=fingerprint(row["tokens"]))
    cost = {
        "count": len(rows), "type": kind, "greedy_seconds": greedy_time,
        "seconds": seconds_total, "prefill": sum(map(len, prompts)),
        "completion": sum(a["n"] + int(not a["capped"]) for a in answers),
        "capped": sum(a["capped"] for a in answers),
        "empty": sum(a["n"] == 0 for a in answers), "policy_prefill": policy_tokens,
        "policy_completion": sum(a.get("unconstrained", {}).get("n", 0) for a in answers),
        "max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    return answers, save_vectors(vectors), cost


def run(member, name="pilot", batch=96, pilot_check=False):
    start = time.monotonic()
    path = ROOT / "runs" / name / member
    folder = path / "greedy"
    folder.mkdir(exist_ok=True, parents=True)
    if name.startswith("omit_"):
        import omission
        jobs, info = omission.requests(ROOT / "build" / "omission", name)
    else:
        jobs, info = requests(ROOT / "build", name)
    settings = dict(reader=member, pin=PINS[member], version=VERSION, queue=info,
                    batch_size=batch, limit=32, dtype="bfloat16", attention="sdpa")
    if (path / "config.json").exists() and json.loads((path / "config.json").read_text()) != settings:
        raise RuntimeError("Changed settings. Use a separate run directory.")
    write_json(path / "config.json", settings)
    reader = Reader(member)
    annotate(reader, jobs)
    parts = list(batches(jobs, batch))
    print("jobs", len(jobs), "shards", len(parts), "max prompt", max(len(j["tokens"]) for j in jobs),
          "setup seconds", round(seconds() - start, 2), flush=True)
    if pilot_check:
        test = validate(reader, [j["tokens"] for j in jobs])
        write_json(path / "validation.json", test)
    torch.cuda.reset_peak_memory_stats()
    costs = []
    for i, rows in enumerate(parts):
        kind = rows[0]["level"]
        namebase = folder / f"part-{i:05d}"
        data, arrays = namebase.with_suffix(".json"), namebase.with_suffix(".npz")
        tag = digest([r["pid"] for r in rows])
        if data.exists() and (kind == "greedy" or arrays.exists()):
            record = json.loads(data.read_text())
            if record["tag"] != tag or [a["pid"] for a in record["answers"]] != [r["pid"] for r in rows]:
                raise RuntimeError(f"Shard mismatch: {data}")
            costs.append(record["cost"])
            continue
        answers, vectors, cost = process(reader, rows, kind, pilot_check)
        if vectors:
            tmp = arrays.with_suffix(".tmp.npz")
            np.savez(tmp, pids=np.asarray([j["pid"] for j in rows], dtype="S64"), **vectors)
            tmp.replace(arrays)
        write_json(data, dict(tag=tag, cost=cost, answers=answers))
        costs.append(cost)
        if i < 3 or (i+1) % 10 == 0 or i+1 == len(parts):
            print(member, f"{i+1}/{len(parts)}", kind, "rows", sum(c["count"] for c in costs),
                  "spent", round(sum(c["seconds"] for c in costs), 1), "s",
                  "peak", round(cost["max_allocated_gib"], 1), "GiB", flush=True)
    summary = {k: sum(c[k] for c in costs) for k in costs[0] if k not in {"type", "max_allocated_gib"}}
    summary.update(max_allocated_gib=max(c["max_allocated_gib"] for c in costs),
                   prompts_by_level=dict(Counter(j["level"] for j in jobs)), shards=len(parts))
    write_json(path / "greedy_summary.json", summary)
    print("COMPLETE", member, name, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reader", choices=PINS, required=True)
    p.add_argument("--queue", default="pilot")
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    run(args.reader, args.queue, args.batch, args.validate)
