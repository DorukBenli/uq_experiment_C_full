"""Teacher-force a union of strings. Score all cells of both SEA tables.

No answer key is opened. Pool source order is Llama then Qwen, clarification
order, then draw index. A repeated conditioning prompt is scored once for
the union of all its requested strings, even across the two access modes.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import sys
import numpy as np
import torch

import panels
from queues import ROOT
from dialogues import digest, turn, HIDDEN
from sampling import score, write_record, seconds, clean
from reader import Reader
from draw import (intent_projection, read_json, run_path, drawn, GENERATOR, cost_sum,
                  conditional_calls)
import clarification
import sea

MEMBERS = ("llama", "qwen")
MODES = ("given", "generated")


def pool(groups):
    """Index each unique cleaned string while preserving the original draw tensor."""
    lookup = {}
    draws = np.empty((len(groups),len(groups[0]),len(groups[0][0])), dtype=int)
    for i, member in enumerate(groups):
        if len(member) != draws.shape[1]:
            raise ValueError("Missing clarifications")
        for j, values in enumerate(member):
            if len(values) != draws.shape[2]:
                raise ValueError("Missing answers")
            for k, s in enumerate(values):
                draws[i,j,k] = lookup.setdefault(clean(s), len(lookup))
    return list(lookup), draws


def assemble(index, messages, replies):
    # Repeated prompt occurrences share one deterministic likelihood computation
    # but retain separate draws. A model never sees the source model of a string.
    jobs, libraries, count = {}, {}, 0
    for pid, item in index.items():
        libraries[pid] = {}
        for mode in MODES:
            calls = item[mode]
            sampled = [[replies[m][k] for k in calls] for m in MEMBERS]
            strings, draws = pool(sampled)
            if draws.shape != (2, 2 if mode == "given" else 5, 10):
                raise ValueError("Incorrect ensemble or draw count")
            contexts = []
            for call in calls:
                mid = call.split(".")[0]
                contexts.append(mid)
                if mid not in jobs:
                    jobs[mid] = (messages[call], {})
                jobs[mid][1].update(dict.fromkeys(strings))
            count += len(calls) * len(strings)
            libraries[pid][mode] = dict(pool=strings, draws=draws.tolist(), context=contexts)
    requests = {k:(msg, list(v)) for k,(msg,v) in jobs.items()}
    return requests, libraries, count


def public_menu(chat):
    """The old value menu is comparable only on complete four-row year tables."""
    if len(chat) < 4 or chat[-2]["content"] != "Which year does your question refer to?":
        return None
    if clarification.TABLE not in chat[-3]["content"]:
        return None
    rows = chat[-3]["content"].split(clarification.TABLE, 1)[1].splitlines()
    values = sorted({line.partition(" | ")[2] for line in rows})
    if len(rows) != 4 or HIDDEN in values or len(values) != 2:
        return None
    return values


def menu_chat(chat, values):
    system = turn("system", "Use the supplied records to answer the question for the year requested. "
                   "Return only the correct option letter, A or B.")
    tail = f"\n\nA. {values[0]}\nB. {values[1]}\nReply with only A or B."
    return [system] + chat[1:-1] + [turn("user", chat[-1]["content"] + tail)]


@torch.inference_mode()
def divergence(reader, supplied, visible, folder):
    """Report next-token JS for all supplied conditions and the menu JS separately."""
    path = folder / "divergence.json"
    if path.exists():
        result = read_json(path)
        if set(result["data"]) != set(visible):
            raise ValueError("Inconsistent divergence coverage")
        return result
    start = seconds()
    data, calls, letters = {}, {}, {}
    keys = list(supplied)
    prompt_tokens = count = 0
    for i in range(0, len(keys), 40):
        batch = keys[i:i+40]
        prompts = [reader.encode(c) for k in batch for c in supplied[k]]
        logits, *_ = reader.prefill(prompts, kv=False)
        # Natural logs and uniform branch weights.
        logs = logits.log_softmax(-1).view(len(batch), 2, -1)
        logmean = torch.logsumexp(logs, dim=1) - np.log(2.)
        disagreement = (logs.exp() * (logs - logmean[:,None,:])).sum(-1).mean(1)
        for k, js in zip(batch, disagreement.tolist()):
            values = public_menu(visible[k])
            data[k] = dict(first_token_js=js, menu_js=None)
            if values is not None:
                for side, branch in enumerate(supplied[k]):
                    for reverse in (False, True):
                        opt = values[::-1] if reverse else values
                        calls[k,side,reverse] = reader.encode(menu_chat(branch,opt))
        prompt_tokens += sum(map(len, prompts))
        count += len(prompts)
    pending = list(calls)
    for i in range(0, len(calls), 80):
        batch = pending[i:i+80]
        prompts = [calls[t] for t in batch]
        x, _ = reader.choices(prompts)
        letters.update({tag:v.tolist() for tag,v in zip(batch,x)})
        prompt_tokens += sum(map(len, prompts))
        count += len(prompts)
    for k in keys:
        if (k,0,False) in calls:
            rows = [[letters[k,j,False],letters[k,j,True]] for j in (0,1)]
            distributions = [sea.menu_probabilities(*z) for z in rows]
            data[k].update(menu_js=sea.branch_js(*distributions), menu_logits=rows)
    info = dict(data=data, cost=dict(seconds=seconds()-start, prompts=count, prefill=prompt_tokens,
                                      menu_calls=len(calls)))
    write_record(path, info)
    return info


def score_stage(reader, panel, seed):
    root = run_path(panel, seed)
    predictions = {m: drawn(root / m, "conditional") for m in MEMBERS}
    visible = panels.inputs(panel)
    supplied = panels.inputs(panel, supplied=True)
    owner, _ = intent_projection(visible)
    shared = read_json(root / GENERATOR / "shared.json")
    index, contexts = conditional_calls(visible, supplied, shared, owner)
    for member in MEMBERS:
        check = read_json(root / member / "index.json")
        if check != index or set(predictions[member]) != set(contexts):
            raise ValueError(f"Conditional requests differ for {member}")
    requests, libraries, dense_cells = assemble(index, contexts, predictions)
    ref = root / "pools.json"
    if ref.exists() and read_json(ref) != libraries:
        raise ValueError("Changed sampling pool")
    if not ref.exists():
        write_record(ref, libraries)
    output = root / reader.member
    values, costs = score(reader, requests, output)
    totals = cost_sum(costs)
    totals.update(dense_cells=dense_cells, unique_contexts=len(requests))
    write_record(output / "scores.json", values)
    write_record(output / "cross_cost.json", totals)
    divergence(reader, supplied, visible, root.parent / ("common-" + reader.member))
    print("Scored", reader.member, seed, totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reader", choices=MEMBERS)
    parser.add_argument("panel")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(panels.SEEDS))
    args = parser.parse_args()
    reader = Reader(args.reader)
    for seed in args.seeds:
        score_stage(reader, args.panel, seed)
