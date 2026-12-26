"""Draw shared clarifications, user simulations, and both readers' answers.

The input file for the generated condition contains only public chats. The
supplied-alternative file is not opened by proposal or user simulation code.
Each draw is saved with raw text, token IDs, stop reason, and its occurrence
index in a list. All seed, model and cost metadata live alongside the draws.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import re
import sys
import time
import numpy as np
import torch

import panels
from queues import ROOT
from dialogues import digest, neutral, turn
import clarification as prompts
from sampling import generate, clean, write_record, seconds, check_scoring
from reader import Reader
sys.path.insert(0, str(ROOT / "analysis"))
import sea

GENERATOR = "qwen"


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def run_path(panel, seed):
    return ROOT / "runs" / "methods" / panel / str(seed)


def valid_line(sample, fallback):
    """Record unusable proposals. Never replace them with a reference answer."""
    text = clean(sample["text"])
    if not text or re.search(r"<\|[^<>\r\n]+\|>", text):
        return fallback, True
    return text, False


def cost_sum(records):
    if not records:
        return {}
    result = {k: sum(x[k] for x in records) for k in records[0] if k != "max_memory_gib"}
    result["max_memory_gib"] = max(r["max_memory_gib"] for r in records)
    return result


def intent_projection(visible):
    # The proposal prompt contains the record labels but never the answer column.
    owner, representative = {}, {}
    for pid, messages in visible.items():
        key = digest(prompts.clarify(messages))
        owner[pid] = key
        representative.setdefault(key, messages)
    return owner, representative


def recover_groups(reader, cases, replies, group_text):
    """If a greedy response has invalid labels, predict constrained digits."""
    accepted, prefixes = {}, {}
    for k, group in group_text.items():
        labels = prompts.checked_groups(group[0]["text"], replies[k])
        if labels is None:
            prefixes[k] = []
        else:
            accepted[k] = labels
    need = len(prefixes)
    start = seconds()
    count = tokens = 0
    for step in range(5):
        pending = defaultdict(list)
        for k, partial in prefixes.items():
            history, digits = prompts.group_step(cases[k], replies[k], partial)
            if len(digits) == 1:
                partial.append(int(digits))
            else:
                pending[digits].append((k, reader.encode(history)))
        for digits, batch in pending.items():
            for i in range(0, len(batch), 48):
                part = batch[i:i+48]
                logits, _ = reader.choices([ids for _, ids in part], letters=digits)
                count += len(part)
                for (key, ids), j in zip(part, logits.argmax(axis=1)):
                    tokens += len(ids)
                    prefixes[key].append(int(digits[j]))
    labels = {**accepted, **prefixes}
    if not all(len(codes) == 5 for codes in labels.values()):
        raise ValueError("Unlabeled partial clarification")
    return labels, set(prefixes), dict(recovered=need, prompts=count, prefill=tokens,
                                       seconds=seconds()-start)


def propose(reader, contexts, folder, seed):
    """One common set of five sampled interpretations, before answer access."""
    if reader.member != GENERATOR:
        raise ValueError("Only the pinned generator may supply possible readings")
    calls = {k: (prompts.clarify(m), 5) for k, m in contexts.items()}
    samples, draw_cost = generate(reader, calls, folder, seed, "interpretations",
                                  temperature=1., limit=40)
    readings, invalid = {}, {}
    for k, values in samples.items():
        pairs = [valid_line(v, contexts[k][-1]["content"]) for v in values]
        readings[k] = [text for text, _ in pairs]
        invalid[k] = [flag for _, flag in pairs]
    jobs = {k: (prompts.group(m, readings[k]), 1) for k, m in contexts.items()}
    group_text, group_cost = generate(reader, jobs, folder, seed, "intent_labels",
                                      temperature=0., limit=18)
    groups, recovered, fallback_cost = recover_groups(reader, contexts, readings, group_text)
    record = {k: dict(intents=readings[k], invalid=invalid[k], partition=groups[k],
                      group_text=group_text[k][0]["text"], recovered=k in recovered,
                      co_sement=sea.co_sement(groups[k])) for k in contexts}
    write_record(folder / "shared.json", record)
    return record, {"interpretations": cost_sum(draw_cost), "intent_labels": cost_sum(group_cost),
                    "constrained_recovery": fallback_cost}


def simulate(reader, contexts, folder, seed):
    """INTENT-SIM uses one question, ten stochastic replies and graph clustering."""
    common = folder.parent.parent / ("common-" + reader.member)
    calls = {k: (prompts.ask(m), 1) for k, m in contexts.items()}
    questions, cost_q = generate(reader, calls, common, 0, "questions", temperature=0., limit=32)
    questions = {k: valid_line(v[0], "Could you clarify your request?") for k,v in questions.items()}
    requests = {k: (prompts.simulate(m, questions[k][0]), 10) for k, m in contexts.items()}
    responses, cost_r = generate(reader, requests, folder, seed, "simulated_replies",
                                 temperature=.5, limit=32)
    resolved = {}
    for k, replies in responses.items():
        answers = [valid_line(v, "[empty response]") for v in replies]
        resolved[k] = dict(question=questions[k][0], invalid_question=questions[k][1],
                           replies=[s for s,_ in answers], invalid_replies=[v for _,v in answers])
    write_record(folder / "simulations.json", resolved)
    return {"questions_once": cost_sum(cost_q), "simulated_replies": cost_sum(cost_r)}


def conditional_calls(visible, supplied, shared, owner):
    """Use the supplied two and generated five in separate conditions.

    Repeated *occurrences* of a reading receive independent groups of ten.
    Across identical visible calls we use common random numbers. This includes
    an exactly identical conditional chat found in both access conditions.
    """
    index, messages = {}, {}
    for pid, msg in visible.items():
        proposed = [prompts.resolve(msg, s) for s in shared[owner[pid]]["intents"]]
        index[pid] = {"intent_id": owner[pid]}
        for label, contexts in [("given", supplied[pid]), ("generated", proposed)]:
            occurrences = Counter()
            keys = []
            for context in contexts:
                key = digest(context)
                occurrence = occurrences[key]
                occurrences[key] += 1
                call = f"{key}.{occurrence}"
                messages.setdefault(call, context)
                keys.append(call)
            index[pid][label] = keys
    return index, messages


def answer_draws(reader, folder, seed, visible, index, messages):
    base = {k: (v, 10) for k,v in visible.items()}
    unforced = {k: (neutral(v), 10) for k,v in visible.items()}
    branches = {k: (v, 10) for k,v in messages.items()}
    costs = {}
    for name, jobs, temperature in [
        ("direct", base, 1.), ("conditional", branches, 1.),
        ("hou", branches, .5), ("unconstrained", unforced, 1.)]:
        _, cost = generate(reader, jobs, folder, seed, name,
                           temperature=temperature, limit=32)
        costs[name] = cost_sum(cost)
    write_record(folder / "index.json", index)
    return costs


def drawn(folder, purpose):
    store = {}
    for part in sorted((folder / purpose).glob("batch-*.json")):
        rows = read_json(part)["data"]
        if set(store).intersection(rows):
            raise ValueError("Repeated draw group")
        store.update({k: [clean(r["text"]) for r in v] for k,v in rows.items()})
    if not store:
        raise FileNotFoundError(f"No samples in {folder}/{purpose}")
    return store


def draw_stage(reader, panel, seed):
    folder = run_path(panel, seed) / reader.member
    visible = panels.inputs(panel)
    owner, contexts = intent_projection(visible)
    costs = {}
    if reader.member == GENERATOR:
        shared, expense = propose(reader, contexts, folder, seed)
        costs.update(expense)
    else:
        shared = read_json(folder.parent / GENERATOR / "shared.json")
    if set(shared) != set(contexts):
        raise ValueError("Unexpected intent-generator coverage")
    costs.update(simulate(reader, contexts, folder, seed))
    # From this point, given alternatives are explicitly permitted for the
    # comparator. No reference answer or realized user choice is read.
    supplied = panels.inputs(panel, supplied=True)
    index, jobs = conditional_calls(visible, supplied, shared, owner)
    costs.update(answer_draws(reader, folder, seed, visible, index, jobs))
    write_record(folder / "costs.json", costs)
    print("Draws complete", panel, reader.member, seed, len(index), "direct,",
          len(jobs), "distinct conditional calls", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=("llama","qwen"))
    p.add_argument("panel")
    p.add_argument("--seeds", type=int, nargs="+", default=list(panels.SEEDS))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--score", action="store_true", help="Score both pools once both readers have sampled")
    args = p.parse_args()
    reader = Reader(args.reader)
    if args.verify:
        visible = panels.inputs(args.panel)
        probes = [reader.encode(m) for m in list(visible.values())[:2]]
        likelihood_check = check_scoring(reader, probes)
        print("Score check, max absolute delta per token",
              max(x["abs_per_token"] for x in likelihood_check), flush=True)
        write_record(ROOT / "runs/methods" / args.panel / f"check-{args.reader}.json", likelihood_check)
    for seed in args.seeds:
        draw_stage(reader, args.panel, seed)
    if args.score:
        from cross import score_stage
        for seed in args.seeds:
            score_stage(reader, args.panel, seed)


if __name__ == "__main__":
    main()
