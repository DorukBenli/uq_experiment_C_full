"""Sampling and exhaustive teacher forcing for frozen readers.

All requests specify input token IDs. Hash-sorted batches have stable seeds.
We share the prefix computation of identical continuations but give every
draw its own randomness. A generated answer's likelihood is always recomputed
with the scoring reader's tokenizer under every clarification.
"""
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from reader import seconds
from queues import digest


def stable_seed(seed, purpose, member, request_ids):
    return int(digest([int(seed), purpose, member, request_ids])[:15], 16)


def clean(text):
    return text.strip()


def indexed_cache(cache, parents):
    """Select or replicate parents while expanding a prefix tree."""
    cache.batch_select_indices(parents)


@torch.inference_mode()
def sample(reader, prompts, repeats, temperature, seed, *, limit=32):
    """Return [context][draw] with token IDs and stopping evidence.

    Each draw's inverse CDF is independent even where prefixes are reused.
    The same seed and batch layout are needed for bitwise replication.
    """
    if temperature <= 0 or limit < 1:
        raise ValueError("Temperature and limit must be positive")
    if isinstance(repeats, int):
        repeats = [repeats] * len(prompts)
    if len(repeats) != len(prompts) or min(repeats) < 1:
        raise ValueError("Positive repeat count required for each prompt")
    device = reader.device
    g = torch.Generator(device=device).manual_seed(seed)
    logits, _, mask, pos, cache = reader.prefill(prompts)
    paths = [i for i, n in enumerate(repeats) for _ in range(n)]
    active = list(range(len(paths)))
    ids = [[] for _ in paths]
    stop = [-1] * len(paths)
    prefix_count = 0
    for step in range(limit):
        # At step zero, ten draws need one set of logits, not ten prefills.
        prefix_count += len(logits)
        if step == 0 and min(repeats) == max(repeats):
            tokens = torch.multinomial((logits / temperature).softmax(-1), repeats[0],
                                       replacement=True, generator=g).reshape(-1).tolist()
        else:
            index = torch.tensor(paths, device=device)
            dist = (logits / temperature).softmax(-1)
            tokens = torch.multinomial(dist.index_select(0, index), 1, replacement=True,
                                       generator=g).reshape(-1).tolist()
            del dist
        children, new_active, new_paths = {}, [], []
        for draw_id, parent, token in zip(active, paths, tokens, strict=True):
            if token in reader.ends:
                stop[draw_id] = token
                continue
            ids[draw_id].append(token)
            key = (parent, token)
            new_paths.append(children.setdefault(key, len(children)))
            new_active.append(draw_id)
        if not children or step + 1 == limit:
            break
        active, paths = new_active, new_paths
        prev, next_token = zip(*children)
        index = torch.tensor(prev, device=device)
        # Avoid copying all attention keys when there is exactly one child
        # of every live parent. Clones share computations, never random draws.
        if len(prev) != len(logits) or any(i != p for i, p in enumerate(prev)):
            indexed_cache(cache, index)
            mask = mask.index_select(0, index)
            pos = pos.index_select(0, index)
        del logits
        logits, mask, pos = reader.advance(torch.tensor(next_token, device=device), mask, pos, cache)

    texts = reader.tok.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    outputs, start = [], 0
    for n in repeats:
        group = []
        for i in range(start, start + n):
            group.append(dict(text=texts[i], tokens=ids[i], eos=stop[i], capped=stop[i] < 0))
        outputs.append(group)
        start += n
    return outputs, prefix_count


def answer_tokens(reader, text):
    """Tokenize the standalone decoded answer consistently across members.

    The empty cleaned answer denotes an immediate end-of-turn event. Represent
    it with the member's native EOS, rather than giving the empty string mass 1.
    Count these explicit empty-answer events in the methodology diagnostics.
    """
    text = clean(text)
    return reader.tok.encode(text, add_special_tokens=False) if text else [reader.tok.eos_token_id]


@torch.inference_mode()
def gather_likelihood(reader, hidden, target, chunk=384):
    pieces = []
    for start in range(0, len(hidden), chunk):
        out = reader.net.lm_head(hidden[start:start+chunk]).float()
        pieces.append(-torch.nn.functional.cross_entropy(out, target[start:start+chunk],
                                                        reduction="none"))
    return torch.cat(pieces)


@torch.inference_mode()
def score_pool(reader, prompts, candidate_ids):
    """Compute a dense score row per prompt without repeating its prefill.

    Prefix tokens are left padded. Answer inputs are separately right padded.
    The final prompt logit scores the first answer token. Logits *after*
    consuming previous answer tokens score all remaining tokens. No targets
    are shared across candidates, no probability is inferred from frequency.
    """
    if not prompts or len(prompts) != len(candidate_ids) or not all(candidate_ids):
        raise ValueError("Need at least one candidate per context")
    if any(not x for group in candidate_ids for x in group):
        raise ValueError("Empty token sequence")
    logits, _, mask, pos, cache = reader.prefill(prompts)
    device = reader.device
    parent = [i for i, group in enumerate(candidate_ids) for _ in group]
    answers = [v for group in candidate_ids for v in group]
    parents = torch.tensor(parent, device=device)
    initial = torch.tensor([tokens[0] for tokens in answers], device=device)
    first = logits.log_softmax(-1)[parents, initial]
    del logits
    tails = [i for i, tokens in enumerate(answers) if len(tokens) > 1]
    if tails:
        idx = torch.tensor(tails, device=device)
        copy = parents[idx]
        indexed_cache(cache, copy)
        mask = mask.index_select(0, copy)
        pos = pos.index_select(0, copy)
        width = max(len(answers[i]) for i in tails) - 1
        padded = np.full((len(tails), width + 1), reader.pad, dtype=np.int64)
        for r, i in enumerate(tails):
            padded[r, :len(answers[i])] = answers[i]
        input_ids = torch.as_tensor(padded, device=device)
        lengths = torch.tensor([len(answers[i])-1 for i in tails], device=device)
        step = torch.arange(width, device=device)[None, :]
        keep = step < lengths[:, None]
        positions = pos + 1 + step
        full_mask = torch.cat((mask, keep.long()), dim=1)
        out = reader.backbone(input_ids=input_ids[:, :-1], attention_mask=full_mask,
                              position_ids=positions, use_cache=True, **{reader.param: cache})
        hidden = out.last_hidden_state
        token_ll = gather_likelihood(reader, hidden[keep], input_ids[:, 1:][keep])
        totals = torch.zeros(keep.shape, device=device, dtype=token_ll.dtype)
        totals[keep] = token_ll
        first[idx] += totals.sum(dim=1)
    values = first.tolist()
    result, start = [], 0
    for group in candidate_ids:
        result.append(values[start:start+len(group)])
        start += len(group)
    if not all(math.isfinite(x) and x <= 1e-6 for x in values):
        raise FloatingPointError("Invalid answer log probability")
    return result


@torch.inference_mode()
def reference_log_probability(reader, prompt, answer):
    """Slower independent shift-and-gather check using no cache or padding."""
    tokens = torch.tensor([prompt + answer], device=reader.device)
    hidden = reader.backbone(input_ids=tokens, use_cache=False).last_hidden_state
    selected = hidden[0, len(prompt)-1:-1]
    logp = reader.net.lm_head(selected).float().log_softmax(-1)
    ids = torch.tensor(answer, device=reader.device)
    return logp.gather(1, ids[:, None]).sum().item()


def split_batches(rows, *, max_rows=384, token_budget=60000, max_inputs=128,
                  limit=32, tail=False):
    """Limit both attention memory and the maximum flattened response batch."""
    batch, count, width, longest_tail = [], 0, 0, 0
    for r in rows:
        n = len(r["answers"]) if tail else r.get("repeats", 1)
        size = len(r["tokens"]) + limit
        tail_length = max(map(len, r["answers"])) if tail else 1
        if batch and (count + n > max_rows or len(batch) >= max_inputs or
                      (count+n) * max(width, size) > token_budget or
                      (count+n) * max(longest_tail, tail_length) > 7000):
            yield batch
            batch, count, width, longest_tail = [], 0, 0, 0
        batch.append(r)
        count += n
        width = max(width, size)
        longest_tail = max(tail_length, longest_tail)
    if batch:
        yield batch


def write_record(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    partial = Path(path).with_suffix(".partial")
    partial.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                       encoding="utf8")
    partial.replace(path)


def _shard(path, key):
    if path.is_file():
        part = json.loads(path.read_text(encoding="utf8"))
        if part.get("signature") != key:
            raise ValueError(f"Changed input, seed or parameters for {path}")
        return part
    return None


def report_batches(name, stats, total, step):
    if step in (1, 2) or step % 25 == 0 or step == total:
        n = sum(r["outputs"] for r in stats)
        elapsed = sum(r["seconds"] for r in stats)
        print(name, f"{step}/{total}", n, "outputs", round(elapsed, 2), "s",
              "rate", round(n / max(elapsed, .001), 2), "/s",
              "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)


def generate(reader, requests, folder, seed, purpose, *, temperature, limit,
             max_rows=384, token_budget=60000):
    """Generate a keyed mapping with token counts. Identical calls can resume."""
    folder = Path(folder) / purpose
    jobs = []
    for identifier, (messages, n) in sorted(requests.items()):
        jobs.append(dict(key=identifier, tokens=reader.encode(messages), repeats=n))
    jobs.sort(key=lambda x: (len(x["tokens"]), x["key"]))
    if temperature == 0 and any(j["repeats"] != 1 for j in jobs):
        raise ValueError("Greedy requests require one output")
    batches = list(split_batches(jobs, max_rows=max_rows, token_budget=token_budget, limit=limit))
    results, costs = {}, []
    for number, batch in enumerate(batches):
        keys = [j["key"] for j in batch]
        seed_local = stable_seed(seed, purpose, reader.member, keys)
        signature = digest([reader.path.name, seed_local, purpose, batch, temperature, limit])
        path = folder / f"batch-{number:05d}.json"
        part = _shard(path, signature)
        if part is None:
            prompts = [r["tokens"] for r in batch]
            repeats = [r["repeats"] for r in batch]
            start = seconds()
            if temperature == 0:
                generations, _ = reader.greedy(prompts, limit=limit)
                groups = [[r] for r in generations]
                cost_prefixes = sum(r["n"] + int(not r["capped"]) for r in generations)
            else:
                groups, cost_prefixes = sample(reader, prompts, repeats, temperature, seed_local,
                                               limit=limit)
            elapsed = seconds() - start
            data = dict(zip(keys, groups))
            flat = [v for group in groups for v in group]
            cost = dict(seconds=elapsed, prompts=len(keys), outputs=len(flat),
                        prefill=sum(map(len, prompts)), unique_prefixes=cost_prefixes,
                        generated=sum(len(v["tokens"]) + int(not v["capped"]) for v in flat),
                        censored=sum(v["capped"] for v in flat),
                        empty=sum(not clean(v["text"]) for v in flat),
                        max_memory_gib=torch.cuda.max_memory_allocated()/2**30)
            part = dict(signature=signature, seed=seed_local, temperature=temperature,
                        limit=limit, data=data, cost=cost)
            write_record(path, part)
        for key, row in zip(keys, batch):
            if len(part["data"][key]) != row["repeats"]:
                raise ValueError("Incorrect draw count")
        results.update(part["data"])
        costs.append(part["cost"])
        report_batches(purpose, costs, len(batches), number + 1)
    return results, costs


def score(reader, requests, folder, purpose="likelihood", *, max_rows=224, token_budget=48000):
    """Score distinct completions for every supplied input, including unseen strings."""
    from functools import lru_cache
    encode = lru_cache(maxsize=65536)(lambda s: answer_tokens(reader, s))
    jobs = []
    for key, (messages, strings) in sorted(requests.items()):
        if len(set(strings)) != len(strings):
            raise ValueError("Duplicate strings in scoring pool")
        for chunk in range(0, len(strings), 80):
            targets = strings[chunk:chunk+80]
            jobs.append(dict(key=key, tokens=reader.encode(messages), texts=targets,
                             answers=[encode(x) for x in targets]))
    jobs.sort(key=lambda x: (max(map(len, x["answers"])) // 5, len(x["tokens"]), x["key"]))
    subsets = list(split_batches(jobs, max_rows=max_rows, token_budget=token_budget,
                                 max_inputs=96, tail=True))
    costs, result = [], defaultdict(dict)
    for i, batch in enumerate(subsets):
        target = Path(folder) / purpose / f"part-{i:05d}.json"
        signature = digest([reader.path.name, batch])
        part = _shard(target, signature)
        if part is None:
            start = seconds()
            values = score_pool(reader, [x["tokens"] for x in batch], [x["answers"] for x in batch])
            elapsed = seconds() - start
            cost = dict(seconds=elapsed, prompts=len(batch),
                        prefill=sum(len(j["tokens"]) for j in batch),
                        outputs=sum(len(j["answers"]) for j in batch),
                        answer_tokens=sum(len(t) for j in batch for t in j["answers"]),
                        max_memory_gib=torch.cuda.max_memory_allocated()/2**30)
            part = dict(signature=signature, data=[
                [r["key"], r["texts"], [len(a) for a in r["answers"]], vals]
                for r, vals in zip(batch, values, strict=True)], cost=cost)
            write_record(target, part)
        for key, choices, lengths, values in part["data"]:
            result[key].update(zip(choices, values, strict=True))
        costs.append(part["cost"])
        report_batches(purpose, costs, len(subsets), i+1)
    for key, (_, strings) in requests.items():
        if set(result[key]) != set(strings):
            raise ValueError("Incomplete cross-score population")
    return dict(result), costs


def check_scoring(reader, prompts):
    """Compare optimized prefix scoring with unpadded, uncached single sequences."""
    phrases = [["London", "1997", "Los Angeles", "I do not know."],
               ["no", "yes", "New York City", "America/Los_Angeles"]]
    targets = [[answer_tokens(reader, x) for x in items] for items in phrases]
    batch_values = score_pool(reader, prompts[:2], targets)
    errors = []
    for prompt, group, scores in zip(prompts[:2], targets, batch_values):
        for item, value in zip(group, scores):
            naive = reference_log_probability(reader, prompt, item)
            errors.append(dict(tokens=len(item), reference=naive, batch=value,
                               abs_per_token=abs(value-naive)/len(item)))
    if max(x["abs_per_token"] for x in errors) > .75:
        raise ValueError(f"Large likelihood discrepancy {errors}")
    return errors
