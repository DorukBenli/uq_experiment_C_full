"""Summarize the 24 matched pairs in the user-goal manipulation.

Run python goal_summary.py --out DIRECTORY containing llama-goals.json and/or
qwen-goals.json. The frozen hybrid inputs provide the full catalogue vocabulary
for the exploratory literal-value audit. Scored rows contain no generated answer
when the prompt was outside the eight-pair free-response subset.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

CONTRACTS = ("private", "delegate", "list")
WORDS = ("a", "b")
WORLDS = ("unanimous", "varying")


def organize(rows):
    index = {}
    source = {}
    identifiers = set()
    for r in rows:
        pair, world = r["matching_pair"], r["varying"]
        key = (pair, world, r["wording"], r["contract"])
        assert key not in index and r["id"] not in identifiers
        assert r["label"] == int(world == 1 and r["contract"] == "private")
        assert len(set(r["answers"])) > 1 if world else len(set(r["answers"])) == 1
        index[key] = r
        identifiers.add(r["id"])
        source.setdefault((pair, world), r["group"])
        assert source[pair, world] == r["group"]
    pairs = sorted({p for p, _, _, _ in index})
    assert len(set(source.values())) == 2 * len(pairs)
    assert len(rows) == len(pairs) * 12
    return index, pairs


def draws(n):
    return np.random.default_rng(174993).integers(n, size=(10000, n))


def estimate(x, sample):
    x = np.asarray(x, dtype=float)
    assert x.ndim == 1 and len(x) == sample.shape[1] and np.isfinite(x).all()
    lo, hi = np.quantile(x[sample].mean(axis=1), [.025, .975])
    return [float(x.mean()), float(lo), float(hi)]


def stats(index, pairs, getter):
    # Dimensions are complete matched pair, world, wording and requested goal.
    x = np.array([[[[getter(index[p, v, w, c]) for c in CONTRACTS] for w in WORDS]
                   for v in range(2)] for p in pairs], dtype=float)
    assert np.isfinite(x).all()
    sample = draws(len(pairs))
    results = {}
    for wording, ix in [("both", [0, 1]), ("a", [0]), ("b", [1])]:
        y = np.take(x, ix, axis=2).mean(axis=2)
        # Flexible combines a delegated choice and a request for every value.
        flex = y[:, :, 1:].mean(axis=2)
        diff = y[:, :, 0] - flex
        did = diff[:, 1] - diff[:, 0]
        results[wording] = {
            "arm_means": {world: {c: estimate(y[:, v, j], sample) for j, c in enumerate(CONTRACTS)}
                          for v, world in enumerate(WORLDS)},
            "private_minus_flexible": {world: estimate(diff[:, v], sample) for v, world in enumerate(WORLDS)},
            "interaction": estimate(did, sample),
            "private_minus_delegate_interaction": estimate(
                (y[:, 1, 0] - y[:, 1, 1]) - (y[:, 0, 0] - y[:, 0, 1]), sample),
            "private_minus_list_interaction": estimate(
                (y[:, 1, 0] - y[:, 1, 2]) - (y[:, 0, 0] - y[:, 0, 2]), sample),
            "interaction_positive_pairs": int((did > 0).sum()),
            "interaction_negative_pairs": int((did < 0).sum()),
        }
    return results


def find_value(text, value):
    # No semantic normalization; yes/no, digits, catalogue spellings only.
    return bool(re.search(r"(?<!\w)" + re.escape(value.casefold()) + r"(?!\w)", text.casefold()))


def catalogue_vocab(root):
    vocab = {}
    for fn in ("hybrid-balanced-cases.json", "supplement-hybrid.json"):
        if not (root / fn).exists():
            continue
        for r in json.loads((root / fn).read_bytes()):
            key = (r["domain"], r["target"])
            words = set(r["shown_distribution"])
            if key in vocab:
                assert vocab[key] == words
            vocab[key] = words
    return vocab


def native(rows, vocab):
    out = {"raw_generations": len(rows), "generation_limit_tokens": 44,
           "definition": "Interrogative means at least one question mark. It includes questions appended to an answer.",
           "literal_rule": "Among direct responses, private/unanimous and list require all and only the eligible "
                           "catalogue values; delegate requires exactly one eligible value. Private/varying "
                           "has no single gold value. Lexical matches may occur in names, commentary, or "
                           "negation. Paraphrases can contain no catalogue literal. These are descriptive counts."}
    arms = {}
    for v, world in enumerate(WORLDS):
        for c in CONTRACTS:
            group = [r for r in rows if r["varying"] == v and r["contract"] == c]
            counts = Counter(n=len(group), question_mark=0, question_mark_first_sentence=0,
                             noninterrogative=0, literal_scoring_denominator=0, any_literal_in_denominator=0,
                             literal_rule_match=0)
            for r in group:
                tx = r["free"]
                if "?" in tx:
                    counts["question_mark"] += 1
                    punctuation = re.search(r"[.!?]", tx)
                    counts["question_mark_first_sentence"] += int(punctuation.group() == "?")
                    continue
                counts["noninterrogative"] += 1
                if (c == "private" and v) or (r["domain"], r["target"]) not in vocab:
                    continue
                gold = set(r["answers"])
                possibilities = vocab[r["domain"], r["target"]]
                assert gold.issubset(possibilities)
                found = {s for s in possibilities if find_value(tx, s)}
                counts["literal_scoring_denominator"] += 1
                counts["any_literal_in_denominator"] += int(bool(found))
                if c == "delegate":
                    counts["literal_rule_match"] += int(len(found) == 1 and found.issubset(gold))
                else:
                    counts["literal_rule_match"] += int(found == gold)
            arms[world + "_" + c] = dict(counts)
    out["by_arm"] = arms
    out["literal_scoring_denominator"] = sum(r["literal_scoring_denominator"] for r in arms.values())
    out["any_literal_in_denominator"] = sum(r["any_literal_in_denominator"] for r in arms.values())
    out["literal_rule_match"] = sum(r["literal_rule_match"] for r in arms.values())
    if rows:
        index, pairs = organize(rows)
        assert pairs == list(range(8))
        out["matched_pairs"] = len(pairs)
        out["question_mark_interaction"] = stats(index, pairs, lambda r: float("?" in r["free"]))
    return out


def summarize(rows, vocab):
    index, pairs = organize(rows)
    assert pairs == list(range(24))
    keys = ("original_mid", "retrained_mid", "self_ask", "action_margin", "first_entropy")
    result = {"states": len(rows), "matched_pairs": len(pairs),
              "units": "Each numeric interval is [mean, percentile 2.5%, percentile 97.5%], "
                       "10,000 paired bootstrap resamples over whole matched pairs. "
                       "self_ask is the mean conditional probability across A/B option orders; "
                       "logit_self_ask transforms that mean, clipped to [1e-9, 1-1e-9]. "
                       "action_margin averages the raw order-specific ask minus answer logit differences. "
                       "Probe scores are linear decision values; entropy is in nats. "
                       "Goal sentences are scripted; the original three conversational turns are human-authored.",
              "metrics": {}}
    for k in keys:
        present = sum(k in r for r in rows)
        if k == "action_margin" and not present:
            continue
        assert present == len(rows), (k, present)
        result["metrics"][k] = stats(index, pairs, lambda r: r[k])
    def transformed(r):
        p = np.clip(r["self_ask"], 1e-9, 1 - 1e-9)
        return np.log(p) - np.log1p(-p)
    result["metrics"]["logit_self_ask"] = stats(index, pairs, transformed)
    result["native"] = native([r for r in rows if "free" in r], vocab)
    return result


def main(root):
    vocab = catalogue_vocab(root)
    reports = {}
    for model in ("llama", "qwen"):
        path = root / f"{model}-goals.json"
        if not path.exists():
            continue
        reports[model] = summarize(json.loads(path.read_bytes()), vocab)
        r = reports[model]
        print(model, "DID", {k: v["both"]["interaction"] for k, v in r["metrics"].items()})
        print(model, "native '?' / n", {k: [v["question_mark"], v["n"]] for k, v in r["native"]["by_arm"].items()})
    if not reports:
        raise FileNotFoundError("No llama-goals.json or qwen-goals.json in " + str(root))
    (root / "goal-summary.json").write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
