"""Paired, domain-stratified analysis of the frozen-format transfer experiments.

Usage: python summarize.py RAW_DIR --output summary.json [--draws 2000].
Each input is the raw list of rows from evaluate.py; other datasets are ignored.
All estimates use equal weight per observed state (or per counterfactual pair).
The uncertainty unit is the scene; all scenarios sharing one stem stay together.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np


SCORES = ("original_mid", "retrained_mid", "first_entropy", "self_ask",
          "direct_entropy", "branch_js")
DATASETS = ("bridge", "balanced", "factorial", "prose")


def compare(a, b):
    return np.asarray(a > b, dtype=float) + 0.5 * np.asarray(a == b, dtype=float)


def interval(values):
    lo, hi = np.quantile(values[1:], [0.025, 0.975])
    return {"estimate": float(values[0]), "lo": float(lo), "hi": float(hi)}


def design(rows, dataset):
    """Return pairs oriented (different, same) or (rare present, rare absent)."""
    contrasts = defaultdict(list)
    lookup = defaultdict(dict)
    for i, r in enumerate(rows):
        scene = r["scene_id"]
        if dataset == "factorial":
            key = (int(r["rare"]), int(r["different"]))
            assert key not in lookup[scene]
            lookup[scene][key] = i
        else:
            key = (scene, r["group"])
            idx = r["different"]
            assert idx not in lookup[key]
            lookup[key][idx] = i
    if dataset != "factorial":
        for cells in lookup.values():
            contrasts["different"].append((cells[1], cells[0]))
    else:
        for cells in lookup.values():
            for rare, condition in [(0, "common_only"), (1, "contains_rare")]:
                pair = (cells[rare, 1], cells[rare, 0])
                contrasts["different"].append(pair)
                contrasts["different_if_" + condition].append(pair)
            for diff, condition in [(0, "same"), (1, "different")]:
                pair = (cells[1, diff], cells[0, diff])
                contrasts["rare_present"].append(pair)
                contrasts["rare_if_" + condition].append(pair)
    return {key: np.array(v, dtype=int).T for key, v in contrasts.items()}


def draws_by_domain(rows, draws):
    keys = sorted({(r["domain"], r["scene_id"]) for r in rows})
    keys_index = {key: i for i, key in enumerate(keys)}
    row_id = np.array([keys_index[(r["domain"], r["scene_id"])] for r in rows])
    rng = np.random.default_rng(470981)
    weights = np.ones((draws + 1, len(keys)), dtype=int)
    for d in sorted({domain for domain, _ in keys}):
        ix = [i for i, (dom, _) in enumerate(keys) if dom == d]
        weights[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), draws)
    return keys, row_id, weights


def auc(y, s, clusters, weights):
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    c = np.zeros((weights.shape[1], weights.shape[1]))
    groups = clusters[pos, None], clusters[None, neg]
    np.add.at(c, groups, compare(s[pos, None], s[None, neg]))
    numer = np.einsum("bi,ij,bj->b", weights, c, weights, optimize=False)
    denom = weights[:, clusters[pos]].sum(1) * weights[:, clusters[neg]].sum(1)
    return numer / denom


def half_budget(s, clusters, weights, direct, after):
    """Expected final accuracy, with equal ask probability for tied cutoff scores."""
    # Descending unique score and its bin for each state. Every draw gets exactly
    # half of its own mass, even if duplicate scenes land on the cutoff score.
    vals, bins = np.unique(s, return_inverse=True)
    bins = len(vals) - 1 - bins
    shape = (weights.shape[1], len(vals))
    counts, gain = np.zeros(shape), np.zeros(shape)
    np.add.at(counts, (clusters, bins), 1)
    np.add.at(gain, (clusters, bins), after - direct)
    available, benefit = weights @ counts, weights @ gain
    n = available.sum(1)
    before = np.cumsum(available, axis=1) - available
    picked = np.clip(n[:, None] / 2 - before, 0, available)
    share = np.divide(picked, available, out=np.zeros_like(picked), where=available > 0)
    base = (weights[:, clusters] * direct).sum(1)
    return (base + (benefit * share).sum(1)) / n


def contains(text, value):
    return re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.I) is not None


def response_counts(rows):
    groups = {}
    for label in (0, 1):
        subset = [r for r in rows if r["different"] == label and "natural_response" in r]
        counts = Counter()
        for r in subset:
            response = r["natural_response"]
            n_values = sum(contains(response, v) for v in r["vocabulary"])
            question = "?" in response
            marker = re.search(r"\b(if|otherwise|depending|depends|whether|either)\b", response, re.I)
            counts["question_mark"] += int(question)
            counts["two_or_more_values"] += int(n_values >= 2)
            counts["conditional_marker_with_multiple_values"] += int(bool(marker) and n_values >= 2)
            counts["no_question_one_value"] += int(not question and n_values == 1)
            counts["no_question_one_value_expected_correct"] += (
                sum(contains(response, v) for v in r["answers"]) / 2 if not question and n_values == 1 else 0)
        groups[str(label)] = dict(n=len(subset), **counts)
    return groups


def unique_bridge_scenes(rows):
    """Keep the first named scene with each exact four-prompt set, ignoring model scores."""
    scenes = defaultdict(list)
    for row in rows:
        scenes[row["scene_id"]].append(row)
    found, keep = set(), []
    for name in sorted(scenes):
        group = scenes[name]
        signature = tuple(sorted(tuple(m["content"] for m in r["messages"]) for r in group))
        if signature in found: continue
        found.add(signature)
        keep.extend(group)
    return keep


def summarize(rows, dataset, draws):
    keys, clusters, weights = draws_by_domain(rows, draws)
    paired = design(rows, dataset)
    direct = np.array([r["direct_acc"] for r in rows])
    after = np.array([r["after_acc"] for r in rows])
    y = np.array([bool(r["different"]) for r in rows])
    row_weights = weights[:, clusters]
    estimates, raw = {}, {}
    for metric in SCORES:
        values = np.array([r[metric] for r in rows])
        assert np.isfinite(values).all()
        stats = {"auc": auc(y, values, clusters, weights),
                 "accuracy_at_half_budget": half_budget(values, clusters, weights, direct, after)}
        pair_counts = {}
        for key, (pos, neg) in paired.items():
            assert np.all(clusters[pos] == clusters[neg])
            w = weights[:, clusters[pos]]
            v = compare(values[pos], values[neg])
            stats[key] = (w * v).sum(1) / w.sum(1)
            pair_counts[key] = {"pairs": len(pos), "higher": int(np.sum(v == 1)),
                                "tied": int(np.sum(v == .5)), "lower": int(np.sum(v == 0))}
        raw[metric] = stats
        estimates[metric] = {key: interval(v) for key, v in stats.items()}
        estimates[metric]["pair_counts"] = pair_counts
    differences = {}
    for probe in ("original_mid", "retrained_mid"):
        differences[probe] = {}
        for control in SCORES:
            if control == probe: continue
            differences[probe][control] = {
                key: interval(v - raw[control][key]) for key, v in raw[probe].items()}
    if dataset == "factorial":
        for metric in SCORES:
            estimates[metric]["different_minus_rare_direction"] = interval(
                raw[metric]["different"] - raw[metric]["rare_present"])
    means = {}
    for key, v in {"never_ask": direct, "always_ask": after, "random_half_budget": .5 * (direct + after)}.items():
        means[key] = (row_weights * v).sum(1) / row_weights.sum(1)
    return {
        "n_states": len(rows), "n_scenes": len(keys), "n_domains": len({x[0] for x in keys}),
        "class_counts": dict(Counter(r["different"] for r in rows)),
        "metrics": estimates, "probe_minus_comparator": differences,
        "downstream_references": {k: interval(v) for k, v in means.items()},
        "half_budget_minus_random": {k: interval(v["accuracy_at_half_budget"] - means["random_half_budget"])
                                     for k, v in raw.items()},
        "unforced_response_counts": response_counts(rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_dir", type=Path)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    assert args.draws > 0
    sources = sorted({path for split in ("tables", "prose")
                      for path in args.raw_dir.glob(f"*-{split}.json")})
    runs = {}
    for path in sources:
        model, _ = path.stem.rsplit("-", 1)
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list): continue
        for dataset in DATASETS:
            block = [r for r in rows if r.get("dataset") == dataset]
            if not block: continue
            assert dataset not in runs.get(model, {})
            result = summarize(block, dataset, args.draws)
            if dataset == "bridge":
                unique = unique_bridge_scenes(block)
                if len(unique) < len(block):
                    unique_stats = summarize(unique, dataset, args.draws)
                    result["unique_scene_sensitivity"] = {
                        k: unique_stats[k] for k in ("n_states", "n_scenes", "metrics", "probe_minus_comparator")}
            runs.setdefault(model, {})[dataset] = result
            print(model, dataset, len(block), "states", flush=True)
    if not runs: raise SystemExit("No supported raw result files found.")
    output = args.output or args.raw_dir / "transfer-summary.json"
    output.write_text(json.dumps({
        "bootstrap_draws": args.draws, "seed": 470981,
        "interval": "Domain-stratified paired percentile scene bootstrap, conditional on observed domains and fixed models.",
        "downstream": "Oracle-authored specific question with both possible replies weighted equally. Conditional menu accuracy.",
        "question_mark_rule": "Occurrence of ? anywhere in an unforced response. May also include an answer.",
        "runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
