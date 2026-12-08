"""Property-by-user-group interaction and unlabeled per-property calibration.

Run: python interaction.py RAW_DIRECTORY [--output interact-summary.json]
Files containing scored balanced rows are analysed separately by file and world seed.
No model weights, target labels or output data are used to choose a calibration.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from summarize import SCORES, auc, compare, design, draws_by_domain, half_budget, interval


def paired_delta(s, idx, needs_prop0):
    """Within-world change of the property preference across the two kinds of user."""
    delta = s[idx[:, 0]] - s[idx[:, 1]]
    return delta[needs_prop0].mean() - delta[~needs_prop0].mean()


def prepare(rows, keys, clusters):
    # Index groups in a stable order. Ids, not scores or labels, form the pairs.
    structures = []
    for i, _ in enumerate(keys):
        pick = np.flatnonzero(clusters == i)
        index = {(rows[j]["group"], int(rows[j]["prop"])): j for j in pick}
        assert len(pick) == len(index)
        groups = sorted({g for g, _ in index})
        assert len(groups) in (4, 6) and len(pick) == 2 * len(groups)
        assert {p for _, p in index} == {0, 1}
        idx = np.array([[index[g, 0], index[g, 1]] for g in groups])
        label = np.array([[rows[j]["different"] for j in pair] for pair in idx], dtype=bool)
        assert np.all(label.sum(axis=1) == 1) and sorted(label.sum(axis=0)) == [2, len(groups)-2]
        structures.append((idx, label[:, 0]))
    return structures


def transform(s, structures):
    centered = np.empty_like(s, dtype=float)
    diffs, tolerance = [], []
    additive_residual, leave_one_residual = 0., 0.
    for idx, needs0 in structures:
        values = s[idx]
        # Uses all possible reply contexts for each property. No labels enter this transformation.
        adjusted = values - values.mean(axis=0, keepdims=True)
        centered[idx] = adjusted
        n = len(idx)
        without_self = values - (values.sum(axis=0, keepdims=True) - values) / (n-1)
        leave_one_residual = max(leave_one_residual, float(np.abs(without_self - n/(n-1) * adjusted).max()))
        diffs.append(paired_delta(s, idx, needs0))
        tolerance.append(1e-12 * max(1., np.abs(values).max()))
        # Numerical check of the algebra on the projection retaining every group and
        # property main effect but deleting the interaction.
        additive = values.mean(axis=0, keepdims=True) + values.mean(axis=1, keepdims=True) - values.mean()
        additive_delta = additive[:, 0] - additive[:, 1]
        check = abs(additive_delta[needs0].mean() - additive_delta[~needs0].mean())
        additive_residual = max(additive_residual, float(check))
    assert additive_residual <= max(tolerance) and leave_one_residual <= max(tolerance)
    return centered, np.array(diffs), np.array(tolerance), additive_residual


def stats(scores, y, pos, neg, clusters, weights, direct, after):
    # Suppress roundoff from subtracting means. For these metrics the precision
    # is 1e-12 of the largest score or one, whichever is larger; ties get half credit.
    precision = 1e-12 * max(1., np.abs(scores).max())
    ranks = np.rint(scores / precision)
    w = weights[:, clusters[pos]]
    result = {"auc": auc(y, ranks, clusters, weights),
              "different": (w * compare(ranks[pos], ranks[neg])).sum(1) / w.sum(1)}
    if direct is not None:
        result["accuracy_at_half_budget"] = half_budget(ranks, clusters, weights, direct, after)
    return result


def analyze(rows, draws):
    keys, clusters, weights = draws_by_domain(rows, draws)
    structures = prepare(rows, keys, clusters)
    y = np.array([bool(r["different"]) for r in rows])
    pos, neg = design(rows, "balanced")["different"]
    direct = after = random_half = None
    if all("direct_acc" in r and "after_acc" in r for r in rows):
        direct = np.array([r["direct_acc"] for r in rows], dtype=float)
        after = np.array([r["after_acc"] for r in rows], dtype=float)
        row_w = weights[:, clusters]
        random_half = (row_w * (.5 * (after + direct))).sum(1) / row_w.sum(1)
    m, raw, centered = {}, {}, {}
    candidate_keys = list(SCORES) + ["neutral_" + name for name in SCORES]
    for key in candidate_keys:
        if not all(key in r for r in rows): continue
        s = np.array([r[key] for r in rows], dtype=float)
        assert np.isfinite(s).all()
        centered_scores, d, tolerance, additive_residual = transform(s, structures)
        r = raw[key] = stats(s, y, pos, neg, clusters, weights, direct, after)
        c = centered[key] = stats(centered_scores, y, pos, neg, clusters, weights, direct, after)
        ranks = (d > tolerance).astype(float) + 0.5 * (np.abs(d) <= tolerance)
        m[key] = {
            "raw":{n:interval(v) for n, v in r.items()},
            "centered":{n:interval(v) for n, v in c.items()},
            "centered_minus_raw":{n:interval(v - r[n]) for n,v in c.items()},
            "difference_in_differences": {
                "mean_score_units":interval((weights @ d) / weights.sum(1)),
                "positive_half_tie_fraction":interval((weights @ ranks) / weights.sum(1)),
                "positive":int(np.sum(ranks == 1)), "ties":int(np.sum(ranks == .5)),
                "negative":int(np.sum(ranks == 0)),
                "max_abs_after_removing_interaction": additive_residual,
            },
        }
        if random_half is not None:
            m[key]["centered_half_budget_minus_random"] = interval(c["accuracy_at_half_budget"] - random_half)
    for key in list(raw):
        if key.startswith("neutral_") and key[8:] in raw:
            base = key[8:]
            m[key]["neutral_minus_unadjusted"] = {
                n:interval(v - raw[base][n]) for n, v in raw[key].items()}
            m[key]["neutral_minus_all_replies_centered"] = {
                n:interval(v - centered[base][n]) for n,v in raw[key].items()}
    gaps = {}
    for p in ("original_mid", "retrained_mid"):
        if p in centered:
            gaps[p] = {other:{k:interval(v - centered[other][k]) for k,v in centered[p].items()}
                       for other in centered if other != p}
    assert m
    ceilings = [max(y0.sum(), (~y0).sum()) / len(y0) for _,y0 in structures]
    return {"states":len(rows), "scenes":len(keys), "domains":len({d for d,_ in keys}),
            "groups_per_scene": sorted({len(i) for i,_ in structures}),
            "mean_best_world_specific_additive_pair_direction_ceiling":float(np.mean(ceilings)),
            "random_half_budget":interval(random_half) if random_half is not None else None, "metrics":m,
            "centered_probe_minus_centered_comparator":gaps}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_dir", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    if args.draws < 1: p.error("draws must be positive")
    output = args.output or args.raw_dir / "interact-summary.json"
    runs = {}
    for file in sorted(args.raw_dir.glob("*.json")):
        if file.resolve() == output.resolve(): continue
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, list): continue
        by_seed = defaultdict(list)
        for r in data:
            if not isinstance(r,dict) or r.get("dataset") != "balanced" or not any(s in r for s in SCORES): continue
            seed = r.get("seed", r["scene_id"].rsplit("-", 2)[0])
            by_seed[seed].append(r)
        if by_seed:
            runs[file.stem] = {s:analyze(rs, args.draws) for s, rs in by_seed.items()}
            print(file.name, {s:len(rs) for s,rs in by_seed.items()}, flush=True)
    if not runs: raise SystemExit("No scored balanced rows found.")
    report = {
        "estimand": "mean(s0-s1 | property 0 needs clarification) minus mean(s0-s1 | property 1 needs clarification), within each world.",
        "additive_null": "For s(group,property)=A(group)+B(property), s0-s1 is the same B(0)-B(1) for every group, so D=0 exactly.",
        "centering": "For each property in one world, subtract its mean score across all n possible partial user replies. This step is label-free. Leaving the actual user out multiplies the result by n/(n-1) and yields the same rankings within a fixed-n study.",
        "access": "Requires n=4 or 6 hypothetical reply contexts for a selected property. Four-group worlds have two split groups for each property; six-group worlds have two on one property and four on the other. With four groups centering can exploit exact equal prevalence, while six group replies cost more and have different base rates by property. Branching a value menu has further cost.",
        "uncertainty": "Stratified paired scene bootstrap within the observed domains; percentile 95% intervals. Ties in direction get half credit.",
        "downstream": "Both branches of a supplied disambiguating question, model constrained to the value menu. Scores allocate an equal 50% question budget.",
        "draws": args.draws, "seed":470981, "runs":runs,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
