"""Evaluate passage-conditioned answer endings and no-passage controls."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import confidence as cal
import numpy as np
import pandas as pd

# Paired, source-only test of delimiter confidence with evidence present and missing

BASE = cal.FEATURES + cal.STRENGTH


CONTROL = BASE + ["bar_missing", "bar_mean_lp"]


STATUS = ["sufficiency"] + cal.RELATION


BOUNDARY_HEADS = {
    "base": BASE,
    "content": CONTROL,
    "printed": CONTROL + ["bar_printed"],
    "literal": CONTROL + ["bar_literal"],
    "status_content": CONTROL + STATUS,
    "status_printed": CONTROL + STATUS + ["bar_printed"],
}


BOUNDARY_CONTRASTS = [
    ("printed", "content"),
    ("printed", "literal"),
    ("printed", "base"),
    ("literal", "content"),
    ("content", "base"),
    ("status_printed", "status_content"),
]


def score_index(path):
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf8"))
    import hashlib

    if meta["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Score hash mismatch for {path}")
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    index = {(r["uid"], r["passage_hash"]): r for r in rows}
    if len(rows) != len(index):
        raise ValueError(f"Duplicate observation in {path}")
    return index


def attach_boundary(views, scores, model):
    out = []
    for state, frame in zip(("present", "removed"), views):
        cols = []
        for r in frame.itertuples():
            key = r.uid, r.retrieved_hash
            rec = scores[key]
            if (
                state not in rec["states"]
                or rec["answer_hash"] != cal.digest(r.answer)
                or rec["model"] != model
            ):
                raise ValueError(f"Boundary scores mismatched for {key}")
            values = [rec[k] for k in ("bar_mean_lp", "bar_literal", "bar_printed")]
            if any(x is not None for x in values) != rec["bar_replay"] or (
                rec["bar_replay"] and not all(np.isfinite(v) for v in values)
            ):
                raise ValueError(f"Unexpected replay flags at {key}")
            cols.append([not rec["bar_replay"], *values])
        frame = frame.copy()
        frame[["bar_missing", "bar_mean_lp", "bar_literal", "bar_printed"]] = pd.DataFrame(
            cols, index=frame.index
        )
        out.append(frame)
    return tuple(out)


def raw_auc_rates(y, predictions, weights):
    pp, pr, rp, rr = [cal.auc_mixed(y, p, q, weights) for p in predictions for q in predictions]
    return {r: (1 - r) ** 2 * pp + r * (1 - r) * (pr + rp) + r**2 * rr for r in (0, 0.5, 1)}


def evaluate_boundary(args):
    root = args.root
    earlier = root.parent / "error-detection"
    result = {
        k: []
        for k in ("metrics", "contrasts", "raw", "raw_contrasts", "coverage", "token_paths", "predictions")
    }
    heads = {}
    for model in args.models:
        extras = cal.extra_cache(model, earlier, root / "scores")
        boundary = score_index(root / "scores" / f"{model}-boundary.jsonl.gz")
        statuses = score_index(root / "scores" / f"{model}-status.jsonl.gz")
        frames = {}
        keys = set()
        for split in ("sciq_train", "sciq_test", "squad_val"):
            pair = cal.pair_cohort(model, split, earlier, root / "corpus", extras)
            views = attach_boundary(cal.attach_status(pair, statuses, model), boundary, model)
            frames[split] = views
            for state, d in zip(("present", "removed"), views):
                keys.update(zip(d.uid, d.retrieved_hash))
                result["coverage"].append(
                    dict(
                        model=model,
                        split=split,
                        state=state,
                        n=len(d),
                        empty=int(d["empty"].sum()),
                        unreplayable=int(d.bar_missing.sum()),
                        nonempty_unreplayable=int((~d["empty"] & d.bar_missing).sum()),
                    )
                )
                eligible = d.loc[~d.bar_missing]
                lower = -np.expm1(np.minimum(0, (eligible.bar_literal - eligible.bar_printed).to_numpy(float)))
                result["token_paths"].append(
                    dict(
                        model=model,
                        split=split,
                        state=state,
                        n=len(lower),
                        median_joined_fraction_lower=np.median(lower),
                        guaranteed_majority=(lower > 0.5).mean(),
                        guaranteed_above_90=(lower > 0.9).mean(),
                    )
                )
        if keys != set(boundary) or keys != set(statuses):
            raise ValueError("Mismatched GPU score and manifest cardinality")
        for label in cal.OUTCOMES:
            params = {k: cal.fit_mixed(frames["sciq_train"], label, v) for k, v in BOUNDARY_HEADS.items()}
            heads[model + "_" + label] = params
            for split in ("sciq_test", "squad_val"):
                views = frames[split]
                d = views[0]
                y = d[label].to_numpy(int)
                base = dict(
                    model=model,
                    split=split,
                    label=label,
                    n=len(d),
                    positive=int(y.sum()),
                    groups=d.evidence_group.nunique(),
                )
                weights = cal.bootstrap_weights(d.evidence_group, args.boot)
                valid = (~views[0].bar_missing & ~views[1].bar_missing).to_numpy(bool)
                raw_w = cal.bootstrap_weights(d.loc[valid, "evidence_group"], args.boot)
                raw = {}
                for name in ("bar_printed", "bar_literal", "bar_mean_lp"):
                    p = tuple(v.loc[valid, name].to_numpy(float) for v in views)
                    raw[name] = raw_auc_rates(y[valid], p, raw_w)
                    for rate, arr in raw[name].items():
                        result["raw"].append(
                            dict(**base, method=name, rate=rate, n_valid=int(valid.sum()), **cal.stats(arr))
                        )
                for ref in ("bar_literal", "bar_mean_lp"):
                    for rate, arr in raw["bar_printed"].items():
                        result["raw_contrasts"].append(
                            dict(
                                **base,
                                method="bar_printed",
                                reference=ref,
                                rate=rate,
                                n_valid=int(valid.sum()),
                                **cal.stats(arr - raw[ref][rate]),
                            )
                        )
                est = {}
                for name, head in params.items():
                    p = tuple(cal.apply_detector(v, head) for v in views)
                    result["predictions"].extend(
                        dict(
                            model=model,
                            split=split,
                            label=label,
                            method=name,
                            uid=uid,
                            y=yy,
                            present=a,
                            removed=b,
                        )
                        for uid, yy, a, b in zip(d.uid, y, *p)
                    )
                    est[name] = cal.mixture_metrics(y, p, weights)
                    for rate in (0, 0.5, 1):
                        for m, arr in est[name][rate].items():
                            result["metrics"].append(
                                dict(**base, method=name, rate=rate, metric=m, **cal.stats(arr))
                            )
                for name, ref in BOUNDARY_CONTRASTS:
                    for rate in (0, 0.5, 1):
                        for m, arr in est[name][rate].items():
                            result["contrasts"].append(
                                dict(
                                    **base,
                                    method=name,
                                    reference=ref,
                                    rate=rate,
                                    metric=m,
                                    **cal.stats(arr - est[ref][rate][m]),
                                )
                            )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in result.items():
        ext = ".csv.gz" if name == "predictions" else ".csv"
        pd.DataFrame(data).to_csv(args.out / (name + ext), index=False)
    (args.out / "heads.json").write_text(json.dumps(heads, indent=2), encoding="utf8")


# Fit frozen controls for intrinsic answer-ending preference, evaluate paired evidence states

IDENTITY = CONTROL + ["closed_bar_missing", "closed_bar_mean_lp", "closed_bar_printed"]


IDENTITY_HEADS = {
    "content": CONTROL,
    "printed": CONTROL + ["bar_printed"],
    "identity": IDENTITY,
    "identity_printed": IDENTITY + ["bar_printed"],
}


IDENTITY_PAIRS = [
    ("identity_printed", "identity"),
    ("printed", "content"),
    ("identity", "content"),
    ("identity_printed", "printed"),
]


def closed_index(path):
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Closed scores failed hash check at {path}")
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = [json.loads(s) for s in f]
    scores = {r["uid"]: r for r in rows}
    if len(scores) != len(rows):
        raise ValueError("Duplicate closed score")
    return scores


def attach_closed(views, index, model):
    result = []
    for v in views:
        rows = []
        for r in v.itertuples():
            rec = index[r.uid]
            if (
                rec["model"] != model
                or rec["question_hash"] != cal.digest(r.question)
                or rec["answer_hash"] != cal.digest(r.answer)
            ):
                raise ValueError(f"Closed bar replay mismatch for {r.uid}")
            if rec["bar_replay"] != all(
                rec[k] is not None for k in ("bar_printed", "bar_mean_lp", "bar_literal")
            ):
                raise ValueError(f"Inconsistent closed bar replay flag for {r.uid}")
            rows.append([not rec["bar_replay"], rec["bar_mean_lp"], rec["bar_printed"]])
        f = v.copy()
        f[["closed_bar_missing", "closed_bar_mean_lp", "closed_bar_printed"]] = pd.DataFrame(
            rows, index=v.index
        )
        result.append(f)
    return tuple(result)


def collect(args, model):
    root = args.root
    earlier = root.parent / "error-detection"
    extras = cal.extra_cache(model, earlier, root / "scores")
    ctx = score_index(root / "scores" / f"{model}-boundary.jsonl.gz")
    closed = closed_index(root / "scores" / f"{model}-closed-boundary.jsonl.gz")
    result = {}
    for split in ("sciq_train", "sciq_test", "squad_val"):
        views = cal.pair_cohort(model, split, earlier, root / "corpus", extras)
        result[split] = attach_closed(attach_boundary(views, ctx, model), closed, model)
    if set(closed) != set(uid for v in result.values() for uid in v[0].uid):
        raise ValueError("Unexpected no-passage rows")
    return result


def evaluate_pair(model, split, views, heads, boot):
    """Apply prefit heads to all rows from a paired held-out cohort."""
    rows = {k: [] for k in ("metrics", "contrasts", "predictions", "coverage")}
    intact, removed = views
    if not intact.uid.equals(removed.uid) or intact.uid.duplicated().any():
        raise ValueError("The two states must refer to the same questions")
    weights = cal.bootstrap_weights(intact.evidence_group, boot)
    for state, v in zip(("present", "removed"), views):
        rows["coverage"].append(
            dict(
                model=model,
                split=split,
                state=state,
                n=len(v),
                empty=int(v["empty"].sum()),
                closed_missing=int(v.closed_bar_missing.sum()),
                passage_missing=int(v.bar_missing.sum()),
            )
        )
    for label in cal.OUTCOMES:
        y = intact[label].to_numpy(int)
        np.testing.assert_array_equal(y, removed[label])
        base = dict(
            model=model,
            split=split,
            label=label,
            n=len(y),
            positive=int(y.sum()),
            groups=intact.evidence_group.nunique(),
        )
        estimates = {}
        for name, params in heads[model + "_" + label].items():
            preds = tuple(cal.apply_detector(v, params) for v in views)
            estimates[name] = cal.mixture_metrics(y, preds, weights)
            rows["predictions"].extend(
                dict(model=model, split=split, label=label, method=name, uid=uid, y=yi, present=a, removed=b)
                for uid, yi, a, b in zip(intact.uid, y, *preds)
            )
            for r in (0, 0.5, 1):
                for metric, arr in estimates[name][r].items():
                    rows["metrics"].append(dict(**base, method=name, rate=r, metric=metric, **cal.stats(arr)))
        for name, ref in IDENTITY_PAIRS:
            for r in (0, 0.5, 1):
                for metric, arr in estimates[name][r].items():
                    diff = arr - estimates[ref][r][metric]
                    rows["contrasts"].append(
                        dict(**base, method=name, reference=ref, rate=r, metric=metric, **cal.stats(diff))
                    )
    return rows


def write_tables(dest, outputs):
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        extension = ".csv.gz" if name == "predictions" else ".csv"
        pd.DataFrame(rows).to_csv(dest / (name + extension), index=False)


def fit_identity_controls(a):
    cohorts = {m: collect(a, m) for m in a.models}
    original = json.loads((a.root / "boundary/heads.json").read_text(encoding="utf8"))
    heads = {}
    frozen_identity = {}
    for path in a.frozen_identity:
        saved = json.loads(path.read_text(encoding="utf8"))
        if set(saved) & set(frozen_identity):
            raise ValueError("Duplicate frozen identity checkpoint")
        frozen_identity.update(saved)
    for m in a.models:
        for label in cal.OUTCOMES:
            key = m + "_" + label
            group = {name: original[key][name] for name in ("content", "printed")}
            if any(group[name]["features"] != IDENTITY_HEADS[name] for name in group):
                raise ValueError(f"Unexpected source features in frozen head {key}")
            for name in ("identity", "identity_printed"):
                if key in frozen_identity:
                    params = frozen_identity[key][name]
                    if params["features"] != IDENTITY_HEADS[name]:
                        raise ValueError(f"Unexpected frozen features for {key}/{name}")
                else:
                    params = cal.fit_mixed(cohorts[m]["sciq_train"], label, IDENTITY_HEADS[name])
                group[name] = params
            heads[key] = group
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "heads.json").write_text(json.dumps(heads, indent=2), encoding="utf8")
    outputs = {}
    for model in a.models:
        for split in ("sciq_test", "squad_val"):
            evaluated = evaluate_pair(model, split, cohorts[model][split], heads, a.boot)
            for name, v in evaluated.items():
                outputs.setdefault(name, []).extend(v)
    write_tables(a.out, outputs)


# Separate the no-passage content and stopping controls on the original targets


def ablate_controls(a):
    sealed = json.loads(a.heads.read_text(encoding="utf8"))
    results = []
    for model in a.models:
        cohorts = collect(a, model)
        for views in cohorts.values():
            for view in views:
                view["closed_bar_duplicate"] = view.closed_bar_printed
        for label in cal.OUTCOMES:
            key = model + "_" + label
            head = dict(sealed[key])
            features = CONTROL + ["closed_bar_missing", "closed_bar_mean_lp"]
            head["closed_content"] = cal.fit_mixed(cohorts["sciq_train"], label, features)
            head["closed_content_printed"] = cal.fit_mixed(
                cohorts["sciq_train"], label, features + ["bar_printed"]
            )
            head["duplicate"] = cal.fit_mixed(cohorts["sciq_train"], label, IDENTITY + ["closed_bar_duplicate"])
            for split in ("sciq_test", "squad_val"):
                views = cohorts[split]
                y = views[0][label].to_numpy(int)
                w = cal.bootstrap_weights(views[0].evidence_group, a.boot)
                n = w.sum(1)
                losses = {}
                for name, params in head.items():
                    both = [(cal.apply_detector(v, params) - y) ** 2 for v in views]
                    losses[name] = w @ ((both[0] + both[1]) / 2) / n
                pairs = {
                    "original_gain": ("printed", "content"),
                    "after_closed_content": ("closed_content_printed", "closed_content"),
                    "after_closed_content_and_ending": ("identity_printed", "identity"),
                    "context_over_duplicate": ("identity_printed", "duplicate"),
                    "add_closed_ending_alone": ("identity", "closed_content"),
                }
                changes = {}
                for contrast, (new, old) in pairs.items():
                    changes[contrast] = losses[new] - losses[old]
                changes["increment_change_after_closed_content"] = (
                    changes["after_closed_content"] - changes["original_gain"]
                )
                changes["increment_change_after_closed_ending"] = (
                    changes["after_closed_content_and_ending"] - changes["after_closed_content"]
                )
                for contrast, diff in changes.items():
                    results.append(
                        dict(
                            model=model,
                            split=split,
                            label=label,
                            rate=0.5,
                            contrast=contrast,
                            metric="brier",
                            **cal.stats(diff),
                        )
                    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(a.out, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    action = subparsers.add_parser(
        "evaluate", help="Paired, source-only test of delimiter confidence with evidence present and missing."
    )
    action.add_argument("--root", type=Path, default=cal.HERE)
    action.add_argument("--out", type=Path, default=cal.HERE / "boundary")
    action.add_argument("--boot", type=int, default=2000)
    action.add_argument("--models", nargs="+", choices=("qwen", "llama"), default=("qwen", "llama"))

    action = subparsers.add_parser(
        "control",
        help="Fit frozen controls for intrinsic answer-ending preference, evaluate paired evidence states.",
    )
    action.add_argument("--models", nargs="+", choices=("qwen", "llama"), default=("qwen", "llama"))
    action.add_argument("--root", type=Path, default=cal.HERE)
    action.add_argument("--out", type=Path, default=cal.HERE / "boundary-identity")
    action.add_argument("--boot", type=int, default=2000)
    action.add_argument(
        "--frozen-identity",
        nargs="*",
        type=Path,
        default=[],
        help="Previously fitted checkpoint identity heads to reuse without refitting",
    )

    action = subparsers.add_parser(
        "ablate", help="Separate the no-passage content and stopping controls on the original targets."
    )
    action.add_argument("--root", type=Path, default=cal.HERE)
    action.add_argument("--out", type=Path, default=cal.HERE / "boundary-identity/ablation.csv")
    action.add_argument("--heads", type=Path, default=cal.HERE / "boundary-identity/heads.json")
    action.add_argument("--models", nargs="+", choices=("qwen", "llama"), default=("qwen", "llama"))
    action.add_argument("--boot", type=int, default=2000)

    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate_boundary(args)
    elif args.command == "control":
        fit_identity_controls(args)
    elif args.command == "ablate":
        ablate_controls(args)


if __name__ == "__main__":
    main()
