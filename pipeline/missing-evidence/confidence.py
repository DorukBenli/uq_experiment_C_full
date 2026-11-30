"""Assess correctness probabilities and calibration under source withdrawal."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
EARLIER = HERE.parent / "error-detection"
sys.path.insert(0, str(EARLIER))

from analyze import OUTCOMES, apply_detector, bootstrap_weights
from evidence_analyze import COMPONENTS, UNGUIDED, load

# Score fixed answers under paired availability using frozen retrieval and GPU logs

RATES = (0, 0.25, 0.5, 0.75, 1)


CONTEXT = ["ctx_" + k for k in COMPONENTS]


STRENGTH = ["retrieval_cosine", "retrieval_margin"]


INTERACTIONS = ["cosine_x_" + k for k in ("lift_lp", "lift_verify", "contains", "overlap")]


FEATURES = UNGUIDED + CONTEXT


FROZEN = {"closed": "closed", "intact": "retrieved", "intact_strength": "retrieved_strength"}


CONTRASTS = [
    ("mixed_strength", "intact_strength"),
    ("mixed", "intact"),
    ("mixed_strength", "mixed"),
    ("mixed_interactions", "mixed_strength"),
    ("mixed_strength", "fixed_average"),
    ("mixed_strength", "closed"),
    ("intact_strength", "closed"),
    ("intact", "closed"),
    ("mixed", "closed"),
    ("mixed_interactions", "closed"),
    ("fixed_average", "closed"),
]


def records(path):
    with path.open(encoding="utf8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def extra_cache(model, earlier, scores):
    cache = {}
    for path in (earlier / "outputs" / f"{model}-squad-top1.jsonl", scores / f"{model}.jsonl"):
        if not path.exists():
            continue
        for row in records(path):
            key = row["uid"], row["passage_hash"]
            if row["model"] != model or key in cache:
                raise ValueError(f"Unexpected model or duplicate extra score in {path}: {key}")
            cache[key] = row
    return cache


def pair_cohort(model, split, earlier, corpus, extras):
    path = earlier / "outputs" / f"evidence-{model}-{split}.jsonl"
    original = load(path)
    original["no_replay"] = ~np.isfinite(original.none_mean_lp)
    if original.real_passage_hash.duplicated().any() or len(original) != 512:
        raise ValueError(f"Expected 512 distinct source passages in {path}")
    views = []
    for removed, directory in ((False, earlier / "retrieval"), (True, corpus)):
        manifest = records(directory / f"{split}.index.jsonl")
        index = {r["uid"]: r for r in manifest}
        if len(index) != len(manifest) or set(index) != set(original.uid):
            raise ValueError(f"Invalid manifest coverage for {split}")
        context = []
        for row in original.to_dict("records"):
            uid = row["uid"]
            m = index[uid]
            if (
                m["question_hash"] != digest(row["question"])
                or m["support_hash"] != row["real_passage_hash"]
                or m["decoy_hash"] != row["decoy_passage_hash"]
                or m["group"] != row["evidence_group"]
            ):
                raise ValueError(f"Question or passage identity changed at {uid}")
            passage = m["passage_hash"]
            if removed and passage == m["support_hash"]:
                raise ValueError(f"Support survived deletion at {uid}")
            if passage in (m["support_hash"], m["decoy_hash"]):
                prefix = "real_" if passage == m["support_hash"] else "decoy_"
                values = {k: row[prefix + k] for k in COMPONENTS}
            else:
                extra = extras[uid, passage]
                if extra["answer_hash"] != digest(row["answer"]):
                    raise ValueError(f"Answer changed at {uid}")
                values = {k: extra[k] for k in COMPONENTS}
            context.append(
                dict(
                    **{"ctx_" + k: v for k, v in values.items()},
                    retrieval_cosine=m["cosine"],
                    retrieval_margin=m["margin"],
                    retrieved_hash=passage,
                )
            )
        d = pd.concat([original, pd.DataFrame(context)], axis=1)
        d["cosine_x_lift_lp"] = d.retrieval_cosine * (d.ctx_mean_lp - d.none_mean_lp)
        d["cosine_x_lift_verify"] = d.retrieval_cosine * (d.ctx_verify - d.none_verify)
        d["cosine_x_contains"] = d.retrieval_cosine * d.ctx_contains
        d["cosine_x_overlap"] = d.retrieval_cosine * d.ctx_overlap
        if not np.isfinite(d[STRENGTH].to_numpy()).all():
            raise ValueError("Missing retrieval strength")
        views.append(d)
    return tuple(views)


def fit_mixed(views, label, features):
    both = pd.concat(views, ignore_index=True)
    x = both[features].astype(float)
    med = x.median().fillna(0)
    x = x.fillna(med)
    scale = StandardScaler().fit(x)
    fit = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    fit.fit(scale.transform(x), both[label], sample_weight=np.full(len(x), 0.5))
    params = dict(
        features=features,
        median=med.tolist(),
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coef=fit.coef_[0].tolist(),
        intercept=float(fit.intercept_[0]),
    )
    np.testing.assert_allclose(
        apply_detector(both, params), fit.predict_proba(scale.transform(x))[:, 1], atol=1e-12, rtol=1e-12
    )
    return params


def auc_mixed(y, p_positive, p_negative, weights):
    """For each draw, weighted Mann-Whitney probability with independent state per query."""
    p = np.where(y == 1, p_positive, p_negative)
    order = np.argsort(p, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(p[order]) != 0])
    y_sorted = y[order]
    auc = []
    for chunk in np.array_split(weights, max(1, len(weights) // 128)):
        w = chunk[:, order]
        positive = np.add.reduceat(w * y_sorted, starts, axis=1)
        negative = np.add.reduceat(w * (1 - y_sorted), starts, axis=1)
        total_pairs = positive.sum(axis=1) * negative.sum(axis=1)
        wins = (positive * (np.cumsum(negative, axis=1) - 0.5 * negative)).sum(axis=1)
        auc.append(np.divide(wins, total_pairs, out=np.full(len(wins), np.nan), where=total_pairs > 0))
    return np.concatenate(auc)


def mixture_metrics(y, predictions, weights):
    n = weights.sum(axis=1)
    losses = [(weights @ ((y - p) ** 2)) / n for p in predictions]
    pp, pr, rp, rr = [auc_mixed(y, p, q, weights) for p in predictions for q in predictions]
    return {
        r: {
            "brier": (1 - r) * losses[0] + r * losses[1],
            "auroc": (1 - r) ** 2 * pp + r * (1 - r) * (pr + rp) + r**2 * rr,
        }
        for r in RATES
    }


def stats(array):
    lower, upper = np.nanquantile(array[1:], [0.025, 0.975])
    return dict(
        estimate=float(array[0]), lo=float(lower), hi=float(upper), valid_boot=int(np.isfinite(array[1:]).sum())
    )


def evaluate_calibration(args):
    frozen = json.loads((args.earlier / "retrieval/answer-confidence/coefficients.json").read_text())
    archived = pd.read_csv(args.earlier / "retrieval/answer-confidence/predictions.csv.gz")
    archived = archived.set_index(["model", "split", "label", "method", "uid"]).sort_index()
    tables = {
        k: []
        for k in (
            "metrics",
            "contrasts",
            "crossings",
            "availability",
            "state_effects",
            "predictions",
            "integrity",
        )
    }
    trained = {}
    for model in args.models:
        extras = extra_cache(model, args.earlier, args.scores)
        source = pair_cohort(model, "sciq_train", args.earlier, args.corpus, extras)
        destinations = {s: pair_cohort(model, s, args.earlier, args.corpus, extras) for s in args.splits}
        for split, views in destinations.items():
            if (
                views[0].question_key.isin(source[0].question_key).any()
                or views[0].real_passage_hash.isin(source[0].real_passage_hash).any()
            ):
                raise ValueError(f"SciQ training overlaps {split}")
        for label in OUTCOMES:
            models = {key: frozen[model + "_" + label][method] for key, method in FROZEN.items()}
            for name, features in (
                ("mixed", FEATURES),
                ("mixed_strength", FEATURES + STRENGTH),
                ("mixed_interactions", FEATURES + STRENGTH + INTERACTIONS),
            ):
                models[name] = fit_mixed(source, label, features)
            trained[model + "_" + label] = models
            for split, views in destinations.items():
                intact, removed = views
                y = intact[label].to_numpy(int)
                uid = intact.uid.tolist()
                same = (intact.retrieved_hash == removed.retrieved_hash).to_numpy()
                weights = bootstrap_weights(intact.evidence_group, args.boot)
                base = dict(
                    model=model,
                    split=split,
                    label=label,
                    n=len(y),
                    correct=int(y.sum()),
                    groups=intact.evidence_group.nunique(),
                )
                estim = {}
                forecasts = {
                    m: tuple(apply_detector(frame, params) for frame in views) for m, params in models.items()
                }
                forecasts["fixed_average"] = tuple(
                    (a + b) / 2 for a, b in zip(forecasts["closed"], forecasts["intact_strength"])
                )
                for method, (p0, p1) in forecasts.items():
                    if method in FROZEN:
                        old = archived.loc[(model, split, label, FROZEN[method]), :].reindex(uid)
                        np.testing.assert_array_equal(old.y, y)
                        deviation = float(np.max(np.abs(p0 - old.p.to_numpy())))
                        if deviation > 2e-12:
                            raise ValueError(f"Archived intact predictions changed: {deviation}")
                        tables["integrity"].append(dict(**base, method=method, archived_max_diff=deviation))
                    estim[method] = mixture_metrics(y, (p0, p1), weights)
                    for rate, metrics in estim[method].items():
                        for metric, val in metrics.items():
                            tables["metrics"].append(
                                dict(**base, method=method, removed_rate=rate, metric=metric, **stats(val))
                            )
                    for metric in ("auroc", "brier"):
                        val = estim[method][1][metric] - estim[method][0][metric]
                        tables["state_effects"].append(dict(**base, method=method, metric=metric, **stats(val)))
                    group_changes = {}
                    for subset, mask in (
                        ("all", np.ones(len(y), dtype=bool)),
                        ("correct", y == 1),
                        ("incorrect", y == 0),
                        ("same_passage", same),
                        ("changed_passage", ~same),
                    ):
                        diff = p1[mask] - p0[mask]
                        if not len(diff):
                            continue
                        subgroup_weights = weights[:, mask]
                        totals = subgroup_weights.sum(axis=1)
                        averages = np.divide(
                            subgroup_weights @ diff, totals, out=np.full(len(totals), np.nan), where=totals > 0
                        )
                        group_changes[subset] = averages
                        summary = stats(averages)
                        tables["availability"].append(
                            dict(
                                **base,
                                method=method,
                                subset=subset,
                                subset_n=len(diff),
                                intact_mean=p0[mask].mean(),
                                removed_mean=p1[mask].mean(),
                                change=diff.mean(),
                                change_lo=summary["lo"],
                                change_hi=summary["hi"],
                                avg_abs_change=np.abs(diff).mean(),
                                abs_change_gt_10=np.mean(np.abs(diff) > 0.1),
                                confidence_drops_gt_10=np.mean(diff < -0.1),
                                confidence_rises_gt_10=np.mean(diff > 0.1),
                            )
                        )
                    separation = group_changes["correct"] - group_changes["incorrect"]
                    tables["state_effects"].append(
                        dict(
                            **base,
                            method=method,
                            metric="mean_correct_minus_mean_incorrect",
                            **stats(separation),
                        )
                    )
                    tables["predictions"].extend(
                        dict(
                            model=model,
                            split=split,
                            label=label,
                            method=method,
                            uid=u,
                            group=g,
                            y=yy,
                            same_passage=s,
                            p_intact=a,
                            p_removed=b,
                        )
                        for u, g, yy, s, a, b in zip(uid, intact.evidence_group, y, same, p0, p1)
                    )
                for first, second in CONTRASTS:
                    for rate in RATES:
                        for metric in ("auroc", "brier"):
                            difference = estim[first][rate][metric] - estim[second][rate][metric]
                            tables["contrasts"].append(
                                dict(
                                    **base,
                                    method=first,
                                    reference=second,
                                    removed_rate=rate,
                                    metric=metric,
                                    **stats(difference),
                                )
                            )
                    d0 = estim[first][0]["brier"][0] - estim[second][0]["brier"][0]
                    d1 = estim[first][1]["brier"][0] - estim[second][1]["brier"][0]
                    cross = -d0 / (d1 - d0) if d0 * d1 < 0 else np.nan
                    tables["crossings"].append(
                        dict(
                            **base,
                            method=first,
                            reference=second,
                            delta_intact=d0,
                            delta_removed=d1,
                            crossing_rate=cross,
                        )
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        ext = ".csv.gz" if name == "predictions" else ".csv"
        pd.DataFrame(rows).to_csv(args.out / (name + ext), index=False)
    (args.out / "heads.json").write_text(json.dumps(trained, indent=2), encoding="utf8")


# Exact Brier sensitivity to selective source removal on a fixed cohort

SELECTIVE_PAIRS = [("intact_strength", "closed"), ("mixed_strength", "intact_strength")]


def selective_curves(baseline, change, margin, uid):
    """Enumerate the attainable Brier difference extrema at each missing count."""
    n = len(uid)
    result = {"uniform": baseline + np.arange(n + 1) / n * np.mean(change)}
    for name, rank in [
        ("largest_difference", -change),
        ("smallest_difference", change),
        ("lowest_margin", margin),
        ("highest_margin", -margin),
    ]:
        indices = np.lexsort((uid, rank))
        result[name] = baseline + np.r_[0.0, np.cumsum(change[indices])] / n
    lower, upper = result["smallest_difference"], result["largest_difference"]
    for curve in result.values():
        if ((curve < lower - 1e-12) | (curve > upper + 1e-12)).any():
            raise ValueError("Selective curve escaped its exact finite-sample bounds")
        np.testing.assert_allclose(curve[[0, -1]], [baseline, baseline + np.mean(change)], atol=1e-12)
    return result


def analyze_selective_removal(args):
    data = pd.read_csv(args.predictions)
    rows, crossings = [], []
    for (model, split, label), frame in data.groupby(["model", "split", "label"]):
        with (args.present / (split + ".index.jsonl")).open(encoding="utf8") as f:
            margins = {r["uid"]: r["margin"] for r in map(json.loads, f)}
        for method, reference in SELECTIVE_PAIRS:
            first = frame[frame.method == method].set_index("uid").sort_index()
            ref = frame[frame.method == reference].set_index("uid").reindex(first.index)
            np.testing.assert_array_equal(first.y, ref.y)
            uid = first.index.to_numpy(str)
            margin = np.array([margins[u] for u in uid])
            y = first.y.to_numpy(float)
            diff_intact = (first.p_intact - y) ** 2 - (ref.p_intact - y) ** 2
            diff_removed = (first.p_removed - y) ** 2 - (ref.p_removed - y) ** 2
            curves = selective_curves(diff_intact.mean(), (diff_removed - diff_intact).to_numpy(), margin, uid)
            for policy, arr in curves.items():
                base = dict(
                    model=model,
                    split=split,
                    label=label,
                    method=method,
                    reference=reference,
                    mechanism=policy,
                    n=len(uid),
                )
                rows.extend(
                    dict(**base, count=k, fraction=k / len(uid), delta_brier=v) for k, v in enumerate(arr)
                )
                # For the verifier versus closed, crossing means reaching parity or becoming worse.
                if reference == "closed":
                    crossings_n = np.flatnonzero(arr >= 0)
                    stop = int(crossings_n[0]) if len(crossings_n) else None
                    crossings.append(
                        dict(
                            **base, first_at_or_above=stop, first_rate=None if stop is None else stop / len(uid)
                        )
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "curves.csv.gz", index=False)
    pd.DataFrame(crossings).to_csv(args.out / "crossings.csv", index=False)
    d = pd.DataFrame(rows)
    d[d.fraction.isin([0.25, 0.5, 0.75])].to_csv(args.out / "summary.csv", index=False)


# Measure changes in confidence spread on fixed queries without correctness labels


def summaries(p, weights):
    mass = weights.sum(1)
    mean = weights @ p / mass
    sd = np.sqrt(np.maximum(0, weights @ p**2 / mass - mean**2))
    order = np.argsort(p, kind="stable")
    cumulative = weights[:, order].cumsum(1)
    values = p[order]

    def quantile(q):
        place = (mass - 1) * q
        lower = np.floor(place).astype(int)
        upper = np.ceil(place).astype(int)
        a = values[(cumulative <= lower[:, None]).sum(1)]
        b = values[(cumulative <= upper[:, None]).sum(1)]
        return a + (place - lower) * (b - a)

    return {"mean": mean, "sd": sd, "iqr": quantile(0.75) - quantile(0.25)}


def analyze_spread():
    data = pd.read_csv(
        HERE / "calibration/predictions.csv.gz",
        usecols=["model", "split", "method", "label", "uid", "group", "p_intact", "p_removed"],
    )
    rows = []
    for (model, split, head), d in data[data.method == "intact_strength"].groupby(["model", "split", "label"]):
        if d.uid.duplicated().any():
            raise ValueError("Non-unique questions")
        a, b = d.p_intact.to_numpy(), d.p_removed.to_numpy()
        w = bootstrap_weights(d.group, 2000)
        sa, sb = summaries(a, w), summaries(b, w)
        np.testing.assert_allclose(sa["iqr"][0], np.diff(np.quantile(a, [0.25, 0.75]))[0], atol=1e-12)
        for metric in sa:
            change = sb[metric] - sa[metric]
            lo, hi = np.quantile(change[1:], [0.025, 0.975])
            rows.append(
                dict(
                    model=model,
                    split=split,
                    head=head,
                    metric=metric,
                    intact=sa[metric][0],
                    removed=sb[metric][0],
                    change=change[0],
                    lo=lo,
                    hi=hi,
                )
            )
        drift = w @ np.abs(a - b) / w.sum(1)
        lo, hi = np.quantile(drift[1:], [0.025, 0.975])
        rows.append(
            dict(
                model=model,
                split=split,
                head=head,
                metric="mean_abs_paired_drift",
                intact=np.nan,
                removed=np.nan,
                change=drift[0],
                lo=lo,
                hi=hi,
            )
        )
    pd.DataFrame(rows).to_csv(HERE / "calibration/unlabeled-monitor.csv", index=False)


# Account for a change in Brier loss at fixed answer correctness, without binning


def components(y, p, w):
    total = w.sum(axis=1)

    def mean(v):
        return (w @ v) / total

    prevalence = mean(y)
    p_mean = mean(p)
    variance = mean(p * p) - p_mean * p_mean
    covariance = mean(p * y) - p_mean * prevalence
    brier = mean((y - p) ** 2)
    bias = (p_mean - prevalence) ** 2
    np.testing.assert_allclose(
        prevalence * (1 - prevalence) + bias + variance - 2 * covariance, brier, atol=1e-12
    )
    return {
        "squared_mean_bias": bias,
        "forecast_variance": variance,
        "minus_two_covariance": -2 * covariance,
        "brier": brier,
        "discrimination_slope": covariance / (prevalence * (1 - prevalence)),
    }


def analyze_brier_decomposition():
    root = Path(__file__).resolve().parent
    data = pd.read_csv(root / "calibration/predictions.csv.gz")
    data = data[(data.label == "exact") & (data.method == "intact_strength")]
    binary = pd.read_csv(root / "boolq/results/predictions.csv.gz")
    binary = binary.rename(columns={"correct": "y", "intact_intact": "p_intact", "intact_removed": "p_removed"})
    binary["split"], binary["group"] = "boolq", binary.uid
    rows = []
    for (name, split), frame in pd.concat([data, binary], ignore_index=True).groupby(["model", "split"]):
        y = frame.y.to_numpy(dtype=float)
        w = bootstrap_weights(frame.group.to_numpy(), 2000)
        a = components(y, frame.p_intact.to_numpy(), w)
        b = components(y, frame.p_removed.to_numpy(), w)
        for metric in a:
            rows.append(
                dict(
                    model=name,
                    split=split,
                    metric=metric,
                    n=len(y),
                    intact=a[metric][0],
                    removed=b[metric][0],
                    **stats(b[metric] - a[metric]),
                )
            )
    pd.DataFrame(rows).to_csv(root / "brier-components.csv", index=False)


# Calibrate answer-aware evidence judgments and compare to strong paired controls

STATUS_FEATURES = FEATURES + STRENGTH


RELATION = ["support_unknown", "contradict_unknown"]


STATUS_HEADS = {
    "base": STATUS_FEATURES,
    "question": STATUS_FEATURES + ["sufficiency"],
    "relation": STATUS_FEATURES + RELATION,
    "combined": STATUS_FEATURES + ["sufficiency"] + RELATION,
}


STATUS_CONTRASTS = [
    ("combined", "question"),
    ("combined", "base"),
    ("question", "base"),
    ("relation", "base"),
    ("combined", "relation"),
    ("settled_gate", "base"),
]


def attach_status(views, scores, model):
    result = []
    for state, frame in zip(("present", "removed"), views):
        output = frame.copy()
        cols = []
        for row in frame.itertuples():
            key = row.uid, row.retrieved_hash
            record = scores[key]
            if (
                state not in record["states"]
                or record["model"] != model
                or record["answer_hash"] != digest(row.answer)
            ):
                raise ValueError(f"Status scores do not match {key}")
            cols.append([record[k] for k in ["sufficiency"] + RELATION])
        output[["sufficiency"] + RELATION] = np.array(cols)
        result.append(output)
    return result


def evaluate_status(root, model, boot):
    prior = root.parent / "error-detection"
    extras = extra_cache(model, prior, root / "scores")
    with gzip.open(root / "scores" / f"{model}-status.jsonl.gz", "rt", encoding="utf8") as stream:
        records = [json.loads(line) for line in stream]
    scores = {(r["uid"], r["passage_hash"]): r for r in records}
    if len(scores) != len(records):
        raise ValueError("Duplicated status records.")
    frames = {
        split: attach_status(pair_cohort(model, split, prior, root / "corpus", extras), scores, model)
        for split in ("sciq_train", "sciq_test", "squad_val")
    }
    if len(scores) != sum(
        len(set(zip(frame[0].uid, frame[0].retrieved_hash)) | set(zip(frame[1].uid, frame[1].retrieved_hash)))
        for frame in frames.values()
    ):
        raise ValueError("Status cohort differs from manifest")
    frozen = json.loads((prior / "retrieval/answer-confidence/coefficients.json").read_text())
    out = {k: [] for k in ("metrics", "comparisons", "sufficiency", "predictions")}
    heads = {}
    for label in OUTCOMES:
        params = {h: fit_mixed(frames["sciq_train"], label, features) for h, features in STATUS_HEADS.items()}
        heads[model + "_" + label] = params
        prior_heads = frozen[model + "_" + label]
        for split in ("sciq_test", "squad_val"):
            views = frames[split]
            intact = views[0]
            y = intact[label].to_numpy(int)
            w = bootstrap_weights(intact.evidence_group, boot)
            predictions = {head: tuple(apply_detector(v, p) for v in views) for head, p in params.items()}
            gated = []
            for v in views:
                settles = expit(logsumexp(v[RELATION].to_numpy(), axis=1))
                p1 = apply_detector(v, prior_heads["retrieved_strength"])
                p0 = apply_detector(v, prior_heads["closed"])
                gated.append(settles * p1 + (1 - settles) * p0)
            predictions["settled_gate"] = tuple(gated)
            estimates = {h: mixture_metrics(y, pred, w) for h, pred in predictions.items()}
            base = dict(model=model, split=split, label=label, n=len(y), positives=int(y.sum()))
            for h, estimates_by_rate in estimates.items():
                for rate, metrics in estimates_by_rate.items():
                    for metric, array in metrics.items():
                        out["metrics"].append(dict(**base, method=h, rate=rate, metric=metric, **stats(array)))
                p0, p1 = predictions[h]
                out["predictions"].extend(
                    dict(**base, method=h, uid=uid, y=int(yi), present=pa, removed=pb)
                    for uid, yi, pa, pb in zip(intact.uid, y, p0, p1)
                )
            for new, old in STATUS_CONTRASTS:
                for rate, metrics in estimates[new].items():
                    for metric, arr in metrics.items():
                        out["comparisons"].append(
                            dict(
                                **base,
                                method=new,
                                reference=old,
                                rate=rate,
                                metric=metric,
                                **stats(arr - estimates[old][rate][metric]),
                            )
                        )
            if label == "exact":
                official = (intact.real_passage_hash == intact.retrieved_hash).to_numpy(int)
                for name, col in (
                    ("sufficiency", "sufficiency"),
                    ("cosine", "retrieval_cosine"),
                    ("margin", "retrieval_margin"),
                ):
                    values = intact[col].to_numpy()
                    result = auc_mixed(official, values, values, w)
                    out["sufficiency"].append(
                        dict(
                            model=model,
                            split=split,
                            method=name,
                            n=len(values),
                            hits=int(official.sum()),
                            **stats(result),
                        )
                    )
    return out, heads


def analyze_status(args):
    dest = args.out or args.root / "status"
    dest.mkdir(parents=True, exist_ok=True)
    outputs, heads = {}, {}
    for model in args.models:
        rows, params = evaluate_status(args.root, model, args.boot)
        for name, table in rows.items():
            outputs.setdefault(name, []).extend(table)
        heads.update(params)
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_csv(dest / (name + (".csv.gz" if name == "predictions" else ".csv")), index=False)
    (dest / "heads.json").write_text(json.dumps(heads, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    action = subparsers.add_parser(
        "calibrate", help="Score fixed answers under paired availability using frozen retrieval and GPU logs."
    )
    action.add_argument("--earlier", type=Path, default=EARLIER)
    action.add_argument("--corpus", type=Path, default=HERE / "corpus")
    action.add_argument("--scores", type=Path, default=HERE / "scores")
    action.add_argument("--out", type=Path, default=HERE / "calibration")
    action.add_argument("--models", nargs="+", choices=("qwen", "llama"), default=("qwen", "llama"))
    action.add_argument(
        "--splits", nargs="+", choices=("sciq_test", "squad_val"), default=("sciq_test", "squad_val")
    )
    action.add_argument("--boot", type=int, default=2000)

    action = subparsers.add_parser(
        "selective-removal", help="Exact Brier sensitivity to selective source removal on a fixed cohort."
    )
    action.add_argument("--predictions", type=Path, default=HERE / "calibration/predictions.csv.gz")
    action.add_argument("--present", type=Path, default=HERE.parent / "error-detection/retrieval")
    action.add_argument("--out", type=Path, default=HERE / "sensitivity")

    subparsers.add_parser(
        "spread", help="Measure changes in confidence spread on fixed queries without correctness labels."
    )

    subparsers.add_parser(
        "brier", help="Account for a change in Brier loss at fixed answer correctness, without binning."
    )

    action = subparsers.add_parser(
        "status", help="Calibrate answer-aware evidence judgments and compare to strong paired controls."
    )
    action.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    action.add_argument("--boot", type=int, default=2000)
    action.add_argument("--models", nargs="+", default=["qwen", "llama"])
    action.add_argument("--out", type=Path)

    args = parser.parse_args()
    if args.command == "calibrate":
        evaluate_calibration(args)
    elif args.command == "selective-removal":
        analyze_selective_removal(args)
    elif args.command == "spread":
        analyze_spread()
    elif args.command == "brier":
        analyze_brier_decomposition()
    elif args.command == "status":
        analyze_status(args)


if __name__ == "__main__":
    main()
