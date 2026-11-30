"""Estimate designated-source withdrawal prevalence from unlabeled batches."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = ROOT.parent / "error-detection"

# Estimate source disappearance from a batch of retrieval margins

RATES = (0.0, 0.25, 0.50, 0.75, 1.0)


def load(split):
    def read(path):
        with path.open(encoding="utf8") as stream:
            return [json.loads(line) for line in stream]

    intact = read(PRIOR / "retrieval" / f"{split}.index.jsonl")
    removed = {r["uid"]: r for r in read(ROOT / "corpus" / f"{split}.index.jsonl")}
    rows = []
    for row in intact:
        peer = removed[row["uid"]]
        if (row["support_hash"], row["question_hash"], row["group"]) != (
            peer["support_hash"],
            peer["question_hash"],
            peer["group"],
        ):
            raise ValueError("Question identity mismatch")
        rows.append(dict(uid=row["uid"], group=row["group"], intact=row["margin"], removed=peer["margin"]))
    assert len(rows) == len(removed) == len({r["uid"] for r in rows}) == 512
    return pd.DataFrame(rows).sort_values("uid")


def estimate(observed, intact_anchor_mean, removed_anchor_mean):
    observed = np.asarray(observed, dtype=float)
    gap = removed_anchor_mean - intact_anchor_mean
    if gap == 0:
        raise ValueError("Unidentifiable zero difference between calibration means")
    return (observed.mean(axis=-1) - intact_anchor_mean) / gap


def assigned_batch(n, rate_index, split, seed):
    k = int(np.floor(n * RATES[rate_index] + 0.5))
    if k in (0, n):
        return k / n, np.full((1, n), k == n)
    rng = np.random.default_rng(np.random.SeedSequence([734100, seed, int(split == "squad_val"), rate_index]))
    order = rng.random((500, n))
    thresholds = np.partition(order, kth=k - 1, axis=1)[:, k - 1]
    masks = order <= thresholds[:, None]
    assert (masks.sum(axis=1) == k).all()
    return k / n, masks


def simulate(anchors, target, design, split, seed, outputs, records):
    a = anchors.intact.mean()
    b = anchors.removed.mean()
    base = dict(
        calibration=design,
        dataset=split,
        seed=seed,
        n_anchor=len(anchors),
        n_target=len(target),
        anchor_groups=anchors.group.nunique(),
        target_groups=target.group.nunique(),
    )
    outputs.append(
        dict(
            **base,
            anchor_intact=a,
            anchor_removed=b,
            target_intact=target.intact.mean(),
            target_removed=target.removed.mean(),
        )
    )
    for index, rate in enumerate(RATES):
        intact, removed = target.intact.to_numpy(), target.removed.to_numpy()
        actual, masks = assigned_batch(len(target), index, split, seed)
        observed = np.where(masks, removed, intact)
        raw = estimate(observed, a, b)
        for name, p in (
            ("raw", raw),
            ("clipped", np.clip(raw, 0, 1)),
            ("constant_half", np.full_like(raw, 0.5)),
        ):
            records.append(
                dict(
                    **base,
                    nominal=rate,
                    actual=actual,
                    method=name,
                    mean_est=float(p.mean()),
                    bias=float((p - actual).mean()),
                    mae=float(np.abs(p - actual).mean()),
                    outside=float(((p < 0) | (p > 1)).mean()),
                    min_est=float(p.min()),
                    max_est=float(p.max()),
                )
            )


def analyze_margins(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = load("sciq_train")
    endpoints, rows = [], []
    for split in ("sciq_test", "squad_val"):
        cohort = load(split)
        assert not set(source.group) & set(cohort.group)
        simulate(source, cohort, "sciq_train", split, 0, endpoints, rows)
        groups = sorted(set(cohort.group))
        for seed in range(830100, 830120):
            order = np.random.default_rng(seed).permutation(groups)
            anchor_group = set(order[: len(order) // 2])
            is_anchor = cohort.group.isin(anchor_group)
            assert not set(cohort[is_anchor].group) & set(cohort[~is_anchor].group)
            simulate(cohort[is_anchor], cohort[~is_anchor], "same_domain", split, seed, endpoints, rows)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(endpoints).to_csv(out / "endpoint-means.csv", index=False)
    detail = pd.DataFrame(rows)
    detail.to_csv(out / "by-split.csv", index=False)
    cols = ["mean_est", "actual", "bias", "mae", "outside"]
    rates = detail.groupby(["calibration", "dataset", "method", "nominal"], as_index=False)[cols].mean()
    rates.to_csv(out / "by-rate.csv", index=False)
    overall = rates.groupby(["calibration", "dataset", "method"], as_index=False)[cols].mean()
    overall.to_csv(out / "overall.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 4.4), sharex=True, sharey=True, constrained_layout=True)
    colors = {"sciq_train": "#0b6488", "same_domain": "#c05420"}
    for ax, (split, title) in zip(axes, (("sciq_test", "SciQ test"), ("squad_val", "SQuAD validation"))):
        ax.plot([0, 1], [0, 1], "--", color="0.4", lw=1.2, label="Exact rate")
        subset = rates[(rates.dataset == split) & (rates.method == "clipped")]
        for calibration, name, marker in (
            ("sciq_train", "SciQ training anchors", "o"),
            ("same_domain", "Same-domain anchors", "s"),
        ):
            d = subset[subset.calibration == calibration]
            ax.plot(
                d.actual,
                d.mean_est,
                lw=1.65,
                marker=marker,
                ms=5.5,
                mfc="white",
                color=colors[calibration],
                label=name,
            )
        ax.set(
            xticks=RATES,
            yticks=RATES,
            xlim=(-0.035, 1.035),
            ylim=(-0.035, 1.035),
            title=title,
            xlabel="Actual fraction withheld",
        )
        ax.grid(alpha=0.18)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Estimated fraction withheld")
    axes[1].legend(loc="lower right", fontsize=8, framealpha=0.94)
    figure.savefig(out / "monitor.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(overall.to_string(index=False))


# Compare semantic and lexical source-loss quantifiers on identical target batches


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def cohorts():
    names = ("sciq_train", "sciq_test", "squad_val")
    data = {name: load(name).set_index("uid", drop=False) for name in names}
    for model in ("qwen", "llama"):
        path = ROOT / "scores" / f"{model}-status.jsonl.gz"
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf8"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Checkpoint data checksum failed for {model}")
        records = read(path)
        assert all(r["model"] == model for r in records)
        for name in names:
            d = data[name]
            for state, original in (("intact", "present"), ("removed", "removed")):
                src = PRIOR / "retrieval" if state == "intact" else ROOT / "corpus"
                keys = {r["uid"]: r["passage_hash"] for r in read(src / f"{name}.index.jsonl")}
                lookup = {}
                for row in records:
                    if row["dataset"] == name and original in row["states"]:
                        uid = row["uid"]
                        if row["passage_hash"] != keys[uid] or uid in lookup:
                            raise ValueError(f"Invalid passage status for {uid}")
                        lookup[uid] = row["sufficiency"]
                assert set(lookup) == set(d.index)
                d[f"{state}_{model}"] = [lookup[uid] for uid in d.index]
    return data


def compare(anchors, target, design, split, seed, endpoints, detail):
    key = dict(calibration=design, dataset=split, seed=seed, n=len(target))
    methods = (("margin", ""), ("qwen_sufficiency", "_qwen"), ("llama_sufficiency", "_llama"))
    for signal, suffix in methods:
        endpoints.append(
            dict(
                **key,
                signal=signal,
                anchor_intact=anchors["intact" + suffix].mean(),
                anchor_removed=anchors["removed" + suffix].mean(),
                target_intact=target["intact" + suffix].mean(),
                target_removed=target["removed" + suffix].mean(),
            )
        )
    for ri, nominal in enumerate(RATES):
        actual, mask = assigned_batch(len(target), ri, split, seed)
        margin_errors = {}
        for signal, suffix in methods:
            intact = "intact" + suffix
            removed = "removed" + suffix
            observed = np.where(mask, target[removed].to_numpy(), target[intact].to_numpy())
            raw = estimate(observed, anchors[intact].mean(), anchors[removed].mean())
            for rule, p in (("raw", raw), ("clipped", np.clip(raw, 0, 1))):
                errors = np.abs(p - actual)
                if signal == "margin":
                    margin_errors[rule] = errors
                pair = errors - margin_errors[rule]
                detail.append(
                    dict(
                        **key,
                        signal=signal,
                        nominal=nominal,
                        actual=actual,
                        method=rule,
                        mean_est=p.mean(),
                        mae=errors.mean(),
                        bias=(p - actual).mean(),
                        outside=((p < 0) | (p > 1)).mean(),
                        paired_mae_difference=pair.mean(),
                        fraction_less_error=(pair < -1e-12).mean(),
                        fixed_half_mae=abs(0.5 - actual),
                    )
                )


def analyze_sufficiency():
    data = cohorts()
    endpoints, observations = [], []
    for name in ("sciq_test", "squad_val"):
        d = data[name]
        compare(data["sciq_train"], d, "sciq_train", name, 0, endpoints, observations)
        groups = sorted(set(d.group))
        for seed in range(830100, 830120):
            ids = np.random.default_rng(seed).permutation(groups)[: len(groups) // 2]
            use = d.group.isin(ids)
            compare(d[use], d[~use], "same_domain", name, seed, endpoints, observations)
    detail = pd.DataFrame(observations)
    order = ["calibration", "dataset", "seed", "nominal", "method"]
    original = pd.read_csv(HERE / "by-split.csv")
    ref = original[original.method != "constant_half"].set_index(order).sort_index()
    repeat = detail[detail.signal == "margin"].set_index(order).sort_index()
    assert ref.index.equals(repeat.index)
    np.testing.assert_allclose(ref[["mean_est", "mae"]], repeat[["mean_est", "mae"]], atol=1e-12, rtol=0)
    detail.to_csv(HERE / "semantic-by-split.csv", index=False)
    pd.DataFrame(endpoints).to_csv(HERE / "semantic-endpoints.csv", index=False)
    scale = [
        "actual",
        "mean_est",
        "mae",
        "bias",
        "outside",
        "paired_mae_difference",
        "fraction_less_error",
        "fixed_half_mae",
    ]
    group = ["calibration", "dataset", "method", "signal"]
    rates = detail.groupby(group + ["nominal"], as_index=False)[scale].mean()
    rates.to_csv(HERE / "semantic-by-rate.csv", index=False)
    overall = rates.groupby(group, as_index=False)[scale].mean()
    overall.to_csv(HERE / "semantic-overall.csv", index=False)
    print(overall[overall.method == "clipped"].to_string(index=False))


# Apply the prespecified margin-only batch monitor to independent BoolQ data


def analyze_boolq(path):
    metadata = json.loads(path.with_name(path.name + ".meta.json").read_text(encoding="utf8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("BoolQ artifact checksum mismatch")
    with gzip.open(path, "rt", encoding="utf8") as stream:
        rows = []
        for line in stream:
            r = json.loads(line)
            rows.append(
                dict(
                    uid=r["uid"],
                    split=r["split"],
                    group=r["source_hash"],
                    question_hash=r["question_hash"],
                    intact=r["intact_gap"],
                    removed=r["removed_gap"],
                )
            )
    d = pd.DataFrame(rows).sort_values("uid")
    for column in ("uid", "group", "question_hash"):
        if d[column].duplicated().any():
            raise ValueError(f"Overlapping BoolQ records by {column}")
    validation, local = d[d.split == "validation"], d[d.split == "train"]
    if len(local) != 512 or len(validation) != 512:
        raise ValueError("Expected 512 BoolQ train and 512 validation records")
    anchor_sets = {"sciq_train": load("sciq_train"), "boolq_train": local}
    endpoints, results = [], []
    for label, anchors in anchor_sets.items():
        simulate(anchors, validation, label, "boolq_val", 0, endpoints, results)
    pd.DataFrame(endpoints).to_csv(HERE / "boolq-endpoints.csv", index=False)
    rates = pd.DataFrame(results)
    rates.to_csv(HERE / "boolq-by-rate.csv", index=False)
    overall = rates.groupby(["calibration", "dataset", "method"], as_index=False)[
        ["actual", "mean_est", "bias", "mae", "outside"]
    ].mean()
    overall.to_csv(HERE / "boolq-overall.csv", index=False)
    print(overall.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    action = subparsers.add_parser(
        "margin", help="Estimate source disappearance from a batch of retrieval margins."
    )
    action.add_argument("--out", type=Path, default=HERE)

    subparsers.add_parser(
        "sufficiency", help="Compare semantic and lexical source-loss quantifiers on identical target batches."
    )

    action = subparsers.add_parser(
        "boolq", help="Apply the prespecified margin-only batch monitor to independent BoolQ data."
    )
    action.add_argument("artifact", type=Path)

    args = parser.parse_args()
    if args.command == "margin":
        analyze_margins(args.out)
    elif args.command == "sufficiency":
        analyze_sufficiency()
    elif args.command == "boolq":
        analyze_boolq(args.artifact)


if __name__ == "__main__":
    main()
