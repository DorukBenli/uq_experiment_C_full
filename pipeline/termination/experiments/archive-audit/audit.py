"""Audit archived answer quality, question overlap and concordance within answer format."""
import argparse
import hashlib
import json
import re
import string
import sys
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[3] / "uq_experiment_C" / "results"
LONG = {"pubmed_qa", "med_quad", "xsum", "cnn_dailymail", "samsum"}


def normalized(text):
    text = str(text).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def area(quality, confidence, average_ties):
    order = np.argsort(-confidence, kind="stable")
    q = quality[order].astype(float)
    if average_ties:
        scores = confidence[order]
        starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
        counts = np.diff(np.r_[starts, len(q)])
        q = np.repeat(np.add.reduceat(q, starts) / counts, counts)
    return np.mean(q.cumsum() / np.arange(1, len(q) + 1))


def prr(quality, confidence, average_ties=True):
    random_area = quality.mean()
    denom = area(quality, quality, False) - random_area
    return (area(quality, confidence, average_ties) - random_area) / denom if denom > 0 else np.nan


def features(row, count):
    s = row["pred"]
    return [
        np.log1p(count), np.log1p(len(s)), len(s.split()), s.rstrip().endswith("."),
        len(re.findall(r"[.!?](\s|$)", s)), any(c.isdigit() for c in s),
        not s.strip() or s.strip().lower() == "none",
        sum(c.isalpha() for c in s) / max(len(s), 1), s[:1].isupper(),
        count >= (127 if row["source"] in LONG else 23),
    ]


def write_table(name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(HERE / (name + ".csv"), index=False, float_format="%.8g")


def audit_tables():
    rep = ARCHIVE / "replication"
    columns = ["layer", "label", "pool", "dataset"]
    r = pd.read_csv(rep / "rep_results.csv")
    r = r[r.dataset != "pooled"].pivot(index=columns, columns="method", values="prr").reset_index()
    b = pd.read_csv(rep / "rep_boot.csv").query('method == "H2"')
    r = r.merge(b[columns + ["lo", "hi"]], on=columns, validate="one_to_one")
    r["sae_added"] = r.fmt_top10 - r.fmt_ridge
    r["sae_raw_minus_probe_raw"] = r.sae_top10 - r.saplma
    write_table("external-datasets", r)
    scores = r.groupby(["layer", "label", "pool"]).agg(
        datasets=("dataset", "size"), mean_format=("fmt_ridge", "mean"),
        mean_sae_stack=("fmt_top10", "mean"), mean_sae_added=("sae_added", "mean"),
        h2_intervals_above_zero=("lo", lambda x: (x > 0).sum()),
        mean_sae_alone=("sae_top10", "mean"), mean_probe_alone=("saplma", "mean"),
        mean_fixed5=("fixed5", "mean"),
    ).reset_index()
    write_table("external-summary", scores)
    source = ARCHIVE / "followup2_format_baseline"
    fields = ["layer", "label", "dataset", "setting"]
    table = pd.read_csv(source / "results3.csv").pivot(index=fields, columns="method", values="prr")
    boot = pd.read_csv(source / "boot3_diffs.csv").query('method == "diff_fmt_top10_minus_fmt_saplma"')
    table = table.reset_index().merge(boot[fields + ["lo", "hi"]], on=fields, validate="one_to_one")
    table["stack_difference"] = table.fmt_top10 - table.fmt_saplma
    by_shift = table.groupby(["layer", "label", "setting"]).agg(
        mean_format=("fmt_ridge", "mean"), mean_sae_stack=("fmt_top10", "mean"),
        mean_probe_stack=("fmt_saplma", "mean"), mean_difference=("stack_difference", "mean"),
        positive_intervals=("lo", lambda x: (x > 0).sum()),
        negative_intervals=("hi", lambda x: (x < 0).sum()),
    ).reset_index()
    write_table("shift-summary", by_shift)


def load_rows(cache_dir):
    manifest = pd.read_csv(HERE / "sources.csv")
    paths, hashes = {}, {}
    for item in manifest.itertuples():
        path = cache_dir / item.name
        if not path.is_file() and item.name.startswith("shard_"):
            path = cache_dir / Path(item.name).stem / "rows.jsonl"
        data = path.read_bytes()
        assert len(data) == item.bytes, item.name
        hashes[item.name] = hashlib.sha256(data).hexdigest()
        paths[item.name] = path
    rows = [json.loads(line) for name, path in sorted(paths.items()) if name.startswith("shard_")
            for line in path.read_text(encoding="utf-8").splitlines()]
    mem = json.loads(paths["membership.json"].read_text(encoding="utf-8"))
    align = {r["id"]: r["align"] for r in map(json.loads, paths["align.jsonl"].read_text().splitlines())}
    assert len(rows) == len(align) == len(mem["order"]) == 16504
    assert set(mem["order"]) == {r["id"] for r in rows} == set(align)
    return rows, mem["membership"], align, hashes


def audit_rows(data_dir, tokenizer_file):
    from tokenizers import Tokenizer
    rows, mem, align, hashes = load_rows(data_dir)
    tok = Tokenizer.from_file(str(tokenizer_file))
    counts = np.asarray([len(x.ids) for x in tok.encode_batch([r["pred"] for r in rows], add_special_tokens=False)])
    fmt = np.asarray([features(r, n) for r, n in zip(rows, counts)], dtype=np.float32)
    exact, contains = [], []
    for r in rows:
        pn = normalized(r["pred"])
        golds = r["gold"] if isinstance(r["gold"], list) else [r["gold"]]
        aliases = [s for s in map(normalized, golds) if s]
        exact.append(any(pn == s for s in aliases))
        contains.append(any(re.search(r"\b" + re.escape(s) + r"\b", pn) for s in aliases))
    y = {
        "strict": np.array(exact, dtype=float), "overlap": np.array([r["correct"] for r in rows], dtype=float),
        "align": np.array([align[r["id"]] for r in rows], dtype=float),
    }
    assert np.all(y["strict"] <= contains) and np.all(contains <= y["overlap"])
    ix = {r["id"]: i for i, r in enumerate(rows)}
    summary, metrics, slices = [], [], []
    for dataset in ("sciq", "trivia_qa", "qa"):
        split = mem[f"{dataset}|ID|eval"]
        target = np.array([ix[i] for i in dict.fromkeys(split)])
        loose_only = (y["overlap"] > y["strict"])
        for name, mask in {
            "all": np.ones(len(rows), bool), "one-token": counts == 1, "two-tokens": counts == 2,
            "three-to-five": (counts >= 3) & (counts <= 5), "six-plus": counts >= 6,
        }.items():
            sample = target[mask[target]]
            if not len(sample):
                continue
            slices.append(dict(dataset=dataset, length_band=name, n=len(sample),
                               strict=y["strict"][sample].mean(), overlap=y["overlap"][sample].mean(),
                               align=y["align"][sample].mean(), loose_only=loose_only[sample].sum()))
        summary.append(dict(dataset=dataset, eval_entries=len(split), unique_prompts=len(target),
                            strict_correct=int(y["strict"][target].sum()), contained_correct=int(np.sum(np.array(contains)[target])),
                            overlap_correct=int(y["overlap"][target].sum()), loose_only=int(loose_only[target].sum()),
                            strict_rate=y["strict"][target].mean(), overlap_rate=y["overlap"][target].mean(),
                            align_mean=y["align"][target].mean(), length_levels=len(np.unique(counts[target])),
                            empty_text=int(sum(not rows[i]["pred"].strip() for i in target))))
        for key, train in mem.items():
            ds, setting, partition = key.split("|")
            if ds != dataset or partition != "train":
                continue
            assert split == mem[f"{dataset}|{setting}|eval"]
            assert not set(train) & set(split)
            for dedup in (False, True):
                train_ids = list(dict.fromkeys(train)) if dedup else train
                eval_ids = list(dict.fromkeys(split)) if dedup else split
                tr = np.asarray([ix[i] for i in train_ids])
                ev = np.asarray([ix[i] for i in eval_ids])
                scaler = StandardScaler().fit(fmt[tr])
                for label, qualities in y.items():
                    quality = qualities[ev]
                    train_quality = qualities[tr]
                    identifiable = np.ptp(train_quality) > 0 and np.ptp(counts[tr]) > 0
                    sign = np.sign(np.corrcoef(train_quality, counts[tr])[0, 1]) if identifiable else 0
                    reg = Ridge(alpha=1).fit(scaler.transform(fmt[tr]), qualities[tr].astype(np.float32))
                    for method, pred in {"length": sign * counts[ev], "format": reg.predict(scaler.transform(fmt[ev]))}.items():
                        stable = prr(quality, pred, False)
                        tie = prr(quality, pred)
                        metrics.append(dict(dataset=dataset, setting=setting, label=label, method=method,
                                            dedup_train_and_eval=dedup, n_train=len(tr), n_eval=len(ev),
                                            train_quality_levels=len(np.unique(train_quality)),
                                            tied_case_share=pd.Series(pred).duplicated(keep=False).mean(),
                                            stable_prr=stable, tie_averaged_prr=tie, stable_minus_averaged=stable-tie))
    write_table("label-audit", summary)
    write_table("label-by-length", slices)
    metrics = pd.DataFrame(metrics)
    write_table("row-level-prr", metrics)
    archive = pd.read_csv(ARCHIVE / "followup2_format_baseline" / "results3.csv").query('layer==24')
    match = metrics.query('dedup_train_and_eval==False and label!="strict"').copy()
    match["label"] = match.label.replace("overlap", "em")
    match["method"] = match.method.replace({"length": "len_tok", "format": "fmt_ridge"})
    match = match.merge(archive, on=["dataset", "setting", "label", "method"], validate="one_to_one")
    totals = {
        "unique_answers": len(rows), "unique_evaluation_prompts": sum(row["unique_prompts"] for row in summary),
        "original_output_largest_abs_prr_difference": (match.stable_prr - match.prr).abs().max(),
        "original_output_largest_abs_length_prr_difference": (match.stable_prr - match.prr)[match.method=="len_tok"].abs().max(),
        "original_output_mean_abs_prr_difference": (match.stable_prr - match.prr).abs().mean(),
        "original_cells_compared": len(match),
        "overlap_trivia_and_sciq_loo_train": len(set(mem["trivia_qa|OOD_LEAVE_ONE_OUT|train"]) & set(mem["sciq|OOD_LEAVE_ONE_OUT|train"])),
        "raw_file_sha256": hashes, "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
    }
    (HERE / "checks.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))
    print("Historical cells checked", len(match), "max abs delta", totals["original_output_largest_abs_prr_difference"])


def tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def matcher(patterns):
    children, links, endings = [{}], [0], [[]]
    for i, question in enumerate(patterns):
        node = 0
        for token in tokens(question):
            if token not in children[node]:
                children[node][token] = len(children)
                children.append({})
                links.append(0)
                endings.append([])
            node = children[node][token]
        endings[node].append(i)
    pending = deque(children[0].values())
    while pending:
        node = pending.popleft()
        for token, child in children[node].items():
            pending.append(child)
            suffix = links[node]
            while suffix and token not in children[suffix]:
                suffix = links[suffix]
            links[child] = children[suffix].get(token, 0)
            endings[child].extend(endings[links[child]])

    def scan(text):
        node = 0
        found = set()
        for token in tokens(text):
            while node and token not in children[node]:
                node = links[node]
            node = children[node].get(token, 0)
            found.update(endings[node])
        return found
    return scan


def check_overlap(args):
    sys.path.insert(0, str(args.probedrift))
    from probe_drift import get_datasets
    mem = json.loads((args.llama_run / "membership.json").read_text())["membership"]
    lookup = matcher(pd.read_parquet(args.boolq).question.tolist())
    scanned, hits = set(), {}
    for key, ids in mem.items():
        target, setting, split = key.split("|")
        both = get_datasets(target, setting)
        prompts = both[split == "eval"].x
        verified_ids = [hashlib.md5(p.encode()).hexdigest()[:16] for p in prompts]
        assert verified_ids == ids
        for sid, prompt in zip(verified_ids, prompts):
            if sid in scanned:
                continue
            scanned.add(sid)
            match = sorted(lookup(prompt))
            if match:
                hits[sid] = match
    training = set(mem["trivia_qa|OOD_LEAVE_ONE_OUT|train"])
    excluded = sorted({i for found in hits.values() for i in found})
    output = {
        "probedrift_revision": "559cdd64cf7f0d15bf250ff8cdc38b9a9e24c975",
        "boolq_revision": "35b264d03638db9f4ce671b711558bf7ff0f80d5",
        "boolq_sha256": hashlib.sha256(args.boolq.read_bytes()).hexdigest(),
        "n_boolq": len(pd.read_parquet(args.boolq)), "n_archive": len(scanned),
        "n_training": len(training), "verified_ordered_membership_lists": len(mem),
        "any_archive_excluded_indices": excluded, "matched_archive_prompts": hits,
        "training_excluded_indices": sorted({j for p in training & hits.keys() for j in hits[p]}),
        "method": "Each entire NFKC, casefolded BoolQ question as a contiguous sequence of alphanumeric tokens anywhere in a formatted archived prompt, including context and demonstrations.",
    }
    (HERE / "boolq-overlap.json").write_text(json.dumps(output, indent=2) + "\n")
    (HERE / "boolq-exclude-indices.json").write_text(json.dumps(excluded) + "\n")
    print(json.dumps({k:v for k,v in output.items() if k!="matched_archive_prompts"}))


DATASETS = ("trivia_qa", "sciq", "qa")
TARGET_IDS = {22805, 310}


def encode(data, checkpoint, config, selected_ids):
    from safetensors import safe_open
    import torch
    cfg = json.loads(config.read_text())
    assert cfg["hook_point_in"] == "blocks.24.hook_resid_post" and not cfg["apply_decoder_bias_to_pre_encoder"]
    scale = cfg["d_model"] ** 0.5 / cfg["dataset_average_activation_norm"]["in"]
    with safe_open(checkpoint, framework="pt") as src:
        w = src.get_tensor("encoder.weight")[selected_ids].T.contiguous() * scale
        b = src.get_tensor("encoder.bias")[selected_ids]
        norms = src.get_tensor("decoder.weight")[:, selected_ids].float().norm(dim=0)
    threshold = (cfg["jump_relu_threshold"] * scale / norms).to(w.dtype)
    z, hidden = [], []
    hashes = {}
    for name in sorted(pd.read_csv(HERE / "state-sources.csv").name):
        path = data / name
        if not path.is_file():
            path = data / name.split("_L24_")[0] / "L24_mean.npy"
        with path.open("rb") as fp:
            hashes[name] = hashlib.file_digest(fp, "sha256").hexdigest()
        original = np.load(path, allow_pickle=False)
        hidden.append(original)
        h = torch.from_numpy(original).to(w.dtype)
        pre = h @ w + b
        z.append(torch.where(pre > threshold, pre, 0).float().numpy())
    return np.concatenate(z), np.concatenate(hidden), hashes


def same_stratum_pairs(keys):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    pairs = []
    for members in groups.values():
        if len(members) >= 2:
            left, right = np.triu_indices(len(members), k=1)
            members = np.array(members)
            pairs.append(np.column_stack([members[left], members[right]]))
    return np.concatenate(pairs).T if pairs else np.empty((2, 0), dtype=int)


def conditional_scores(groups, targets, predictions, rng, n_boot=2000, clusters=None):
    left, right = same_stratum_pairs(groups)
    sign = np.sign(targets[left] - targets[right])
    keep = sign != 0
    if not keep.any():
        return []
    left, right, sign = left[keep], right[keep], sign[keep]
    # Pair weights after bootstrapping prompts are the products of their multiplicities.
    success = np.column_stack([
        (1 + sign * np.sign(values[left] - values[right])) / 2
        for values in predictions.values()
    ])
    n = len(targets)
    cluster_ids = np.arange(n) if clusters is None else np.unique(clusters, return_inverse=True)[1]
    num_clusters = len(np.unique(cluster_ids))
    boot = []
    for _ in range(n_boot):
        cluster_multiplicity = np.bincount(rng.integers(num_clusters, size=num_clusters), minlength=num_clusters)
        counts = cluster_multiplicity[cluster_ids]
        weights = counts[left] * counts[right]
        if weights.sum():
            boot.append(np.average(success, axis=0, weights=weights))
    boot = np.array(boot)
    out = []
    methods = list(predictions)
    stats = [(key, success[:, k].mean(), boot[:, k]) for k, key in enumerate(methods)]
    for test, baseline in (("top10","ridge"), ("top10","two_targets"), ("two_targets","other_eight")):
        i, j = methods.index(test), methods.index(baseline)
        stats.append((test + "_minus_" + baseline, (success[:,i] - success[:,j]).mean(), boot[:,i] - boot[:,j]))
    for method, value, sample_stat in stats:
        lo, hi = np.quantile(sample_stat, [0.025, 0.975])
        out.append(dict(score=method, concordance=value, lo=lo, hi=hi,
                        distinguishable_pairs=len(sign), participating_ids=np.unique(np.r_[left,right]).size,
                        n_evaluated=n, bootstrap_valid=len(boot), n_clusters=num_clusters,
                        participating_clusters=len(np.unique(cluster_ids[np.r_[left,right]])),
                        fraction_pairs_within_cluster=(cluster_ids[left] == cluster_ids[right]).mean()))
    return out


def string_balance(dataset, answer_text, targets, scores, label):
    groups = defaultdict(list)
    for i, answer in enumerate(answer_text):
        groups[answer].append(i)
    rows = []
    for answer, ix in groups.items():
        left, right = np.triu_indices(len(ix), k=1)
        ix = np.asarray(ix)
        left, right = ix[left], ix[right]
        sign = np.sign(targets[left] - targets[right])
        valid = sign != 0
        if not valid.any():
            continue
        row = dict(dataset=dataset, label=label, answer_text=answer,
                   binary_word=answer.strip().casefold() in {"yes","no"},
                   n_prompts=len(ix), usable_pairs=int(valid.sum()))
        for key, val in scores.items():
            success = (1 + sign * np.sign(val[left] - val[right])) / 2
            row[key] = success[valid].mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    estimates = []
    for subset, part in (("all", table), ("exclude_yes_no", table[~table.binary_word])):
        draws = np.random.default_rng(8321).integers(len(part), size=(2000, len(part)))
        for key in scores:
            values = part[key].to_numpy()
            boot = values[draws].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            estimates.append(dict(dataset=dataset, label=label, subset=subset, score=key,
                                  n_strings=len(part), usable_pairs=part.usable_pairs.sum(),
                                  equal_string_concordance=values.mean(), lo_string_boot=lo, hi_string_boot=hi))
    return rows, estimates


def compare_within_format(args):
    from tokenizers import Tokenizer
    rows, mem, align, _ = load_rows(args.llama_run)
    sys.path.insert(0, str(args.probedrift))
    from probe_drift import get_datasets
    _, coqa = get_datasets("qa", "OOD_LEAVE_ONE_OUT")
    stories = {}
    for prompt in coqa.x:
        before, sep, _ = prompt.partition("\n\nQuestion:")
        if not sep or prompt.startswith("\n\nQuestion:"):
            raise ValueError("Missing expected story/question boundary")
        stories[hashlib.md5(prompt.encode()).hexdigest()[:16]] = hashlib.sha256(before.encode()).hexdigest()
    assert set(stories) == set(mem["qa|OOD_LEAVE_ONE_OUT|eval"])
    src = json.loads((ARCHIVE / "followup1" / "latents2.json").read_text())
    selections = {d: src[f"L24|align|{d}|OOD_LEAVE_ONE_OUT"] for d in DATASETS}
    codes = sorted({j for selection in selections.values() for j, _ in selection})
    z, hidden, hashes = encode(args.llama_run, args.checkpoint, args.config, codes)
    assert z.shape == (len(rows), len(codes))
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    counts = [len(x.ids) for x in tok.encode_batch([r["pred"] for r in rows], add_special_tokens=False)]
    fmt = [tuple(features(r, n)) for r, n in zip(rows, counts)]
    ix = {r["id"]: i for i, r in enumerate(rows)}
    targets = {"align": np.array([align[r["id"]] for r in rows]),
               "overlap": np.array([r["correct"] for r in rows])}
    strict = []
    for r in rows:
        gold = r["gold"] if isinstance(r["gold"], list) else [r["gold"]]
        strict.append(normalized(r["pred"]) in {s for s in map(normalized, gold) if s})
    targets["strict"] = np.asarray(strict, dtype=float)
    corrs, estimates, diagnostics, strings, balanced, coefficients, story_checks = [], [], [], [], [], [], []
    for ds in DATASETS:
        tr = np.asarray([ix[i] for i in mem[f"{ds}|OOD_LEAVE_ONE_OUT|train"]])
        ev_ids = mem[f"{ds}|OOD_LEAVE_ONE_OUT|eval"]
        ev_full = np.asarray([ix[i] for i in ev_ids])
        ev = np.asarray([ix[i] for i in dict.fromkeys(ev_ids)])
        selected = selections[ds]
        chosen = [codes.index(j) for j, _ in selected]
        source = z[tr][:, chosen]
        train_mean, train_sd = source.mean(axis=0), source.std(axis=0) + 1e-6
        signs = np.sign([corr for _, corr in selected])
        standardized = ((z[:, chosen] - train_mean) / train_sd) * signs
        mask = np.array([j in TARGET_IDS for j, _ in selected])
        assert mask.sum() == 2
        scores = {"top10": standardized.sum(axis=1), "two_targets": standardized[:, mask].sum(axis=1),
                  "other_eight": standardized[:, ~mask].sum(axis=1)}
        raw_train = hidden[tr].astype(np.float32)
        scaling = StandardScaler().fit(raw_train)
        ridge = Ridge(alpha=100.).fit(scaling.transform(raw_train), targets["align"][tr].astype(np.float32))
        scores["ridge"] = ridge.predict(scaling.transform(hidden.astype(np.float32)))
        for i, (j, corr) in enumerate(selected):
            corr2 = np.corrcoef(source[:, i], targets["align"][tr])[0, 1]
            corrs.append(dict(dataset=ds, feature=j, r_archive=corr, r_recovered=corr2))
            coefficients.append(dict(dataset=ds, feature=j, among_target_pair=j in TARGET_IDS,
                                     train_label="align", rank=i+1, train_corr=corr, sign=signs[i],
                                     train_mean=float(train_mean[i]), train_std_plus_epsilon=float(train_sd[i]),
                                     coefficient_on_raw=float(signs[i]/train_sd[i])))
        historical = pd.read_csv(ARCHIVE / "followup1" / "results2.csv").query(
            'layer == 24 and label == "align" and setting == "OOD_LEAVE_ONE_OUT"')
        for method, archived_name in (("top10","sae_top10"),("ridge","ridge")):
            old_prr = historical.loc[(historical.dataset == ds) & (historical.method == archived_name), "prr"].item()
            diagnostics.append(dict(dataset=ds, score=method, prr_archive=old_prr,
                                    prr_recovered=prr(targets["align"][ev_full], scores[method][ev_full], False)))
        ranks = {name: value[ev] for name, value in scores.items()}
        answer_text = [rows[i]["pred"] for i in ev]
        binary = np.asarray([s.strip().casefold() in {"yes", "no"} for s in answer_text])
        for label, target in targets.items():
            y = target[ev]
            for name, keys in {"all_ten_format_features": [fmt[i] for i in ev],
                               "identical_answer_text": answer_text}.items():
                for res in conditional_scores(keys, y, ranks, np.random.default_rng(8321), args.boot):
                    estimates.append(dict(dataset=ds, strata=name, label=label, **res))
            by_string, summary = string_balance(ds, answer_text, y, ranks, label)
            strings.extend(by_string)
            balanced.extend(summary)
            if ds == "qa":
                cluster_ids = np.asarray([stories[rows[i]["id"]] for i in ev])
                for name, keys in {"all_ten_format_features": [fmt[i] for i in ev],
                                   "identical_answer_text": answer_text}.items():
                    for res in conditional_scores(keys, y, ranks, np.random.default_rng(8321), args.boot, cluster_ids):
                        story_checks.append(dict(dataset=ds, strata=name, label=label, **res))
                for subset, keep in (("answer_yes_no", binary), ("answer_except_yes_no", ~binary)):
                    keys = [s for s, good in zip(answer_text, keep) if good]
                    for res in conditional_scores(keys, y[keep], {k:p[keep] for k,p in ranks.items()},
                                                  np.random.default_rng(8321), args.boot):
                        estimates.append(dict(dataset=ds, strata=subset, label=label, **res))
                    for res in conditional_scores(keys, y[keep], {k:p[keep] for k,p in ranks.items()},
                                                  np.random.default_rng(8321), args.boot, cluster_ids[keep]):
                        story_checks.append(dict(dataset=ds, strata=subset, label=label, **res))
    write_table("matched-concordance", estimates)
    write_table("encoder-checks", corrs)
    write_table("sae-prr-checks", diagnostics)
    write_table("sae-coefficients", coefficients)
    write_table("by-answer-string", strings)
    write_table("equal-string-concordance", balanced)
    write_table("coqa-story-bootstrap", story_checks)
    with args.checkpoint.open("rb") as fp:
        hashes[args.checkpoint.name] = hashlib.file_digest(fp, "sha256").hexdigest()
    (HERE / "state-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    portable = {
        "name": "TriviaQA leave-one-out AlignScore top ten", "training_rows": 1800,
        "sae_repo": "OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x",
        "sae_revision": "8dbc1d85edfced43081c03c38b05514dbab1368b",
        "subfolder": "Llama3_1-8B-Base-L24R-8x", "input": "blocks.24.hook_resid_post",
        "checkpoint_sha256": hashes[args.checkpoint.name],
        "hyperparams_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "training_membership_sha256": hashlib.sha256(
            "\n".join(mem["trivia_qa|OOD_LEAVE_ONE_OUT|train"]).encode()).hexdigest(),
        "dtype": "bfloat16", "activation_scale": 64 / 29.25, "gate_scalar": 0.828125,
        "source_encoder": "pre = cast_bf16(x) @ cast_bf16(Wenc * scale) + benc; threshold = cast_bf16(gate_scalar * scale / norm_fp32(decoder_column)); z = pre * (pre > threshold)",
        "score": "sum(sign * (z - train_mean) / train_std_plus_epsilon)",
        "features": [r for r in coefficients if r["dataset"] == "trivia_qa"],
    }
    (HERE / "trivia-calibration.json").write_text(json.dumps(portable, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(diagnostics).round(5).to_string(index=False))
    print(pd.DataFrame(estimates).query('score == "top10"').round(4).to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    labels = commands.add_parser("labels", help="Rebuild PRR tables and audit archived labels")
    labels.add_argument("--llama-run", required=True, type=Path)
    labels.add_argument("--tokenizer-json", required=True, type=Path)
    overlap = commands.add_parser("overlap", help="Check BoolQ against ProbeDrift questions")
    for name in ("llama-run", "boolq", "probedrift"):
        overlap.add_argument("--" + name, required=True, type=Path)
    within = commands.add_parser("within-format", help="Compare archived readouts on identical answer formats")
    for name in ("llama-run", "checkpoint", "config", "tokenizer-json", "probedrift"):
        within.add_argument("--" + name, required=True, type=Path)
    within.add_argument("--boot", type=int, default=2000)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv.insert(0, "labels")
    args = parser.parse_args(argv)
    if args.command == "labels":
        audit_tables()
        audit_rows(args.llama_run, args.tokenizer_json)
    elif args.command == "overlap":
        check_overlap(args)
    else:
        compare_within_format(args)


if __name__ == "__main__":
    main()
