"""Matched SEA-panel analysis, one fixed reader and sampling seed at a time.

Fit only on the original development panel with run(). For a distinct panel
apply() uses frozen coefficients and makes no update from transfer outcomes.
Needs only saved model outputs and CPU-side Python dependencies.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import primary
import evaluation
import probes
from primary import digest, load, require, save

MAIN = "3e5b93c88546cc30a16cfb5a2a0f5a4a98e3fc812deabfbd579a34e4ce3aceb6"
INPUTS = "b8c07f66198248a53af69c2066badfc5915023025ca514fd5a693166b36aefaa"
SEEDS = (20261221, 20261222, 20261223)
MIDPOINT = {"llama": 16, "qwen": 14}
MODES = ("generated", "given")
TERMS = ("specification", "epistemic", "residual", "total")
ACCESS = ("mi", "mi_exact", "own_specification", "joint_pool_specification",
          "exact_specification", "exact_epistemic", "hou", "hou_released", "hou_unadjusted", *TERMS)
SEMANTIC = ("se", "se_exact", "se_loose", "intent_sim", "co_sement", "free_ask",
            "first_token_js", "menu_js")
MAIN_FITS = ("E3", "outputs", "combined")
BROAD = [f"{k}_full" for k in MAIN_FITS] + ["ambiguity", "difference", "E3_L8", "E3_L24", "E3_last"]
BASE = ["trial", "pid", *primary.PUBLIC, "branch_disagreement", *MAIN_FITS,
        "ambiguity", "difference", "E3_L8", "E3_L24", "E3_last"]
RAW_KEYS = [*SEMANTIC, *(f"{mode}_{s}" for mode in MODES for s in ACCESS)]
OPTIONAL = {"menu_js", "given_hou", "generated_hou"}
BOOT_SEED = 20261226


def _panel(root, panel):
    directory = root / "build/panels" / panel
    plan = load(directory / "plan.json")
    require(plan["source"] == INPUTS and plan["panel"] == panel, "Unexpected panel snapshot")
    require(plan["code"] == digest({k: v for k, v in plan.items() if k != "code"}), "Panel lock changed")
    if panel == "main":
        require(plan["code"] == MAIN, "Development panel changed")
    raw = (directory / "trial_ids.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == plan["trial_ids"], "Changed panel trial mapping")
    links = pd.DataFrame(json.loads(line) for line in raw.splitlines())
    require(set(links) == {"trial", "pid"} and links.trial.is_unique and len(links) == plan["trials"]
            and links.pid.nunique() == plan["direct"], "Panel IDs inconsistent")
    return plan, links


def _semantic_features(result, member):
    """Retain raw signed SEA terms. Undefined Hou and inapplicable menu JS stay missing."""
    features = result["features"][member]
    row = {"pid": result["pid"]}
    for k in RAW_KEYS:
        x = features[k]
        if x is None:
            require(k in OPTIONAL, f"Unexpected missing {k}")
            row[k] = np.nan
        else:
            require(np.isfinite(x), f"Invalid {k}")
            row[k] = float(x)
    for mode in MODES:
        for granularity in ("nli", "exact"):
            estimated = result["estimates"][mode][granularity]
            delta = estimated["total"] - sum(estimated[k] for k in TERMS[:3])
            require(np.isfinite(delta) and abs(delta) <= 1e-8, "SEA additivity failed")
            for term in (TERMS if granularity == "nli" else TERMS[:2]):
                name = term if granularity == "nli" else "exact_" + term
                require(abs(row[mode + "_" + name] - estimated[term]) <= 1e-8, "SEA term mismatch")
    return row


def _semantic(root, panel, member, seed, expected):
    directory = root / "runs/methods" / panel / str(seed) / "semantic"
    rows, signatures = [], {}
    for file in sorted(directory.glob("memberships-*.json")):
        raw = file.read_bytes()
        block = json.loads(raw)
        signatures[file.name] = dict(identity=block["identity"], sha256=sha256(raw).hexdigest())
        rows.extend(_semantic_features(r, member) for r in block["results"])
    found = {r["pid"] for r in rows}
    require(len(found) == len(rows), "Repeated semantic PID")
    require(found == expected, f"Incomplete {panel}/{seed} semantic inputs: "
            f"{len(expected-found)} missing, {len(found-expected)} extra. No partial fit.")
    frame = pd.DataFrame(rows)
    diagnostics = dict(blocks=signatures, unique_pids=len(rows),
                       unavailable={k: int(frame[k].isna().sum()) for k in sorted(OPTIONAL)},
                       negative_estimates={k: int((frame[k] < 0).sum()) for k in RAW_KEYS
                                           if k.endswith(TERMS)})
    return frame, diagnostics


def _merge(links, features, raw):
    matched = links.merge(features, on=["trial", "pid"], how="left", validate="one_to_one")
    require(len(matched) == len(links) and not matched[BASE].isna().any().any(), "Missing primary scores")
    matched = matched.rename(columns={k: k + "_full" for k in MAIN_FITS})
    result = matched.merge(raw, on="pid", how="left", validate="many_to_one")
    require(len(result) == len(links) and result["se"].notna().all(), "Missing semantic scores")
    return result


def _features(frame):
    """Strict allowlist. No targets, metadata, IDs or broad-cohort probe outputs enter these blocks."""
    x = frame.copy()
    groups = {
        "outputs": list(primary.PUBLIC),
        "tier2": ["se", "entropy", "greedy_surprisal"],
        "tier4_public": ["p_ask", "free_ask"],
        "tier4": ["p_ask", "free_ask", "original_mid"],
    }
    for mode in MODES:
        # Missing Hou means all sampled clarifications were refusals. Encode
        # this with an indicator alongside a fixed zero only in supervised fits.
        hou = mode + "_hou"
        x[hou + "_missing"] = x[hou].isna().astype(float)
        x[hou + "_observed"] = x[hou].fillna(0.0)
        tier1 = [hou + "_observed", hou + "_missing", mode + "_mi", mode + "_own_specification",
                 *(mode + "_" + k for k in TERMS)]
        # Generated-only arms cannot inspect the two supplied branches.
        tier1 += ["intent_sim"] if mode == "generated" else ["first_token_js", "branch_disagreement"]
        groups[mode + "_tier1"] = tier1
        groups[mode + "_se_mi_pask"] = ["se", mode + "_mi", "p_ask"]
        # The requested Tier 4 includes the historical synthetic calibration.
        groups[mode + "_tiers_124"] = tier1 + groups["tier2"] + groups["tier4"]
        # Pure output comparator has no hidden-state or historical probe access.
        extras = ["co_sement"] if mode == "generated" else []
        groups[mode + "_all_outputs"] = list(dict.fromkeys(
            tier1 + groups["tier2"] + groups["tier4_public"] + list(primary.PUBLIC) + extras))
    matrices = {k: x[v].to_numpy(dtype=float) for k, v in groups.items()}
    require(all(np.isfinite(a).all() for a in matrices.values()), "Nonfinite supervised covariate")
    return groups, matrices


def _stacks():
    # Only out-of-fold margins are used as meta features. The raw tier 2
    # model excludes SEP, which learns from a separate entropy target.
    recipes = {"combined": ["E3", "outputs"], "tier2_sep": ["tier2", "SEP"]}
    for mode in MODES:
        recipes[mode + "_all_combined"] = ["E3", mode + "_all_outputs"]
        recipes[mode + "_tiers_124_sep"] = [mode + "_tiers_124", "SEP"]
        recipes[mode + "_tiers_124_hidden"] = [mode + "_tiers_124", "SEP", "E3"]
    return recipes


def _midpoint(root, member):
    state = load(root / "runs/replay" / member / "original_mid.json")
    return probes.restore(state)


def _fit(frame, hidden, member, seed):
    """Refit every E3-supervised arm on the identical panel rows and group partitions."""
    benefit, groups, folds = primary.training_unit(frame)
    layout = dict(groups=groups, folds=folds, row_ids=frame.trial.to_numpy())
    columns, raw = _features(frame)
    recipes = _stacks()
    nested = {k for sources in recipes.values() for k in sources}
    print(member, seed, "Matched development", len(frame), "trials,", len(set(groups)), "families", flush=True)
    results = {"E3": probes.fit_cv(hidden, benefit, **layout, stackable=True)}
    teacher = frame.se.to_numpy(dtype=float)
    sep = probes.fit_cv(hidden, teacher, **layout, kind="sep", stackable=True)
    results["SEP"] = sep
    check = sep.evaluate(benefit)
    frame["SEP_high"] = sep.labels
    frame["SEP_margin"] = sep.oof_margin
    print(member, seed, "SEP entropy target then benefit", check, flush=True)
    results.update(probes.fit_baselines(raw, benefit, **layout, stackable=nested.intersection(raw)))
    for name, sources in recipes.items():
        results[name] = probes.stack_cv({k: results[k] for k in sources}, benefit)
    for name, result in results.items():
        require(np.array_equal(result.row_ids, frame.trial.to_numpy()), "OOF ordering changed")
        frame[name] = result.oof
    return results, columns, check


def _predict(public, hidden, models, expected_columns, recipes):
    """Apply only frozen parameters. Public must contain no outcome columns."""
    require(not set(public).intersection(evaluation.LABELS), "Transfer outcomes passed to predictor")
    columns, raw = _features(public)
    require(columns == expected_columns and recipes == _stacks(), "Transfer feature schema changed")
    features = {"E3": hidden, "SEP": hidden, **raw}
    require(set(models) == set(features) | set(recipes), "Missing frozen model")
    for name, rows in features.items():
        public[name] = models[name].predict(rows)
    for name, sources in recipes.items():
        public[name] = models[name].predict({k: features[k] for k in sources})
    return public


def _validate_cohort(frame, plan):
    require(len(frame) == plan["trials"] and frame.trial.is_unique, "Unpaired trials")
    require(dict(Counter(frame.section)) == plan["states_by_section"], "Panel section counts changed")
    require(frame[["family", "section"]].drop_duplicates().shape[0] == plan["families"],
            "Wrong panel family count")
    require((frame.groupby("pid").family.nunique() == 1).all(), "A PID crosses families")
    require(set(frame.rule) == {"strict"}, "Main analysis requires strict replacement labels")
    expected_menu = frame.source.eq("situated") & frame.evidence.eq("both")
    require(np.array_equal(frame.menu_js.notna(), expected_menu), "Unexpected public-menu coverage")
    # Detect branch-label leakage or fan-out mistakes. Every identical public
    # input has one score in each method, even if latent answers differ.
    columns = [*RAW_KEYS, *primary.PUBLIC, "branch_disagreement", "original_mid", "E3",
               "SEP", "SEP_margin", *_features_names(), *_stacks(), *BROAD]
    # Matrix products can differ in their final bits at a BLAS block boundary.
    # Give repeated identical public prompts the same rank and exact cutoff tie.
    first = frame.drop_duplicates("pid").set_index("pid")
    for name in columns:
        aligned = frame.pid.map(first[name])
        require(np.allclose(frame[name], aligned, rtol=1e-12, atol=1e-12, equal_nan=True),
                f"Predictions differ across the same visible PID for {name}")
        frame[name] = aligned


def _features_names():
    return ["outputs", "tier2", "tier4", "tier4_public",
            *(f"{m}_{k}" for m in MODES for k in ("tier1", "se_mi_pask", "tiers_124", "all_outputs"))]


def _reports():
    sets = {
        "common": ["E3", "SEP", "se", "se_exact", "se_loose", *primary.PUBLIC, "free_ask",
                   "outputs", "combined", "tier2", "tier2_sep", "tier4_public"],
        "additional_training": ["E3", "original_mid", "tier4", *BROAD],
    }
    for mode in MODES:
        extras = ["intent_sim", "co_sement"] if mode == "generated" else ["first_token_js", "branch_disagreement"]
        # Hou may be undefined. Restrict just that comparison to available pairs.
        raw = [f"{mode}_{term}" for term in ACCESS if term != "hou"]
        fitted = [mode + "_" + s for s in ("tier1", "se_mi_pask", "all_outputs", "all_combined")]
        sets[mode] = ["E3", *extras, *raw, *fitted]
        sets[mode + "_historical"] = ["E3", mode + "_tiers_124", mode + "_tiers_124_sep",
                                      mode + "_tiers_124_hidden"]
    return sets


def _support(part):
    gone = part.helps.eq(0)
    positive = int(part.loc[~gone, "family"].nunique())
    negative = int(part.loc[gone, "family"].nunique())
    return dict(states=len(part), pids=part.pid.nunique(), families=part.family.nunique(),
                positive_families=positive, negative_families=negative, positive=int((~gone).sum()),
                below_300_positive_families=positive < 300, one_class=not (positive and negative))


def _sep_validation(frame, n_boot):
    """Compare fixed SEP forecasts with high entropy and gain separately, resampling families."""
    codes = pd.factorize(frame.family, sort=True)[0]
    groups = len(np.unique(codes))
    draws = evaluation._draws(groups, n_boot if groups >= 2 else 0, BOOT_SEED)
    ranking = evaluation._Ranking(frame.SEP.to_numpy())
    order = ranking.order
    intervals = {}
    for name, column in (("entropy_target", "SEP_high"), ("benefit", "helps")):
        y = frame[column].to_numpy(dtype=float)[order]
        auc = np.concatenate([ranking.auc(block[:, codes[order]], y, 1-y)
                              for block in np.array_split(draws, max(1, (len(draws)+63)//64))])
        intervals[name] = evaluation._summary(auc)
    return intervals


def _assess(frame, folder, n_boot, sep_check):
    """All paired differences use the same family resamples within each comparison."""
    reports, support = {}, {}
    keys = ["E3", "SEP", "se", "p_ask", "generated_specification", "given_specification",
            "generated_all_outputs", "generated_all_combined", "given_all_outputs", "given_all_combined"]

    def compare(name, part, methods, reference="E3", balance=False):
        report = evaluation.evaluate(part, methods, seed=BOOT_SEED, n_boot=n_boot,
                                     reference=reference, balance_families=balance)
        reports[name] = report
        return report

    for section, part in frame.groupby("section", sort=True):
        prefix = section + "/"
        support[prefix + "all"] = _support(part)
        sep_check.setdefault("family_bootstrap_auroc", {})[section] = _sep_validation(part, n_boot)
        for name, methods in _reports().items():
            rep = compare(prefix + name, part, methods)
            require(rep["coverage"]["dropped_rows"] == 0, "Unexpected loss of primary panel support")
        for mode in MODES:
            contrast = [mode + "_all_combined", mode + "_all_outputs"]
            compare(prefix + mode + "_hidden_increment", part, contrast, reference=contrast[0])
            hou = [mode + "_hou", mode + "_hou_released", mode + "_hou_unadjusted"]
            # evaluation records both the complete-case coverage and the excluded count.
            compare(prefix + mode + "_hou_available", part, ["E3", *hou])
        menu = part[part.menu_js.notna()]
        support[prefix + "given_menu_visible"] = _support(menu)
        if len(menu):
            compare(prefix + "given_menu_visible", menu,
                    ["E3", "menu_js", "first_token_js", "branch_disagreement", "given_specification"])
        if part.groupby("family").size().nunique() > 1:
            compare(prefix + "equal_family", part, keys, balance=True)
        for mask, subset in part.groupby("evidence", sort=True):
            name = prefix + "evidence/" + mask
            support[name] = _support(subset)
            compare(name, subset, keys)
        for same in (False, True):
            for known in range(3):
                subset = part[part.same.eq(same) & part.known.eq(known)]
                name = prefix + ("same" if same else "different") + f"_known_{known}"
                support[name] = _support(subset)
                if len(subset):
                    # A structural zero or one-class cell has undefined AUROC.
                    # Preserve its rates, allocation and paired accuracy intervals.
                    compare(name, subset, keys)
        print(section, "benefit AUROC / fixability AUROC / half-budget accuracy", flush=True)
        for scope in ("common", *MODES):
            for name, metrics in reports[prefix + scope]["methods"].items():
                if name == "E3" and scope != "common":
                    continue
                values = [metrics[k]["point"] for k in ("benefit_auc", "fixability_auc", "accuracy")]
                print(name, *["NA" if v is None else f"{v:.4f}" for v in values], flush=True)
    # Raw semantic entropy is an unsupervised baseline. SEP_high is an evaluation
    # label built from held-out entropy under each fold's train-only cutoff.
    report = dict(sep=sep_check, strata=support, reports=reports,
                  bootstrap_seed=BOOT_SEED, bootstrap_unit="family", requested_bootstraps=n_boot,
                  main_reference="E3", hidden_increment="all_combined minus all_outputs",
                  historical_access="original_mid uses the 48 synthetic calibration prompts",
                  broad_access="*_full, ambiguity, difference and sensitivity layers use broader development",
                  missing_hou="raw comparison on defined pairs only, flagged zero only in fitted features",
                  menu_access="given, complete temporal reference tables only")
    save(folder / "metrics.json", report)
    return report


def _fit_dir(root, panel, member, seed):
    require(member in MIDPOINT and seed in SEEDS, "Unregistered reader or sampling seed")
    return root / "runs/panel_fits" / panel / str(seed) / member


def _primary_signature(root, member):
    prior = load(root / "runs/fits" / member / "fit_manifest.json")
    require(prior["reader"] == member and prior["default_layer"] == 16, "Mismatched primary reader")
    return digest(prior["models"])


def _layers(run, frame, member, old):
    hidden = primary.layer_matrix(run, frame.pid, 16)
    middle = hidden if MIDPOINT[member] == 16 else primary.layer_matrix(run, frame.pid, MIDPOINT[member])
    frame["original_mid"] = old.decision_function(middle)
    return hidden


def _lock(folder, metadata):
    signature = digest(metadata)
    path = folder / "fit_manifest.json"
    if path.exists():
        require(load(path).get("signature") == signature, "Frozen panel fit already differs")
    save(path, {**metadata, "signature": signature})
    return signature


def _restore(folder, panel, member, seed):
    summary = load(folder / "fit_manifest.json")
    require(digest({k: v for k, v in summary.items() if k != "signature"}) == summary["signature"],
            "Panel fit metadata changed")
    require((summary["panel"], summary["member"], summary["seed"], summary["panel_code"]) ==
            (panel, member, seed, MAIN), "Frozen source, member or seed mismatch")
    models = {}
    for key, signature in summary["models"].items():
        state = load(folder / f"{key}.json")
        require(digest(state) == signature, f"Changed frozen {key}")
        models[key] = probes.restore(state)
    return summary, models


def run(panel, member, seed, *, root=ROOT, n_boot=1000):
    """Fit strictly matched development arms, store OOF predictions and lock transfer fits."""
    root = Path(root)
    require(panel == "main", "Training is restricted to the planned main development panel")
    folder = _fit_dir(root, panel, member, seed)
    start = time.monotonic()
    plan, links = _panel(root, panel)
    raw, semantic = _semantic(root, panel, member, seed, set(links.pid))
    original = _midpoint(root, member)
    prior = _primary_signature(root, member)
    full = pd.read_parquet(root / "runs/fits" / member / "predictions.parquet")
    frame = _merge(links, full, raw)
    require(frame.family.nunique() == 184 and len(frame) == 2944 and frame.pid.nunique() == 1656,
            "Wrong matched development cohort")
    primary.training_unit(frame)
    hidden = _layers(root / "runs/development" / member, frame, member, original)
    with threadpool_limits(limits=1, user_api="blas"):
        results, columns, sep_check = _fit(frame, hidden, member, seed)
    _validate_cohort(frame, plan)
    metadata = dict(
        panel=panel, panel_code=plan["code"], member=member, seed=seed, layer=16, midpoint=MIDPOINT[member],
        primary_models=prior, training_trials=plan["trial_ids"], training_families=sorted(set(frame.family)),
        fold_map=digest(sorted(set(zip(frame.family.tolist(), frame.fold.astype(int).tolist())))),
        predictor_columns=columns, stacks=_stacks(), semantic=semantic,
        target="strict replacement gain > 0", calibration="original_mid", support=_support(frame),
        models={k: digest(v.model.to_dict()) for k, v in results.items()},
    )
    metadata["models"]["original_mid"] = digest(original.to_dict())
    # Refuse to replace a different fit under a previously locked name.
    prior_path = folder / "fit_manifest.json"
    if prior_path.exists():
        require(load(prior_path)["signature"] == digest(metadata), "Run differs from the frozen panel")
    save(folder / "original_mid.json", original.to_dict())
    for key, result in results.items():
        primary.save_result(folder, key, result)
    frame.to_parquet(folder / "predictions.parquet", index=False)
    _lock(folder, metadata)
    print(member, seed, "matched models frozen in", round(time.monotonic() - start, 2), "s", flush=True)
    with threadpool_limits(limits=1, user_api="blas"):
        _assess(frame, folder, n_boot, sep_check)
    return frame


def _transfer_inputs(root, queues, member, links, raw, old, models, summary):
    """Read only pre-reply predictors, even when a queue is supplied as a merged parquet."""
    public, runs = [], []
    for queue in queues:
        run_dir = root / "runs" / queue / member
        path = run_dir / "unlabeled_predictions.parquet"
        if not path.is_file():
            path = run_dir / "predictions.parquet"
        inputs = pd.read_parquet(path, columns=BASE)
        subset = links[links.trial.isin(inputs.trial)]
        if subset.empty:
            continue
        part = _merge(subset, inputs, raw)
        hidden = _layers(run_dir, part, member, old)
        _predict(part, hidden, models, summary["predictor_columns"], summary["stacks"])
        part["SEP_margin"] = models["SEP"].decision_function(hidden)
        public.append(part)
        runs.append(run_dir)
    require(public, "Target queues cover no panel rows")
    public = pd.concat(public, ignore_index=True)
    require(public.trial.is_unique and set(public.trial) == set(links.trial), "Incomplete transfer queues")
    return public, runs


def _transfer_outcomes(public, runs):
    tables = []
    for directory in runs:
        path = directory / "outcomes.parquet"
        if not path.is_file():
            path = directory / "predictions.parquet"
        table = pd.read_parquet(path)
        keep = table.trial.isin(public.trial) & table.rule.eq("strict")
        tables.append(table.loc[keep].drop(columns=BASE[2:], errors="ignore"))
    labels = pd.concat(tables, ignore_index=True)
    frame = public.merge(labels, on=["trial", "pid"], validate="one_to_one")
    require(len(frame) == len(public) and not frame.split.eq("development").any(),
            "Incomplete transfer outcomes or training rows in target")
    return frame


def apply(panel, target_panel, member, seed, *, queue="transfer", root=ROOT, n_boot=1000):
    """Evaluate frozen development models without reading target labels before prediction.

    Use queue='transfer' or supply a sequence of disjoint future queue names.
    """
    require(panel == "main" and panel != target_panel, "Choose a distinct transfer panel")
    root = Path(root)
    source = _fit_dir(root, panel, member, seed)
    folder = _fit_dir(root, target_panel, member, seed)
    summary, models = _restore(source, panel, member, seed)
    require(summary["primary_models"] == _primary_signature(root, member), "Broader training fits changed")
    old = models.pop("original_mid")
    plan, links = _panel(root, target_panel)
    raw, semantic = _semantic(root, target_panel, member, seed, set(links.pid))
    queues = [queue] if isinstance(queue, str) else list(queue)
    require(queues and len(queues) == len(set(queues)) and "development" not in queues, "Invalid transfer queue")
    public, runs = _transfer_inputs(root, queues, member, links, raw, old, models, summary)
    folder.mkdir(parents=True, exist_ok=True)
    public.to_parquet(folder / "unlabeled_predictions.parquet", index=False)
    frame = _transfer_outcomes(public, runs)
    require(set(frame.family).isdisjoint(summary["training_families"]), "Family crossed transfer boundary")
    _validate_cohort(frame, plan)
    frame["SEP_high"] = models["SEP"].target(frame.se)
    check = {}
    for label, column in (("target", "SEP_high"), ("benefit", "helps")):
        check[label] = probes._metrics(frame[column].to_numpy(dtype=int), frame.SEP.to_numpy(),
                                      frame.SEP_margin.to_numpy())
    frame.to_parquet(folder / "predictions.parquet", index=False)
    save(folder / "transfer_manifest.json", dict(
        source=summary["signature"], target=target_panel, panel_code=plan["code"],
        member=member, seed=seed, queues=queues, semantic=semantic, support=_support(frame),
        training_family_overlap=0, refitted=False))
    with threadpool_limits(limits=1, user_api="blas"):
        _assess(frame, folder, n_boot, check)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["main"])
    parser.add_argument("member", choices=tuple(MIDPOINT))
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--target", help="Distinct panel to score with frozen fits")
    parser.add_argument("--queue", nargs="+", default=["transfer"])
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    if args.target:
        apply(args.panel, args.target, args.member, args.seed, queue=args.queue, n_boot=args.n_boot)
    else:
        run(args.panel, args.member, args.seed, n_boot=args.n_boot)
