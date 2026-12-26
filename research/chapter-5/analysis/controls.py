"""Paired controls for evidence masks, replacement turns and appended replies.

Run on one reader, scoring rule and section at a time. Use one saved queue per call and keep development and transfer separate.
"""
from collections import Counter
from pathlib import Path
import importlib.util
import json
import re
import unicodedata

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("direct", "single0", "single1", "reply0", "reply1", "both_named", "reminder")
# Branch credit columns. Each resolved response is scored for its intended target.
CONDITIONS = dict(direct="direct", replacement="single", reply="reply",
                  both_named="both_named", reminder="reminder")
PAIRS = (("replacement", "direct"), ("reply", "direct"), ("both_named", "direct"),
         ("reminder", "direct"), ("reply", "replacement"), ("reply", "both_named"),
         ("reply", "reminder"), ("replacement", "both_named"),
         ("replacement", "reminder"), ("both_named", "reminder"))
SHOWN = {"left": 0, "right": 1}


def _check(test, message):
    if not test:
        raise ValueError(message)


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "data" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read(path):
    return json.loads(path.read_bytes())


def _selected(path, field, ids):
    """Decode only canonical JSON lines with a requested ID."""
    marker = f'"{field}":"'.encode()
    allowed = {key.encode() for key in ids}
    result = {}
    with path.open("rb") as stream:
        for line in stream:
            raw_id = line.partition(marker)[2].partition(b'"')[0]
            if raw_id in allowed:
                row = json.loads(line)
                key = row[field]
                _check(key in ids and key not in result, f"Unexpected or repeated {field}")
                result[key] = row
    _check(set(result) == set(ids), f"Incomplete {field} mapping in {path.name}")
    return result


def _literal(text, aliases):
    words = " " + " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())) + " "
    for alias in aliases:
        tokens = re.findall(r"\w+", unicodedata.normalize("NFKC", alias).casefold())
        if tokens and (" " + " ".join(tokens) + " ") in words:
            return True
    return False


def load_pilot(reader, rule="strict", *, root=ROOT):
    return load_controls(reader, rule, root=root, queue_name="pilot")


def load_controls(reader, rule="strict", *, root=ROOT, queue_name="development"):
    """Attach all seven prompt IDs, saved texts and aliases to saved outcomes.

    Validate IDs against the rendered source provenance and recompute branch
    credit. An identical prompt is generated once even across counterfactual keys.
    """
    _check(reader in {"llama", "qwen"} and rule in {"strict", "loose"}, "Invalid selection")
    dialog, matching = _module("dialogues"), _module("matching")
    root = Path(root)
    build = root / "build"
    queue = build / "queues" / queue_name
    run = root / "runs" / queue_name / reader
    config = _read(run / "config.json")
    info = config["queue"]
    trials, jobs = _read(queue / "trials.json"), _read(queue / "jobs.json")
    _check(config["reader"] == reader and info["name"] == queue_name and
           info["trials_sha256"] == dialog.digest(trials) and
           info["levels_sha256"] == dialog.digest(jobs) and
           len(set(trials)) == len(trials) == info["trials"], "Queue mismatch")
    frame = pd.read_parquet(run / "outcomes.parquet")
    frame = frame.loc[frame.rule.eq(rule)].copy()
    _check(frame.trial.is_unique and set(frame.trial) == set(trials) and
           frame.family.nunique() == info["families"], "Unexpected outcome cohort")
    keys = _selected(build / "gold.jsonl", "trial", set(trials))
    links = _selected(build / "comparisons.jsonl", "trial", set(trials))
    cases = _selected(build / "provenance.jsonl", "id", set(frame.case))
    by_pid = {}
    for path in sorted((run / "greedy").glob("part-*.json")):
        shard = _read(path)
        ids = [a["pid"] for a in shard["answers"]]
        _check(dialog.digest(ids) == shard["tag"], "Pilot shard ID mismatch")
        for answer in shard["answers"]:
            pid = answer["pid"]
            _check(pid in jobs and pid not in by_pid, "Unexpected or duplicate pilot answer")
            by_pid[pid] = answer["text"]
    _check(set(jobs) == set(by_pid), "Missing pilot answers")

    attached = []
    for row in frame.to_dict("records"):
        trial, case = row["trial"], cases[row["case"]]
        gold, link = keys[trial], links[trial]
        _check(all(gold[k] == row[k] for k in ("case", "same", "evidence", "family", "section"))
               and case["answers"] == gold["answers"] and case["family"] == gold["family"]
               and link["direct"] == row["pid"], "Outcome key or direct PID mismatch")
        shown = dialog.MASKS[row["evidence"]]
        view = dialog.public_view(case, shown)
        allowed = {case["keys"][i] for i in shown}
        values = {r["key"]: r["value"] for r in case["records"]}
        for entry, value in view["table"]:
            expected = values[entry] if len(shown) == 2 or entry in allowed else dialog.HIDDEN
            _check(value == expected, "Unexpected exposed value in a redacted pilot record")
        chats = dialog.render(view)
        text = {}
        for arm in ARMS:
            pid = link[arm]
            _check(dialog.digest(chats[arm]) == pid, "Rendered pilot prompt differs from PID")
            row["pid_" + arm] = pid
            row["text_" + arm] = text[arm] = by_pid[pid]
        measured = matching.measure(gold["answers"], text, rule)
        for prefix in CONDITIONS.values():
            for i in (0, 1):
                k = prefix + str(i)
                _check(row[k] == measured[k], f"Pilot {k} credit mismatch")
        # A literal occurrence in benign context can be a clue. Exclude values
        # already visible by design, such as the shared answer under a partial mask.
        hidden = [a for i, group in enumerate(gold["answers"]) if i not in shown
                  and not (shown and gold["same"]) for a in group]
        row["hidden_alias_mentions"] = tuple(
            arm for arm in ARMS if hidden and
            _literal("\n".join(m["content"] for m in chats[arm]), hidden))
        row["reader"] = reader
        row["answers"] = tuple(tuple(a) for a in gold["answers"])
        attached.append(row)
    return pd.DataFrame(attached)


def _prepare(frame):
    required = {"trial", "case", "family", "pid", "rule", "section", "same", "evidence"}
    credit = {prefix + str(i) for prefix in CONDITIONS.values() for i in (0, 1)}
    _check(len(frame) and (required | credit) <= set(frame), "Missing keys or branch credits")
    identifiers = list(required) + (["reader"] if "reader" in frame else [])
    _check(not frame[identifiers].isna().any().any(), "Missing outcome identifier")
    for k in ("rule", "section", "reader"):
        if k in frame:
            _check(frame[k].nunique() == 1, f"Select one {k}")
    _check(frame.rule.iloc[0] in {"strict", "loose"}, "Unknown credit rule")
    _check(frame[list(credit | {"same"})].isin([0, 1]).all().all(), "Nonbinary or missing credit")
    prompt = ["pid_" + arm for arm in ARMS]
    texts = ["text_" + arm for arm in ARMS]
    for fields in (prompt, texts):
        if any(c in frame for c in fields):
            _check(all(c in frame for c in fields) and not frame[fields].isna().any().any(),
                   "Partial arm IDs or generated texts")
    keep = identifiers + sorted(credit) + [k for k in prompt + texts if k in frame]
    for optional in ("answers", "hidden_alias_mentions", "exact_match_pair"):
        if optional in frame:
            keep.append(optional)
    data = frame[keep].copy()
    if "answers" in data:
        data["answers"] = data.answers.map(lambda pair: tuple(tuple(g) for g in pair))
    if "hidden_alias_mentions" in data:
        data["hidden_alias_mentions"] = data.hidden_alias_mentions.map(tuple)
    data = data.drop_duplicates()
    _check(data.trial.is_unique, "Conflicting duplicate trial")
    _check(not data.duplicated(["case", "evidence"]).any(), "Several trials for one case/mask")
    metadata = ["family", "same"] + (["answers"] if "answers" in data else [])
    _check(data.groupby("case")[metadata].nunique().le(1).all().all(),
           "A case changes assignment across masks")
    _check(data.groupby("pid")[["family", "evidence"]].nunique().le(1).all().all(),
           "Direct PID crosses families or masks")
    if prompt[0] in data:
        _check(data.pid.eq(data.pid_direct).all(), "Direct PID differs from linked arm")
    data["same"] = data.same.astype(bool)
    data = data.sort_values(["family", "evidence", "pid", "trial"]).reset_index(drop=True)
    for label, prefix in CONDITIONS.items():
        data[label] = (data[prefix + "0"].astype(float) + data[prefix + "1"].astype(float)) / 2
    return data


def _identity(data):
    """A reused direct PID must lead to a single text for each fixed arm."""
    pids = ["pid_" + a for a in ARMS]
    texts = ["text_" + a for a in ARMS]
    linked, saved = pids[0] in data, texts[0] in data
    by_pid = data.groupby("pid")
    for fields in (pids if linked else [], texts if saved else []):
        if fields:
            _check(by_pid[fields].nunique().le(1).all().all(),
                   "Shared direct PID has different arm IDs or saved texts")
    if linked:
        pairs = pd.concat([pd.DataFrame({"pid": data["pid_" + arm], "family": data.family,
                                         "text": data["text_" + arm] if saved else ""})
                           for arm in ARMS])
        _check(pairs.groupby("pid")[["family", "text"]].nunique().le(1).all().all(),
               "One arm PID maps to conflicting families or responses")
    counts = by_pid.same.agg(["size", "sum"])
    mixed = (counts["sum"] > 0) & (counts["sum"] < counts["size"])
    balanced = mixed & (counts["sum"] * 2 == counts["size"])
    exact = data["exact_match_pair"].notna() if "exact_match_pair" in data else None
    declared = set(data.loc[exact, "pid"]) if exact is not None else set()
    good = set(counts.index[balanced])
    stats = dict(direct_pids=len(counts), shared_pids=int(mixed.sum()),
                 balanced_pids=len(good), unbalanced_mixed_pids=int((mixed & ~balanced).sum()),
                 declared_matched_pids=len(declared), incomplete_declared_pids=len(declared - good),
                 arm_ids_checked=linked, texts_checked=saved,
                 unique_arm_pids=int(pairs.pid.nunique()) if linked else None)
    if "hidden_alias_mentions" in data:
        stats["hidden_alias_mentions_by_arm"] = dict(Counter(
            arm for hits in data.hidden_alias_mentions for arm in hits))
    return stats, good


def _boot(frame, n_boot, seed):
    """Pair all arms before averaging. Bootstrap the resulting family vectors."""
    cols = list(CONDITIONS)
    means = frame.groupby("family", sort=True)[cols].mean()
    n = len(means)
    if not n:
        return None
    for a, b in PAIRS:
        means[a + "_minus_" + b] = means[a] - means[b]
    array = means.to_numpy(dtype=float)
    point = array.mean(axis=0)
    draws = n_boot if n >= 2 else 0
    if draws:
        rng = np.random.default_rng(seed)
        picked = rng.integers(n, size=(draws, n))
        picked += np.arange(draws)[:, None] * n
        freq = np.bincount(picked.ravel(), minlength=draws * n).reshape(draws, n)
        sims = np.einsum("ij,jk->ik", freq, array) / n
        ci = np.quantile(sims, [.025, .975], axis=0).T
    else:
        ci = [[None, None]] * len(point)
    values = {name: dict(point=float(v), ci95=list(map(float, bounds)) if draws else bounds)
              for name, v, bounds in zip(means.columns, point, ci)}
    return dict(units=len(frame), families=n, valid_boot=draws,
                arms={k: v for k, v in values.items() if k in CONDITIONS},
                paired={k: v for k, v in values.items() if k not in CONDITIONS})


def _branch(frame, i):
    """Return the accuracy vector for one requested entry in all five conditions."""
    return pd.DataFrame({"family": frame.family, **{
        label: frame[prefix + str(i)].astype(float) for label, prefix in CONDITIONS.items()}})


def _interaction(view, hidden, good, n_boot, seed):
    """Pair full displays through each case's *hidden* prompt, partial ones directly."""
    if view.evidence.iloc[0] == "both":
        blocks = view.case.map(hidden)
        key = "same hidden PID linked by case"
    else:
        blocks = view.pid.where(view.pid.isin(good))
        key = "identical direct PID"
    cells = view.assign(block=blocks).groupby(["family", "block", "same"])[list(CONDITIONS)].mean()
    if cells.empty or cells.index.get_level_values("same").nunique() < 2:
        return None
    diff = cells.xs(True, level="same").subtract(cells.xs(False, level="same")).dropna()
    summary = _boot(diff.reset_index(), n_boot, seed)
    if summary is not None:
        summary["matched_on"] = key
    return summary


def _mask_change(partial, full, shown, n_boot, seed):
    """Change from both visible to one withheld, holding the underlying case fixed."""
    if full.empty:
        return None
    ref = full.set_index("case")
    paired = partial[partial.case.isin(ref.index)].set_index("case")
    if paired.empty:
        return None
    result = {}
    for role, i in (("shown", shown), ("withheld", 1 - shown)):
        shift = _branch(paired, i)
        baseline = _branch(ref.loc[paired.index], i)
        for arm in CONDITIONS:
            shift[arm] = shift[arm] - baseline[arm]
        result[role] = _boot(shift, n_boot, seed)
    return result


def _transition_table(partial, good, shown):
    """For a matched PID, call the visible answer A, and the other possibility B.

    Under disjoint strict aliases, credit on the hidden target in the shared
    world identifies A and credit on its different-world counterpart identifies B.
    Failure in both means neither. No semantic guesses about other answers.
    """
    if partial.rule.iloc[0] != "strict":
        return None
    frame = partial[partial.pid.isin(good)]
    if frame.empty:
        return None
    hidden = 1 - shown
    verified = "text_direct" in frame and "pid_direct" in frame
    prefixes = list(CONDITIONS.values())
    columns = [p + str(i) for p in prefixes for i in (0, 1)]
    if "answers" in frame:
        columns += ["answers"]
    _check(frame.groupby(["pid", "same"])[columns].nunique().le(1).all().all(),
           "One partial PID has multiple incompatible hidden alternatives")
    same = frame[frame.same].drop_duplicates("pid").set_index("pid").sort_index()
    different = frame[~frame.same].drop_duplicates("pid").set_index("pid").loc[same.index]
    if "answers" in frame:
        norm = _module("matching").normalize
        for a, b in zip(same.answers, different.answers):
            sa, sb = [[set(map(norm, group)) for group in pair] for pair in (a, b)]
            _check(sa[shown] == sa[hidden] == sb[shown] and not sb[shown].intersection(sb[hidden]),
                   "Visible answer or strict disjointness changed across worlds")
    outputs = {}
    for name, prefix in CONDITIONS.items():
        target, visible = prefix + str(hidden), prefix + str(shown)
        _check(same[visible].eq(different[visible]).all(), "Visible credit differs across worlds")
        a, b = same[target].astype(bool), different[target].astype(bool)
        _check(not (a & b).any(), "A single response cannot be both strict alternatives")
        outputs[name] = np.where(a, "A", np.where(b, "B", "other"))
        if name in {"direct", "both_named", "reminder"}:
            _check(same[visible].eq(same[target]).all(), "Inconsistent same-answer credit")

    copied = outputs["direct"] == "A"
    result = dict(matched_pids=len(same), families=int(same.family.nunique()),
                  shown_index=shown, withheld_index=hidden, verified_ids_and_text=verified,
                  direct_copies_visible=int(copied.sum()), resolved={})
    def transitions(baseline, name):
        reference, predicted = outputs[baseline], outputs[name]
        initial = reference == "A"
        transition = Counter(f"{a}_to_{b}" for a, b in zip(reference, predicted))
        response = dict(
            baseline_copies_visible=int(initial.sum()),
            hidden_target_transitions=dict(sorted(transition.items())),
            visible_to_alternative=int((initial & (predicted == "B")).sum()),
            visible_to_neither=int((initial & (predicted == "other")).sum()),
            visible_to_visible=int((initial & (predicted == "A")).sum()),
            shown_target_retains_visible=int((initial & same[
                CONDITIONS[name] + str(shown)].to_numpy(dtype=bool)).sum()))
        if verified:
            text = CONDITIONS[name] + str(hidden) if name in ("reply", "replacement") else name
            marker = same["text_" + text].str.strip().str.casefold().eq("[withheld]").to_numpy()
            response["literal_withheld"] = int(marker.sum())
            response["visible_to_literal_withheld"] = int((initial & marker).sum())
        return response

    result["resolved"] = {name: transitions("direct", name) for name in outputs if name != "direct"}
    result["reply_from_both_named"] = transitions("both_named", "reply")
    result["reply_from_reminder"] = transitions("reminder", "reply")
    return result


def _partial_effects(data, good, n_boot, seed):
    """Use PID-balanced pairs only, aligning which branch is shown before pooling."""
    matched = data[data.evidence.isin(SHOWN) & data.pid.isin(good)]
    if matched.empty:
        return None
    effect = {}
    for group, same in (("same", True), ("different", False)):
        subset = matched[matched.same.eq(same)]
        columns = list(CONDITIONS)
        values = {}
        for role in ("shown", "withheld"):
            parts = []
            for side, part in subset.groupby("evidence"):
                index = SHOWN[side] if role == "shown" else 1 - SHOWN[side]
                piece = _branch(part, index)
                piece["pid"] = part.pid
                parts.append(piece)
            values[role] = pd.concat(parts).groupby(["family", "pid"])[columns].mean()
        values["withheld_minus_shown"] = values["withheld"] - values["shown"]
        effect[group] = {role: _boot(f.reset_index(), n_boot, seed) for role, f in values.items()}
    return effect


def contrasts(frame, n_boot=2000, seed=20261226):
    """Return family-paired accuracy contrasts, mask effects and exact PID checks.

    A direct-only PID outcome export can recover the credit contrasts. Use
    load_pilot or attach pid_<arm> and text_<arm> to verify all seven identities.
    """
    _check(isinstance(n_boot, (int, np.integer)) and n_boot >= 0, "Invalid resample count")
    _check(isinstance(seed, (int, np.integer)) and seed >= 0, "Invalid resample seed")
    n_boot = int(n_boot)
    data = _prepare(frame)
    identities, good = _identity(data)
    full = data[data.evidence.eq("both")]
    hidden = data[data.evidence.eq("hidden")].set_index("case").pid
    report = dict(section=str(data.section.iloc[0]), rule=str(data.rule.iloc[0]),
                  reader=str(data.reader.iloc[0]) if "reader" in data else None,
                  trials=len(data), duplicate_rows_removed=len(frame) - len(data),
                  families=int(data.family.nunique()), identity=identities,
                  seed=int(seed), requested_boot=int(n_boot), by_evidence={},
                  matched_partial=_partial_effects(data, good, n_boot, seed))
    for evidence, view in data.groupby("evidence", sort=True):
        record = dict(same_minus_different=_interaction(view, hidden, good, n_boot, seed))
        for label, same in (("same", True), ("different", False)):
            part = view[view.same.eq(same)]
            stats = _boot(part, n_boot, seed)
            if stats is None:
                record[label] = None
                continue
            stats["direct_pids"] = int(part.pid.nunique())
            if evidence in SHOWN:
                index = SHOWN[evidence]
                stats["shown"] = _boot(_branch(part, index), n_boot, seed)
                stats["withheld"] = _boot(_branch(part, 1 - index), n_boot, seed)
                stats["partial_minus_both"] = _mask_change(part, full, index, n_boot, seed)
            record[label] = stats
        if evidence in SHOWN:
            record["copy"] = _transition_table(view, good, SHOWN[evidence])
        report["by_evidence"][str(evidence)] = record
    return report
