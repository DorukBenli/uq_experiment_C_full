"""Paired family-bootstrap evaluation of fixed, out-of-sample forecasts.

Only pass a single reader, slice and seed. No prediction fitting or threshold
tuning occurs here. Higher scores always mean more expected benefit from asking.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


LABELS = ("direct0", "direct1", "single0", "single1", "direct_accuracy",
          "clarified_accuracy", "gain", "helps", "harm", "known", "same")
CONTROLS = ("no_ask", "random_half", "hindsight_best_half", "always_ask")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _vector(values, name):
    values = np.asarray(values, dtype=np.float64)
    _require(values.ndim == 1 and values.size and np.isfinite(values).all(),
             f"{name} must be a nonempty finite vector")
    return values


def _groups(labels, n):
    if labels is None:
        return np.zeros(n, dtype=int)
    values = pd.Series(labels)
    _require(len(values) == n and not values.isna().any(), "Missing or misaligned groups")
    return pd.factorize(values, sort=True)[0]


def _groups_of(codes):
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)


def allocate_half(scores, topics=None, *, weights=None):
    """Selection probabilities with exactly half the mass in each group.

    There is no outcome argument. Equal scores at the boundary get equal shares.
    """
    scores = _vector(scores, "scores")
    n = len(scores)
    mass = np.ones(n) if weights is None else _vector(weights, "weights")
    _require(len(mass) == n and (mass > 0).all(), "Expected one positive weight per score")
    result = np.zeros(n, dtype=float)
    for ix in _groups_of(_groups(topics, n)):
        order = ix[np.argsort(-scores[ix], kind="stable")]
        budget = mass[ix].sum() / 2
        cut = scores[order[np.searchsorted(np.cumsum(mass[order]), budget)]]
        high, tied = scores[ix] > cut, scores[ix] == cut
        fraction = (budget - mass[ix[high]].sum()) / mass[ix[tied]].sum()
        result[ix] = high + np.clip(fraction, 0, 1) * tied
    return result


def matched_allocation(allocation, topics, pre):
    """Post-hoc randomization expectation within topic × initial correctness."""
    a, pre = _vector(allocation, "allocation"), _vector(pre, "pre")
    _require(len(a) == len(pre) and np.isin(pre, [0, 1]).all(), "Invalid initial correctness")
    _require(((a >= 0) & (a <= 1)).all(), "Selection probabilities must be in [0,1]")
    strata = 2 * _groups(topics, len(a)) + pre.astype(int)
    return np.bincount(strata, weights=a)[strata] / np.bincount(strata)[strata]


def _clean(frame, methods, group, labels):
    """All methods use one common finite cohort, with explicit missing counts."""
    _require(isinstance(frame, pd.DataFrame) and frame.columns.is_unique,
             "Expected a DataFrame with unique columns")
    if isinstance(methods, dict):
        names = dict(methods)
    else:
        methods = [methods] if isinstance(methods, str) else list(methods)
        names = dict(zip(methods, methods))
        _require(len(names) == len(methods), "Duplicate method names")
    reserved = set(labels) | {"trial", group}
    _require(names and all(isinstance(k, str) and k and k not in CONTROLS for k in names),
             "Provide distinct nonempty method names outside the control names")
    _require(all(isinstance(c, str) and c not in reserved for c in names.values()),
             "A label or identifier cannot be a prediction column")
    missing = (set(names.values()) | reserved) - set(frame.columns)
    _require(not missing, f"Missing columns {sorted(missing)}")
    _require(not frame[["trial", group]].isna().any().any(), "Missing trial or group")
    _require(frame["trial"].is_unique, "Duplicate trial. Separate readers, slices and seeds.")

    def numeric(column):
        return pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float, na_value=np.nan)

    y = {name: numeric(name) for name in labels}
    scores = {k: numeric(c) for k, c in names.items()}
    label_ok = np.logical_and.reduce([np.isfinite(v) for v in y.values()])
    score_ok = np.logical_and.reduce([np.isfinite(v) for v in scores.values()])
    keep = label_ok & score_ok
    codes = _groups(frame.loc[keep, group], int(keep.sum()))
    coverage = dict(input_rows=len(frame), input_groups=int(frame[group].nunique()),
                    used_rows=int(keep.sum()), used_groups=int(len(np.unique(codes))),
                    dropped_rows=int((~keep).sum()),
                    incomplete_labels=int((~label_ok).sum()),
                    incomplete_predictions=int((~score_ok).sum()),
                    missing_labels={k: int((~np.isfinite(v)).sum()) for k, v in y.items()},
                    missing_predictions={k: int((~np.isfinite(v)).sum()) for k, v in scores.items()})
    return codes, {k: v[keep] for k, v in y.items()}, {k: v[keep] for k, v in scores.items()}, coverage


def _binary(*vectors):
    _require(all(np.isin(v, (0, 1)).all() for v in vectors), "Expected binary outcomes")


@dataclass
class _Outcomes:
    direct: np.ndarray
    gain: np.ndarray
    wrong: np.ndarray
    fixes: np.ndarray
    harms: np.ndarray
    branches: int

    @property
    def positive(self):
        return self.gain > 0


def _qa_outcomes(y):
    d0, d1, s0, s1 = (y[k] for k in ("direct0", "direct1", "single0", "single1"))
    _binary(d0, d1, s0, s1, y["same"])
    direct, clarified = (d0 + d1) / 2, (s0 + s1) / 2
    gain = clarified - direct
    expected = dict(direct_accuracy=direct, clarified_accuracy=clarified, gain=gain,
                    helps=gain > 0, harm=gain < 0, known=s0 + s1)
    for key, values in expected.items():
        _require(np.array_equal(y[key], values), f"Inconsistent derived label {key}")
    _require(not ((y["same"] == 1) & (d0 != d1)).any(), "Same answers disagree on direct credit")
    return _Outcomes(direct, gain, 2 - d0 - d1, (1 - d0) * s0 + (1 - d1) * s1,
                     d0 * (1 - s0) + d1 * (1 - s1), 2)


def _support(out, codes, rows, weight):
    wrong = out.wrong[rows]
    fixed = out.fixes[rows]
    gain = out.gain[rows]
    groups = codes[rows]
    w = weight[rows]
    denominators = dict(states=float(w.sum()), positive=float(w[gain > 0].sum()),
                        negative=float(w[gain <= 0].sum()), initially_wrong=float(w @ wrong),
                        initially_right=float(w @ (out.branches - wrong)),
                        corrected=float(w @ fixed), persistent=float(w @ (wrong - fixed)))
    return dict(states=len(rows), groups=len(np.unique(groups)), weighted_mass=denominators,
                positive_states=int((gain > 0).sum()), negative_states=int((gain <= 0).sum()),
                positive_groups=len(np.unique(groups[gain > 0])),
                harmed_states=int((gain < 0).sum()), tied_states=int((gain == 0).sum()),
                initially_wrong=int(wrong.sum()), corrected=int(fixed.sum()),
                persistent=int((wrong - fixed).sum()),
                corrected_groups=len(np.unique(groups[fixed > 0])),
                persistent_groups=len(np.unique(groups[wrong > fixed])),
                initially_right=int((out.branches - wrong).sum()),
                harmed_branches=int(out.harms[rows].sum()))


def _draws(groups, n_boot, seed):
    """One vector of whole-group multiplicities per replicate. Row zero is observed."""
    rng = np.random.default_rng(seed)
    counts = np.ones((n_boot + 1, groups), dtype=np.float64)
    for start in range(1, n_boot + 1, 128):
        block = counts[start:start + 128]
        ids = rng.integers(groups, size=block.shape)
        ids += np.arange(len(block))[:, None] * groups
        block[:] = np.bincount(ids.ravel(), minlength=block.size).reshape(block.shape)
    return counts


def _ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def _sum(matrix, v):
    return np.einsum("ij,j->i", matrix, v, optimize=False)


def _summary(values):
    valid = values[1:][np.isfinite(values[1:])]
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                ci95=np.quantile(valid, [.025, .975]).tolist() if len(valid) else [None, None],
                valid_boot=int(len(valid)))


class _Ranking:
    """Sort scores once. Collapse exact ties before any weighted comparison."""
    def __init__(self, scores):
        self.order = np.argsort(-scores, kind="stable")
        ordered = scores[self.order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        self.scores = ordered[self.starts]
        lengths = np.diff(np.r_[self.starts, len(ordered)])
        self.group = (np.repeat(np.arange(len(lengths)), lengths)
                      if len(lengths) != len(ordered) else None)

    def collapse(self, values):
        if self.group is None:
            return values
        return np.add.reduceat(values, self.starts, axis=1)

    def expand(self, values):
        if self.group is None:
            return values
        return values[:, self.group]

    def auc(self, weights, positives, negatives):
        """Weighted positive-negative concordance, with 1/2 credit for ties."""
        pos = self.collapse(weights * positives)
        neg = self.collapse(weights * negatives)
        before = np.cumsum(pos, axis=1) - .5 * pos
        numerator = np.einsum("ij,ij->i", neg, before)
        return _ratio(numerator, pos.sum(axis=1) * neg.sum(axis=1))

    def cutoff(self, weights):
        mass = self.collapse(weights)
        through = np.cumsum(mass, axis=1)
        half = .5 * weights.sum(axis=1, keepdims=True)
        # If exactly half ends between score groups, the median is the midpoint.
        above = through <= half * (1 + 2e-12)
        fraction = np.divide(half - through + mass, mass, out=np.zeros_like(mass), where=mass > 0)
        np.clip(fraction, 0, 1, out=fraction)
        fraction[above] = 1.
        return self.expand(fraction), self.expand(above)

    def boundary(self, weights):
        mass = self.collapse(weights[None, :])[0]
        half = mass.sum() / 2
        through = np.cumsum(mass)
        cut = int(np.searchsorted(through, half * (1 - 2e-12)))
        score = self.scores[cut]
        share = np.clip((half - through[cut] + mass[cut]) / mass[cut], 0., 1.)
        at_gap = cut + 1 < len(mass) and abs(through[cut] - half) <= 2e-12 * half
        median = score / 2 + self.scores[cut + 1] / 2 if at_gap else score
        end = self.starts[cut + 1] if cut + 1 < len(mass) else len(weights)
        return dict(median=float(median), cutoff=float(score),
                    tied_states=int(end - self.starts[cut]), cutoff_fraction=float(share))


class _Study:
    """Hold predictions fixed and use the same family draws for every method."""
    def __init__(self, out, codes, counts, balance):
        self.out, self.codes, self.counts = out, codes, counts
        self.weight = 1 / np.bincount(codes)[codes] if balance else np.ones(len(codes))
        self.balance = balance
        self.mass = self.total(np.ones(len(codes)))
        self.direct = self.total(out.direct) / self.mass
        self.wrong = self.total(out.wrong)
        self.right = self.total(out.branches - out.wrong)

    def total(self, values, *, raw=False):
        weights = values if raw else values * self.weight
        group_total = np.bincount(self.codes, weights=weights)
        return _sum(self.counts, group_total)

    def fixed(self, selection):
        """Policy constant within a group across bootstrap draws."""
        out = self.out
        return dict(
            accuracy=self.direct + self.total(selection * out.gain) / self.mass,
            ask_fraction=self.total(selection) / self.mass,
            fix_rate=_ratio(self.total(selection * out.fixes), self.wrong),
            harm_rate=_ratio(self.total(selection * out.harms), self.right),
            selected_fixes=self.total(selection * out.fixes, raw=True),
            selected_harms=self.total(selection * out.harms, raw=True),
            selected_turns=self.total(selection, raw=True))

    def ranked(self, scores, slices, *, replay=False, hindsight=False):
        """Recompute the population half-budget boundary in every bootstrap draw."""
        rank = _Ranking(scores)
        order, out = rank.order, self.out
        base = self.weight[order]
        codes = self.codes[order]
        benefit = out.positive[order]
        fixes, harms, gain = out.fixes[order], out.harms[order], out.gain[order]
        persistent = out.wrong[order] - fixes
        flags = {name: np.flatnonzero(mask[order]) for name, mask in slices.items()}
        denominator = {name: self.total(mask) for name, mask in slices.items()}
        result = {}
        # Chunking bounds the temporary storage for sorted weights and tie masses.
        step = max(1, min(256, 200_000 // len(codes)))
        for start in range(0, len(self.counts), step):
            ix = slice(start, start + step)
            raw = np.ascontiguousarray(self.counts[ix, codes])
            weights = raw * base if self.balance else raw
            block = {}
            if not hindsight:
                # Historical ClariQ AUROC pools conversations even though
                # allocation is per-topic and accuracy weights topics equally.
                auc_w = raw if replay else weights
                block["benefit_auc"] = rank.auc(auc_w, benefit, ~benefit)
                block["fixability_auc"] = rank.auc(auc_w, fixes, persistent)
            if not replay:
                share, above = rank.cutoff(weights)
                selected_raw = share * raw
                selected = selected_raw * base if self.balance else selected_raw
                block.update(
                    accuracy=self.direct[ix] + _sum(selected, gain) / self.mass[ix],
                    ask_fraction=selected.sum(axis=1) / self.mass[ix],
                    fix_rate=_ratio(_sum(selected, fixes), self.wrong[ix]),
                    harm_rate=_ratio(_sum(selected, harms), self.right[ix]),
                    selected_fixes=_sum(selected_raw, fixes),
                    selected_harms=_sum(selected_raw, harms),
                    selected_turns=selected_raw.sum(axis=1))
                if flags:
                    flagged = above * weights
                    for name, columns in flags.items():
                        num = flagged[:, columns].sum(axis=1) if name != "all" else flagged.sum(axis=1)
                        block["above/" + name] = _ratio(num, denominator[name][ix])
            for key, values in block.items():
                if key not in result:
                    result[key] = np.empty(len(self.counts))
                result[key][ix] = values

        boundary = None if replay else rank.boundary(base)
        if replay:
            policy = allocate_half(scores, self.codes)
            matched = matched_allocation(policy, self.codes, out.direct)
            result.update(self.fixed(policy))
            diagnostic = self.fixed(matched)
            result["selected_initial_errors"] = self.total(policy * out.wrong, raw=True)
            result["selected_initial_correct"] = self.total(policy * out.direct, raw=True)
            result["error_selection_rate"] = _ratio(result["selected_initial_errors"],
                                                    self.total(out.wrong, raw=True))
            result["matched_accuracy"] = diagnostic["accuracy"]
            result["accuracy_minus_matched"] = result["accuracy"] - diagnostic["accuracy"]
            result["matched_fixes"] = diagnostic["selected_fixes"]
            result["matched_harms"] = diagnostic["selected_harms"]
            result["extra_fix_contribution"] = self.total((policy - matched) * out.fixes) / self.mass
            result["avoided_harm_contribution"] = self.total((matched - policy) * out.harms) / self.mass
        return result, boundary


def _report(values, boundary=None):
    summary = {k: _summary(v) for k, v in values.items() if not k.startswith("above/")}
    flags = {k[6:]: _summary(v) for k, v in values.items() if k.startswith("above/")}
    if flags:
        summary["above_median"] = flags
    if boundary is not None:
        summary["boundary"] = boundary
    return summary


def _run(frame, methods, seed, n_boot, reference, balance, replay):
    _require(isinstance(n_boot, (int, np.integer)) and n_boot >= 0,
             "n_boot must be a nonnegative integer")
    _require(isinstance(seed, (int, np.integer)) and seed >= 0, "Use a nonnegative integer seed")
    group = "topic_id" if replay else "family"
    labels = ("pre", "post") if replay else LABELS
    codes, y, scores, coverage = _clean(frame, methods, group, labels)
    groups = coverage["used_groups"]
    draws = int(n_boot) if groups >= 2 else 0
    ref = reference if reference in scores else None
    report = dict(status="ok" if len(codes) else "empty", coverage=coverage,
                  bootstrap=dict(unit=group, seed=int(seed), requested=int(n_boot), draws=draws),
                  weighting="equal_topic" if replay else "equal_family" if balance else "equal_state",
                  auc_weighting="equal_conversation" if replay else "equal_family" if balance else "equal_state",
                  budget="half_within_topic" if replay else "global_half",
                  reference=ref, contrast="reference_minus_comparator",
                  support={}, outcomes={}, methods={}, controls={}, paired={})
    if not len(codes):
        return report

    masks = {"all": np.ones(len(codes), dtype=bool)}
    if replay:
        before, after = y["pre"], y["post"]
        _binary(before, after)
        out = _Outcomes(before, after - before, 1 - before, (1 - before) * after,
                        before * (1 - after), 1)
    else:
        out = _qa_outcomes(y)
        for label, same in (("different", 0), ("same", 1)):
            for known in range(3):
                masks[f"{label}_known_{known}"] = (y["same"] == same) & (y["known"] == known)
    trial = _Study(out, codes, _draws(groups, draws, seed), balance)
    report["support"] = {name: _support(out, codes, np.flatnonzero(mask), trial.weight)
                         for name, mask in masks.items()}
    report["outcomes"] = {
        "help_prevalence": _summary(trial.total(out.positive) / trial.mass),
        "harm_prevalence": _summary(trial.total(out.gain < 0) / trial.mass),
        "mean_gain": _summary(trial.total(out.gain) / trial.mass)}
    controls = {}
    for name, rate in (("no_ask", 0.), ("random_half", .5), ("always_ask", 1.)):
        controls[name] = trial.fixed(np.full(len(codes), rate))
    if replay:
        best = trial.fixed(allocate_half(out.gain, codes))
    else:
        best, _ = trial.ranked(out.gain, {}, hindsight=True)
    controls["hindsight_best_half"] = best
    random_accuracy = controls["random_half"]["accuracy"]
    report["controls"] = {name: _report(stats) for name, stats in controls.items()}

    # Keep only metric vectors for paired differences. Never retain draw-by-row
    # copies across methods and never fill invalid AUROC replicates with chance.
    metrics = dict(controls)
    for name, score in scores.items():
        values, boundary = trial.ranked(score, {} if replay else masks, replay=replay)
        values["accuracy_vs_random"] = values["accuracy"] - random_accuracy
        report["methods"][name] = _report(values, boundary)
        metrics[name] = values
    if ref is not None:
        baseline = metrics[ref]
        for name, other in metrics.items():
            if name == ref:
                continue
            differences = {k: v - other[k] for k, v in baseline.items()
                           if k in other and k != "accuracy_vs_random"}
            report["paired"][name] = _report(differences)
    return report


def evaluate(frame, methods, *, seed=20261226, n_boot=1000, reference="E3",
             balance_families=False):
    """Evaluate ambiguous QA states in one reader, slice and seed.

    methods is a sequence of column names or a mapping from display names to
    prediction columns. The optional equal-family analysis gives every retained
    family one unit of total mass in the budget, accuracy, flags and both AUCs.
    """
    return _run(frame, methods, seed, n_boot, reference, balance_families, False)


def evaluate_replay(frame, methods, *, seed=20261226, n_boot=1000, reference="E3"):
    """Evaluate trial, topic_id, pre/post correctness and pre-reply scores.

    Allocate within topic, average accuracies over topics, pool conversations
    for the historical AUROC, and bootstrap whole topics. The matched policy
    is a post-hoc diagnostic and must never enter the real allocation.
    """
    return _run(frame, methods, seed, n_boot, reference, True, True)
