"""Family-grouped L2 probes for a single reader's development rows.

Pass the frozen family and outer-fold arrays from the manifest. No code in
this module chooses rows, layers, embeddings, sampling seeds or test thresholds.
See ../probes-methods.md for the exact nesting and operating assumptions.
"""
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits


GRID = (0.1, 1.0, 10.0)
PRIMARY_LAYER = 16  # One-based output block of the final pre-generation token.


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _array(values, name):
    x = np.asarray(values)
    _check(x.dtype.kind in "buif" and x.size and np.isfinite(x).all(), f"Expected finite numeric {name}")
    return x


def _matrix(values, n=None):
    x = _array(values, "features")
    if x.ndim == 1:
        x = x[:, None]
    _check(x.ndim == 2 and (n is None or len(x) == n), "Expected aligned [rows, features] matrix")
    return x


def _target(values, kind, n=None):
    y = _array(values, "targets")
    _check(y.ndim == 1 and (n is None or len(y) == n), "Expected one target per row")
    if kind == "binary":
        _check(np.isin(y, [0, 1]).all(), "Binary targets must be 0 or 1")
        return y.astype(np.int8)
    _check(kind == "sep" and (y >= 0).all(), "Use binary targets or nonnegative entropy with kind='sep'")
    return y.astype(float)


def _ids(values, n, name):
    raw = np.asarray(values, dtype=object)
    _check(raw.shape == (n,), f"Expected one {name} per row")
    _check(all((isinstance(v, str) and v.strip()) or
               (isinstance(v, Integral) and not isinstance(v, bool) and v >= 0) for v in raw),
           f"{name} must be nonempty strings or nonnegative integers")
    _check(len({isinstance(v, str) for v in raw}) == 1, f"Inconsistent {name} types")
    return np.asarray([v if isinstance(v, str) else int(v) for v in raw])


def _design(groups, folds, row_ids, n, stackable):
    families = _ids(groups, n, "family")
    bins = _ids(folds, n, "fold")
    ids = None if row_ids is None else _ids(row_ids, n, "row ID")
    if ids is not None:
        _check(len(np.unique(ids)) == n, "Duplicate row ID")
    owners = {}
    for family, fold in zip(families, bins):
        _check(owners.setdefault(family, fold) == fold, "A family crosses outer folds")
    names = np.unique(bins).tolist()
    _check(len(names) >= (3 if stackable else 2), "Too few folds for grouped cross-fitting")
    return families, bins, ids, names


def entropy_cutoff(entropy):
    """Minimize two-group SSE over distinct training entropies. High means > cutoff."""
    values = np.sort(_target(entropy, "sep"))
    if values[0] == values[-1]:
        return float(values[0])
    # For a fixed total sum of squares, minimizing within-group SSE is
    # equivalent to maximizing between-group SSE. Never split tied entropies.
    scaled = values / values[-1]
    split = np.flatnonzero(values[1:] > values[:-1]) + 1
    prefix = np.cumsum(scaled - scaled.mean())[split - 1]
    between = prefix ** 2 * len(values) / (split * (len(values) - split))
    near_best = np.isclose(between, between.max(), rtol=1e-12, atol=0)
    i = split[np.flatnonzero(near_best)[0]]
    lo, hi = values[i - 1], values[i]
    # Adjacent floating-point numbers may round their midpoint up to hi.
    return float(min(lo + (hi - lo) / 2, np.nextafter(hi, lo)))


def _labels(y, cutoff):
    return y if cutoff is None else (y > cutoff).astype(np.int8)


def _grid(Cs):
    values = _array(Cs, "regularization grid")
    _check(values.ndim == 1 and (values > 0).all(), "Every C must be positive")
    return tuple(sorted(set(map(float, values))))


class _Predict:
    def predict(self, X):
        """Positive-class probabilities, one per row."""
        return expit(self.decision_function(X))

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack((1 - p, p))


@dataclass
class Probe(_Predict):
    """A frozen linear model, including train-only preprocessing and SEP cutoff."""
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    C: float
    cutoff: object
    scaling: str
    fallback: object = None

    def transform(self, X):
        x = _matrix(X)
        _check(x.shape[1] == len(self.coef), "Unexpected feature width")
        return (x - self.mean) / self.scale

    def decision_function(self, X):
        return self.transform(X) @ self.coef + self.intercept

    def target(self, y):
        """Apply the frozen labeling rule to independent outcomes for evaluation."""
        kind = "sep" if self.cutoff is not None else "binary"
        return _labels(_target(y, kind), self.cutoff)

    def to_dict(self):
        return dict(type="linear", mean=self.mean.tolist(), scale=self.scale.tolist(),
                    coef=self.coef.tolist(), intercept=self.intercept, C=self.C,
                    cutoff=self.cutoff, scaling=self.scaling, fallback=self.fallback)


@dataclass
class Stack(_Predict):
    """Combine base margins in the fixed order used by the meta model."""
    names: tuple
    bases: dict
    meta: Probe

    def transform(self, X):
        _check(set(X) == set(self.names), "Provide one feature matrix per base name")
        return np.column_stack([self.bases[k].decision_function(X[k]) for k in self.names])

    def decision_function(self, X):
        return self.meta.decision_function(self.transform(X))

    def to_dict(self):
        return dict(type="stack", names=list(self.names), meta=self.meta.to_dict(),
                    bases={k: self.bases[k].to_dict() for k in self.names})


def restore(saved):
    """Load a model from its JSON-compatible to_dict output, without pickle."""
    if saved["type"] == "stack":
        names = tuple(saved["names"])
        _check(set(names) == set(saved["bases"]) and len(set(names)) == len(names), "Invalid base names")
        meta = restore(saved["meta"])
        _check(len(meta.coef) == len(names), "Wrong meta feature width")
        return Stack(names, {k: restore(saved["bases"][k]) for k in names}, meta)
    _check(saved["type"] == "linear", "Unknown model type")
    args = {k: v for k, v in saved.items() if k != "type"}
    for name in ("mean", "scale", "coef"):
        args[name] = _array(args[name], name).astype(float)
    _check(args["coef"].ndim == 1 and args["mean"].shape == args["coef"].shape, "Bad coefficient shape")
    _check(args["scale"].shape in ((1,), args["coef"].shape) and (args["scale"] > 0).all(), "Bad scale")
    _check(np.isfinite(args["intercept"]) and np.isfinite(args["C"]) and args["C"] > 0, "Bad fit")
    _check(args["cutoff"] is None or np.isfinite(args["cutoff"]), "Invalid cutoff")
    return Probe(**args)


@dataclass
class Result:
    """Use oof on development. Use model.predict only on separate transfer inputs."""
    oof: np.ndarray
    oof_margin: np.ndarray
    labels: np.ndarray
    model: object
    diagnostics: dict
    groups: np.ndarray
    folds: np.ndarray
    row_ids: object
    fold_models: dict
    stack_inputs: object = None

    def evaluate(self, benefit=None):
        """Against the training task first, then optionally against a distinct benefit endpoint."""
        out = {"target": _metrics(self.labels, self.oof, self.oof_margin)}
        if benefit is not None:
            y = _target(benefit, "binary", len(self.labels))
            out["benefit"] = _metrics(y, self.oof, self.oof_margin)
        return out


def _metrics(y, prob, margin):
    auc = float(roc_auc_score(y, prob)) if y.min() != y.max() else None
    return dict(n=len(y), positives=int(y.sum()), auroc=auc,
                log_loss=float(np.logaddexp(0, (1 - 2 * y) * margin).mean()))


def _scale_training(x, scaling):
    """Input is a private float64 training copy. Standardize it in place."""
    mean = x.mean(axis=0)
    # Repeated non-binary floating values can have a rounded mean that
    # produces spurious variance. A constant train column gets unit scale.
    constant = np.ptp(x, axis=0) == 0
    mean[constant] = x[0, constant]
    x -= mean
    if scaling == "rms":
        # One scalar for the whole activation vector, unlike per-coordinate scaling.
        scale = np.array([np.sqrt(np.einsum("ij,ij->", x, x) / len(x))])
    else:
        _check(scaling == "standard", "Scaling must be rms or standard")
        scale = np.sqrt(np.einsum("ij,ij->j", x, x) / len(x))
    scale[scale == 0] = 1.0
    x /= scale
    return mean, scale


def _fit_path(X, y, train, Cs, kind, scaling):
    """One warm-started regularization path shared by all uses of a training split."""
    cutoff = entropy_cutoff(y[train]) if kind == "sep" else None
    labels = _labels(y[train], cutoff)
    x = X[train].astype(float, order="C", copy=False)
    mean, scale = _scale_training(x, scaling)
    if labels.min() == labels.max():
        # A one-class likelihood has no finite unpenalized intercept.
        p = (labels.sum() + 0.5) / (len(labels) + 1.0)
        return [Probe(mean, scale, np.zeros_like(mean), float(np.log(p / (1 - p))),
                      C, cutoff, scaling, "one_class") for C in Cs]
    estimator = LogisticRegression(solver="lbfgs", warm_start=True, max_iter=500, tol=1e-6)
    models = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for C in Cs:
            estimator.set_params(C=C).fit(x, labels)
            models.append(Probe(mean, scale, estimator.coef_[0].copy(), float(estimator.intercept_[0]),
                                C, cutoff, scaling))
    return models


def fit_historical(X, y, name="original_mid"):
    """Reproduce evaluate.py's exact sklearn C=10 probe fit on historical training arrays."""
    size = {"original_mid": 48, "retrained_mid": 192}
    _check(name in size, "Unknown historical probe name")
    x = _matrix(X, size[name])
    labels = _target(y, "binary", len(x))
    _check(2 * labels.sum() == len(x), "Historical calibration must be balanced")
    mean = x.astype(float).mean(0)
    scale = ((x - mean) ** 2).sum(1).mean() ** 0.5
    _check(np.isfinite(scale) and scale > 0, "Degenerate calibration features")
    model = LogisticRegression(C=10, max_iter=500).fit((x - mean) / scale, labels)
    return Probe(mean, np.array([scale]), model.coef_[0].copy(), float(model.intercept_[0]),
                 10.0, None, "rms")


@dataclass
class _Path:
    # All arrays are indexed exclusively by omitted folds. Store no activations.
    margins: dict
    losses: dict
    models: object
    info: dict


def _training_info(model, train, y, groups):
    labels = _labels(y[train], model.cutoff)
    families = groups[train]
    return dict(
        train_rows=len(labels), train_families=len(np.unique(families)),
        positives=int(labels.sum()), positive_families=len(np.unique(families[labels == 1])),
        negative_families=len(np.unique(families[labels == 0])),
        cutoff=model.cutoff, fallback=model.fallback,
    )


def _heldout_path(X, y, groups, bins, omitted, Cs, kind, scaling):
    train = ~np.isin(bins, tuple(omitted))
    models = _fit_path(X, y, train, Cs, kind, scaling)
    info = _training_info(models[0], train, y, groups)
    # Apply one scaling transform for all Cs. Keep losses per validation fold
    # so no outer outcome can influence its own regularization choice.
    coef = np.column_stack([p.coef for p in models])
    intercept = np.array([p.intercept for p in models])
    margins, losses = {}, {}
    for fold in omitted:
        held = bins == fold
        margin = models[0].transform(X[held]) @ coef + intercept
        labels = _labels(y[held], models[0].cutoff)
        margins[fold] = margin
        losses[fold] = np.logaddexp(0, (1 - 2 * labels[:, None]) * margin).sum(axis=0)
    return _Path(margins, losses, models if len(omitted) == 1 else None, info)


def _select(bank, omitted, folds, Cs, info):
    """Minimize validation log loss over folds entirely inside the current training region."""
    inner = [f for f in folds if f not in omitted]
    fixed = int(np.argmin(np.abs(np.log(Cs))))
    if len(Cs) == 1:
        method = "fixed"
    elif len(inner) < 2:
        method = "one_training_fold"
    elif min(info["positive_families"], info["negative_families"]) < 2:
        method = "thin_class"
    else:
        parts = [bank[omitted | {f}] for f in inner]
        if any(part.info["fallback"] for part in parts):
            method = "one_class_inner_training"
        else:
            loss = sum(part.losses[f] for f, part in zip(inner, parts)) / info["train_rows"]
            index = np.flatnonzero(loss <= loss.min() + 1e-12)[0]
            return int(index), dict(C=Cs[index], selection="inner_log_loss",
                                    inner_log_loss=loss.tolist(), inner_folds=inner)
    return fixed, dict(C=Cs[fixed], selection=method)


def fit_cv(X, y, groups, folds, *, kind="binary", scaling="rms", Cs=GRID,
           stackable=False, row_ids=None, threads=1):
    """Get family-held-out probabilities and a separate refit on all development rows.

    y is a binary vector for E3, gold difference and ambiguity, or the continuous
    semantic entropy per row for kind='sep'. Pass stackable=True only for inputs
    to stack_cv. All choices use only the relevant training rows.
    """
    X = _matrix(X)
    y = _target(y, kind, len(X))
    Cs = _grid(Cs)
    groups, bins, ids, names = _design(groups, folds, row_ids, len(X), stackable)
    _check(isinstance(threads, Integral) and threads >= 1, "Expected a positive CPU thread limit")

    # A given set of omitted folds defines one unique training set, regardless
    # of which fold was called outer or inner. Fit it only once per C.
    depth = min(len(names) - 1, 1 + int(len(Cs) > 1) + int(stackable))
    bank, info = {}, []
    with threadpool_limits(limits=threads, user_api="blas"):
        for size in range(1, depth + 1):
            for omitted in combinations(names, size):
                path = _heldout_path(X, y, groups, bins, omitted, Cs, kind, scaling)
                bank[frozenset(omitted)] = path
                info.append(dict(omitted=list(omitted), **path.info))

        margin, labels = np.empty(len(y)), np.empty(len(y), dtype=np.int8)
        fold_models, outer, pair_choices = {}, [], []
        stack_inputs = {f: np.empty(len(y)) for f in names} if stackable else None
        for f in names:
            excluded = frozenset([f])
            path = bank[excluded]
            best, selection = _select(bank, excluded, names, Cs, path.info)
            probe = path.models[best]
            fold_models[f] = probe
            held = bins == f
            margin[held] = path.margins[f][:, best]
            labels[held] = _labels(y[held], probe.cutoff)
            outer.append(dict(fold=f, **path.info, **selection))
            if stackable:
                stack_inputs[f][held] = margin[held]

        if stackable:
            for f, g in combinations(names, 2):
                excluded = frozenset([f, g])
                path = bank[excluded]
                # A meta-training row in g must not influence the base fit,
                # threshold, scaling or C that produced its input for outer f.
                best, selection = _select(bank, excluded, names, Cs, path.info)
                pair_choices.append(dict(omitted=[f, g], **path.info, **selection))
                stack_inputs[f][bins == g] = path.margins[g][:, best]
                stack_inputs[g][bins == f] = path.margins[f][:, best]

        # Select C for transfer using only development folds. These outcomes
        # are never used to change the internal out-of-fold predictions.
        train = np.ones(len(X), dtype=bool)
        cutoff = entropy_cutoff(y) if kind == "sep" else None
        all_labels = _labels(y, cutoff)
        support = dict(train_rows=len(y), positive_families=len(np.unique(groups[all_labels == 1])),
                       negative_families=len(np.unique(groups[all_labels == 0])))
        best, selection = _select(bank, frozenset(), names, Cs, support)
        fitted, = _fit_path(X, y, train, [Cs[best]], kind, scaling)
        final = dict(**_training_info(fitted, train, y, groups), **selection)

    diagnostics = dict(kind=kind, scaling=scaling, grid=list(Cs), columns=X.shape[1],
                       outer=outer, final=final, stack_inner=pair_choices, training_sets=info,
                       path_count=len(bank) + 1, max_candidate_fits=len(bank) * len(Cs) + 1)
    return Result(expit(margin), margin, labels, fitted, diagnostics, groups, bins, ids,
                  fold_models, stack_inputs)


def stack_cv(results, benefit, *, C=1.0, threads=1):
    """Fit a prespecified logistic meta model on doubly held-out base margins.

    Each name maps to a stackable Result on the same rows, reader and partitions.
    The meta C is fixed before seeing outcomes. Passing a global OOF matrix to
    fit_cv as if it were raw inputs would leak outer labels into the stack.
    """
    names = tuple(results)
    _check(len(names) >= 2 and all(isinstance(k, str) and k for k in names), "Name at least two base fits")
    first = results[names[0]]
    for base in results.values():
        _check(isinstance(base, Result) and base.stack_inputs is not None, "Use fit_cv(..., stackable=True)")
        _check(np.array_equal(base.groups, first.groups) and np.array_equal(base.folds, first.folds)
               and np.array_equal(base.row_ids, first.row_ids), "Stack needs identically aligned development rows")
    C = _grid([C])[0]
    y = _target(benefit, "binary", len(first.labels))
    margin, outer, models = np.empty(len(y)), [], {}
    _check(isinstance(threads, Integral) and threads >= 1, "Expected a positive CPU thread limit")
    with threadpool_limits(limits=threads, user_api="blas"):
        for fold in first.fold_models:
            train = first.folds != fold
            x = np.column_stack([results[k].stack_inputs[fold] for k in names])
            meta, = _fit_path(x, y, train, [C], "binary", "standard")
            margin[~train] = meta.decision_function(x[~train])
            models[fold] = Stack(names, {k: results[k].fold_models[fold] for k in names}, meta)
            outer.append(dict(fold=fold, **_training_info(meta, train, y, first.groups)))
        x = np.column_stack([results[k].oof_margin for k in names])
        train = np.ones(len(y), dtype=bool)
        final, = _fit_path(x, y, train, [C], "binary", "standard")
    model = Stack(names, {k: results[k].model for k in names}, final)
    diagnostics = dict(kind="stack", scaling="standard", base_names=list(names), C=C, outer=outer,
                       final=_training_info(final, train, y, first.groups))
    return Result(expit(margin), margin, y, model, diagnostics, first.groups, first.folds,
                  first.row_ids, models)


def baseline_sets(tier1, tier2, tier4, se, mi, pask):
    """Build raw, pre-reply feature blocks. Cross-fit learned columns separately."""
    a = _matrix(tier1)
    b, c = _matrix(tier2, len(a)), _matrix(tier4, len(a))
    trio = [_matrix(column, len(a)) for column in (se, mi, pask)]
    _check(all(x.shape[1] == 1 for x in trio), "SE, MI and P(ask) must each be scalars per row")
    return dict(tier1=a, tier2=b, tier4=c, tiers_124=np.column_stack([a, b, c]),
                se_mi_pask=np.column_stack(trio))


def fit_baselines(features, benefit, groups, folds, *, Cs=GRID, row_ids=None,
                  stackable=(), threads=1):
    """One equally supervised, column-standardized logistic fit per named matrix."""
    if isinstance(stackable, str):
        stackable = (stackable,)
    selected = set(features) if stackable is True else set(stackable or ())
    _check(bool(features) and selected.issubset(features), "Missing requested baseline feature set")
    return {name: fit_cv(x, benefit, groups, folds, scaling="standard", Cs=Cs,
                         stackable=name in selected, row_ids=row_ids, threads=threads)
            for name, x in features.items()}
