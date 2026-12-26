"""CPU-only fixtures for grouped probe training. No study data or model calls."""
from pathlib import Path
from unittest.mock import patch
import importlib.util
import json
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

FILE = Path(__file__).resolve().parents[1] / "analysis/probes.py"
SPEC = importlib.util.spec_from_file_location("chapter5_probes", FILE)
probes = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probes)


def fixture():
    rng = np.random.default_rng(104)
    n = 150
    groups = np.arange(n) // 3
    folds = groups % 5
    x = rng.standard_normal((n, 9))
    x[:, 3] += folds * 0.2
    benefit = (x[:, 0] + rng.normal(size=n) > 0.15).astype(int)
    entropy = np.clip(np.round(0.65 + 0.4 * x[:, 1], 1), 0, 2)
    return x, benefit, entropy, groups, folds


def brute_cutoff(values):
    levels = np.unique(values)
    if len(levels) == 1:
        return levels[0]
    losses = []
    for left, right in zip(levels[:-1], levels[1:]):
        parts = (values[values <= left], values[values >= right])
        losses.append((sum(np.square(x - x.mean()).sum() for x in parts), (left + right) / 2))
    best = min(loss for loss, _ in losses)
    return next(c for loss, c in losses if loss <= best + 1e-12)


class GroupedProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.e, cls.g, cls.f = fixture()
        cls.ids = np.arange(len(cls.x))
        options = dict(groups=cls.g, folds=cls.f, stackable=True, row_ids=cls.ids)
        cls.base = probes.fit_cv(cls.x, cls.y, **options)
        cls.sep = probes.fit_cv(cls.x, cls.e, kind="sep", **options)
        cls.stack = probes.stack_cv({"hidden": cls.base, "sep": cls.sep}, cls.y)

    def test_fixed_layer_and_grouped_support(self):
        self.assertEqual(probes.PRIMARY_LAYER, 16)
        self.assertEqual(set(self.base.fold_models), set(range(5)))
        for record in self.base.diagnostics["outer"]:
            held = self.f == record["fold"]
            self.assertEqual(record["train_families"], 40)
            self.assertEqual(record["train_rows"], int((~held).sum()))
            self.assertEqual(record["positives"], self.y[~held].sum())
            self.assertNotIn(record["fold"], record["inner_folds"])
            model = self.base.fold_models[record["fold"]]
            np.testing.assert_allclose(model.predict(self.x[held]), self.base.oof[held], atol=1e-12)
            self.assertEqual(model.scaling, "rms")
            centered = self.x[~held] - self.x[~held].mean(0)
            self.assertAlmostEqual(model.scale[0], np.sqrt(np.square(centered).sum(1).mean()))
        self.assertEqual(self.base.diagnostics["final"]["train_rows"], len(self.y))

    def test_inner_loss_matches_independent_grouped_fits(self):
        # A direct cold-start sklearn calculation on outer fold 0 only.
        vals = []
        for C in probes.GRID:
            losses = []
            for inner in range(1, 5):
                keep = (self.f != 0) & (self.f != inner)
                x = self.x[keep]
                mean = x.mean(0)
                rms = np.sqrt(((x - mean) ** 2).sum(1).mean())
                train = (x - mean) / rms
                model = LogisticRegression(C=C, max_iter=500, tol=1e-8).fit(train, self.y[keep])
                test = (self.x[self.f == inner] - mean) / rms
                losses.append(log_loss(self.y[self.f == inner], model.predict_proba(test)[:, 1]))
            vals.append(np.mean(losses))
        first = self.base.diagnostics["outer"][0]
        np.testing.assert_allclose(first["inner_log_loss"], vals, atol=2e-5)
        self.assertEqual(first["C"], probes.GRID[np.argmin(vals)])

    def test_heldout_feature_shift_cannot_change_preprocessing_or_model(self):
        changed = self.x.copy()
        held = self.f == 0
        changed[held] += 10000
        frozen = self.x.copy()
        for scaling in ("standard", "rms"):
            a = probes.fit_cv(self.x, self.y, self.g, self.f, scaling=scaling)
            b = probes.fit_cv(changed, self.y, self.g, self.f, scaling=scaling)
            self.assertEqual(a.fold_models[0].to_dict(), b.fold_models[0].to_dict())
            self.assertEqual(a.diagnostics["outer"][0], b.diagnostics["outer"][0])
            np.testing.assert_allclose(a.fold_models[0].mean, self.x[~held].mean(0))
        np.testing.assert_array_equal(frozen, self.x)

    def test_outer_labels_and_entropy_cannot_reach_stack_or_base(self):
        held = self.f == 2
        benefit, entropy = self.y.copy(), self.e.copy()
        benefit[held] = 1 - benefit[held]
        entropy[held] += 15
        opts = dict(groups=self.g, folds=self.f, stackable=True, row_ids=self.ids)
        b = probes.fit_cv(self.x, benefit, **opts)
        s = probes.fit_cv(self.x, entropy, kind="sep", **opts)
        stack = probes.stack_cv({"hidden": b, "sep": s}, benefit)
        for before, after in ((self.base, b), (self.sep, s), (self.stack, stack)):
            self.assertEqual(before.fold_models[2].to_dict(), after.fold_models[2].to_dict())
            np.testing.assert_array_equal(before.oof_margin[held], after.oof_margin[held])
            self.assertEqual(before.diagnostics["outer"][2], after.diagnostics["outer"][2])
        for before, after in ((self.sep, s), (self.base, b)):
            np.testing.assert_array_equal(before.stack_inputs[2], after.stack_inputs[2])
            # The same row's own label cannot influence its base margin when
            # it becomes a meta-training row inside a different outer fold.
            np.testing.assert_array_equal(before.stack_inputs[0][held], after.stack_inputs[0][held])

    def test_nested_stack_inputs_equal_standalone_restricted_oof(self):
        train = self.f != 1
        for base, target, kind in ((self.base, self.y, "binary"), (self.sep, self.e, "sep")):
            inner = probes.fit_cv(self.x[train], target[train], self.g[train], self.f[train], kind=kind)
            np.testing.assert_allclose(base.stack_inputs[1][train], inner.oof_margin, atol=1e-14)
            self.assertFalse(np.allclose(base.stack_inputs[1][train], base.oof_margin[train]))
        refit = np.column_stack([self.base.oof_margin, self.sep.oof_margin])
        np.testing.assert_allclose(self.stack.model.meta.mean, refit.mean(0))
        np.testing.assert_allclose(self.stack.model.meta.scale, refit.std(0))

    def test_sep_computes_cutoffs_in_every_training_region(self):
        for path in self.sep.diagnostics["training_sets"]:
            train = ~np.isin(self.f, path["omitted"])
            self.assertAlmostEqual(path["cutoff"], brute_cutoff(self.e[train]))
            self.assertEqual(path["positives"], (self.e[train] > path["cutoff"]).sum())
        for fold, model in self.sep.fold_models.items():
            held = self.f == fold
            np.testing.assert_array_equal(self.sep.labels[held], model.target(self.e[held]))
        self.assertAlmostEqual(self.sep.model.cutoff, brute_cutoff(self.e))
        metrics = self.sep.evaluate(benefit=self.y)
        self.assertAlmostEqual(metrics["target"]["auroc"], roc_auc_score(self.sep.labels, self.sep.oof))
        self.assertAlmostEqual(metrics["benefit"]["auroc"], roc_auc_score(self.y, self.sep.oof))
        self.assertAlmostEqual(metrics["benefit"]["log_loss"], log_loss(self.y, self.sep.oof))

    def test_transfer_roundtrip_has_no_training_data_dependency(self):
        new = self.x[:7] + 0.5
        for result in (self.base, self.sep, self.stack):
            payload = json.dumps(result.model.to_dict(), sort_keys=True, allow_nan=False)
            json.dumps(result.diagnostics, allow_nan=False)
            model = probes.restore(json.loads(payload))
            x = {"sep": new, "hidden": new} if result is self.stack else new
            before = result.model.predict(x)
            np.testing.assert_array_equal(model.predict(x), before)
            np.testing.assert_allclose(model.predict_proba(x)[:, 1], before)
            np.testing.assert_allclose(model.predict_proba(x).sum(1), 1.0)
        with self.assertRaises(ValueError):
            self.base.model.predict(new[:, :-1])
        with self.assertRaises(ValueError):
            self.stack.model.predict({"sep": new})

    def test_path_cache_once_per_omitted_subset(self):
        masks = []
        fit = probes._fit_path

        def inspect(X, y, train, Cs, kind, scaling):
            masks.append(train.tobytes())
            return fit(X, y, train, Cs, kind, scaling)

        with patch.object(probes, "_fit_path", side_effect=inspect):
            fitted = probes.fit_cv(self.x, self.y, self.g, self.f, stackable=True)
        self.assertEqual(len(masks), len(set(masks)))
        self.assertEqual(len(masks), 5 + 10 + 10 + 1)
        self.assertEqual(fitted.diagnostics["max_candidate_fits"], 76)
        plain = probes.fit_cv(self.x, self.y, self.g, self.f, Cs=[1.0])
        self.assertEqual(plain.diagnostics["path_count"], 6)
        self.assertEqual(plain.diagnostics["max_candidate_fits"], 6)

    def test_baseline_blocks_and_stacking(self):
        x = self.x
        features = probes.baseline_sets(x[:, :2], x[:, 2:5], x[:, 5:], x[:, 2], x[:, 0], x[:, 5])
        np.testing.assert_array_equal(features["tiers_124"], x)
        np.testing.assert_array_equal(features["se_mi_pask"], x[:, [2, 0, 5]])
        results = probes.fit_baselines(features, self.y, self.g, self.f, row_ids=self.ids,
                                       Cs=[1], stackable=["tiers_124"])
        self.assertEqual(set(results), {"tier1", "tier2", "tier4", "tiers_124", "se_mi_pask"})
        for res in results.values():
            self.assertEqual(res.model.scaling, "standard")
            np.testing.assert_array_equal(res.labels, self.y)
        combo = probes.stack_cv({"hidden": self.base, "outputs": results["tiers_124"]}, self.y)
        for fold, model in combo.fold_models.items():
            held = self.f == fold
            observed = model.predict({"hidden": x[held], "outputs": x[held]})
            np.testing.assert_allclose(observed, combo.oof[held], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "stackable"):
            probes.stack_cv({"hidden": self.base, "outputs": results["tier1"]}, self.y)

    def test_alignment_input_failures(self):
        with self.assertRaisesRegex(ValueError, "family crosses"):
            probes.fit_cv(self.x, self.y, self.g, np.arange(len(self.x)) % 5)
        with self.assertRaisesRegex(ValueError, "Too few"):
            probes.fit_cv(self.x, self.y, self.g, self.g % 2, stackable=True)
        with self.assertRaisesRegex(ValueError, "Duplicate row"):
            probes.fit_cv(self.x, self.y, self.g, self.f, row_ids=self.g)
        bad_order = probes.fit_cv(self.x, self.y, self.g, self.f, stackable=True, row_ids=self.ids[::-1], Cs=[1])
        with self.assertRaisesRegex(ValueError, "aligned"):
            probes.stack_cv({"hidden": self.base, "other": bad_order}, self.y)
        for params in ({"Cs": [0, 1]}, {"scaling": "global"}, {"kind": "unknown"}, {"threads": 0}):
            with self.assertRaises(ValueError):
                probes.fit_cv(self.x, self.y, self.g, self.f, **params)
        for invalid in (self.y[:-1], self.y + 2, self.y.astype(float) * np.nan):
            with self.assertRaises(ValueError):
                probes.fit_cv(self.x, invalid, self.g, self.f)
        with self.assertRaises(ValueError):
            probes.fit_cv(self.x * np.nan, self.y, self.g, self.f)

    def test_sparse_and_constant_classes(self):
        y = np.zeros_like(self.y)
        y[:1] = 1
        small = probes.fit_cv(self.x, y, self.g, self.f)
        self.assertEqual(small.diagnostics["final"]["selection"], "thin_class")
        self.assertEqual(small.fold_models[0].fallback, "one_class")
        np.testing.assert_allclose(small.oof[self.f == 0], 0.5 / (1 + (self.f != 0).sum()))
        flat = probes.fit_cv(self.x, np.full(len(y), 0.7), self.g, self.f, kind="sep")
        self.assertEqual(flat.model.cutoff, 0.7)
        self.assertIsNone(flat.evaluate()["target"]["auroc"])
        self.assertTrue(np.all(np.isfinite(flat.oof)))
        self.assertEqual(flat.model.fallback, "one_class")
        x = np.full(self.x.shape, 0.1)
        constant = probes.fit_cv(x, self.y, self.g, self.f, scaling="standard")
        np.testing.assert_array_equal(constant.model.scale, np.ones(x.shape[1]))
        np.testing.assert_allclose(constant.model.transform(x), 0)


class IndependentChecks(unittest.TestCase):
    def test_sse_split_and_ties(self):
        rng = np.random.default_rng(52)
        for n in (2, 9, 100, 500):
            for _ in range(5):
                e = rng.integers(0, 24, size=n) / 10
                self.assertAlmostEqual(probes.entropy_cutoff(e), brute_cutoff(e))
        self.assertEqual(probes.entropy_cutoff([0, 1, 2]), 0.5)
        self.assertEqual(probes.entropy_cutoff([0.5] * 7), 0.5)
        hi = np.nextafter(1.0, 2.0)
        self.assertTrue(1.0 <= probes.entropy_cutoff([1.0, hi]) < hi)
        for invalid in ([0, -0.01], [[0, 1]], [0, np.inf], []):
            with self.assertRaises(ValueError):
                probes.entropy_cutoff(invalid)

    def test_historical_rms_probe_matches_sklearn(self):
        rng = np.random.default_rng(66)
        for name, n in (("original_mid", 48), ("retrained_mid", 192)):
            x = rng.normal(size=(n, 13)).astype(np.float32)
            held = rng.normal(size=(17, 13)).astype(np.float32)
            y = np.arange(n) % 2
            fit = probes.fit_historical(x, y, name)
            mu = x.astype(float).mean(0)
            scale = ((x - mu) ** 2).sum(1).mean() ** 0.5
            ref = LogisticRegression(C=10, max_iter=500).fit((x - mu) / scale, y)
            np.testing.assert_allclose(fit.decision_function(held),
                                       ref.decision_function((held - mu) / scale), atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(fit.predict(held), ref.predict_proba((held - mu) / scale)[:, 1])
            with self.assertRaises(ValueError):
                probes.fit_historical(x[:-1], y[:-1], name)
            with self.assertRaises(ValueError):
                probes.fit_historical(x, np.zeros_like(y), name)


if __name__ == "__main__":
    unittest.main()
