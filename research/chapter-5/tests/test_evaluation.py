"""Independent, synthetic checks of Chapter 5 allocation and paired inference."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


FILE = Path(__file__).resolve().parents[1] / "analysis" / "evaluation.py"
SPEC = importlib.util.spec_from_file_location("evaluation", FILE)
e = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e)


def sample():
    # Two cases share initial errors on both branches, one has opposite
    # transitions that cancel, and one same-key case improves despite no split.
    df = pd.DataFrame([
        ("a", 0, 0, 1, 0, 1, .8, .1),
        ("a", 0, 0, 1, 1, 1, .8, .8),
        ("a", 1, 1, 0, 1, 1, .5, .3),
        ("a", 1, 0, 1, 1, 0, .5, .2),
        ("b", 1, 0, 0, 1, 0, .5, .8),
        ("c", 0, 0, 0, 0, 0, .1, .7),
        ("c", 1, 1, 1, 1, 1, .2, .4),
        ("d", 0, 1, 1, 1, 0, .5, .1),
        ("e", 0, 1, 0, 0, 0, .1, .6)
    ], columns=["family", "direct0", "direct1", "single0", "single1", "same", "E3", "base"])
    df["trial"] = np.arange(len(df))
    df["known"] = df.single0 + df.single1
    df["direct_accuracy"] = (df.direct0 + df.direct1) / 2
    df["clarified_accuracy"] = df.known / 2
    df["gain"] = df.clarified_accuracy - df.direct_accuracy
    df["helps"], df["harm"] = df.gain > 0, df.gain < 0
    return df


def brute_auc(scores, labels, weights):
    pairs = [(wi * wj, 1 if si > sj else .5 if si == sj else 0)
             for si, yi, wi in zip(scores, labels, weights) if yi
             for sj, yj, wj in zip(scores, labels, weights) if not yj]
    denominator = sum(w for w, _ in pairs)
    return sum(w * rank for w, rank in pairs) / denominator if denominator else np.nan


def brute_metrics(df, method, weights):
    scores = df[method].to_numpy()
    weights = np.array(weights, float)
    # Exhaustively count each score's higher and tied mass without sorting.
    share = np.zeros(len(df))
    for i, score in enumerate(scores):
        equal = weights[scores == score].sum()
        if equal:
            share[i] = np.clip((.5 * weights.sum() - weights[scores > score].sum()) / equal, 0, 1)
    d = df[["direct0", "direct1"]].to_numpy()
    s = df[["single0", "single1"]].to_numpy()
    wrong = (d == 0)
    fixed, harmed = (1 - d) * s, d * (1 - s)
    policy = d + share[:, None] * (s - d)
    return dict(accuracy=np.average(policy.mean(axis=1), weights=weights),
                benefit_auc=brute_auc(scores, df.helps, weights),
                fixability_auc=brute_auc(np.repeat(scores, 2)[wrong.ravel()], s[wrong],
                                         np.repeat(weights, 2)[wrong.ravel()]),
                selected_fixes=share @ fixed.sum(axis=1), selected_harms=share @ harmed.sum(axis=1),
                selected_turns=share.sum())


class StateEvaluation(unittest.TestCase):
    def test_brute_force_with_state_and_family_weights(self):
        df = sample()
        for equal in [False, True]:
            weights = 1 / df.groupby("family").trial.transform("size") if equal else np.ones(len(df))
            report = e.evaluate(df, ["E3", "base"], n_boot=0, balance_families=equal)
            for name in ["E3", "base"]:
                expected = brute_metrics(df, name, weights)
                for k, point in expected.items():
                    self.assertAlmostEqual(report["methods"][name][k]["point"], point, msg=k)
                self.assertAlmostEqual(report["methods"][name]["ask_fraction"]["point"], .5)
            self.assertAlmostEqual(report["controls"]["hindsight_best_half"]["accuracy"]["point"],
                                   brute_metrics(df, "gain", weights)["accuracy"])
            self.assertAlmostEqual(report["support"]["all"]["weighted_mass"]["states"],
                                   5 if equal else 9)
            json.dumps(report, allow_nan=False)

    def test_whole_group_bootstrap_matches_explicit_duplicated_families(self):
        df = sample()
        groups = sorted(df.family.unique())
        picks = np.random.default_rng(17).integers(len(groups), size=(61, len(groups)))
        for equal in [False, True]:
            actual = e.evaluate(df, ["E3", "base"], seed=17, n_boot=61, balance_families=equal)
            expected = {k: [] for k in ["accuracy", "benefit_auc", "fixability_auc"]}
            delta = {k: [] for k in expected}
            for draw in picks:
                blocks = [df[df.family == groups[i]] for i in draw]
                repeated = pd.concat(blocks)
                weights = np.concatenate([np.full(len(b), 1 / len(b) if equal else 1) for b in blocks])
                a, b = [brute_metrics(repeated, name, weights) for name in ["E3", "base"]]
                for key in expected:
                    expected[key].append(a[key])
                    delta[key].append(a[key] - b[key])
            for stats, targets in [(actual["methods"]["E3"], expected), (actual["paired"]["base"], delta)]:
                for key, vector in targets.items():
                    clean = np.array(vector)[np.isfinite(vector)]
                    self.assertEqual(stats[key]["valid_boot"], len(clean))
                    np.testing.assert_allclose(stats[key]["ci95"], np.quantile(clean, [.025, .975]),
                                               atol=1e-12, err_msg=key)

    def test_all_scores_tied_and_strict_flags_differ_from_budget(self):
        df = sample()
        df["E3"] = 2.0
        report = e.evaluate(df, ["E3"], n_boot=50)
        stats = report["methods"]["E3"]
        for metric in ["benefit_auc", "fixability_auc", "ask_fraction"]:
            self.assertAlmostEqual(stats[metric]["point"], .5)
        self.assertAlmostEqual(stats["selected_turns"]["point"], 4.5)
        self.assertEqual(stats["above_median"]["all"]["point"], 0)
        self.assertEqual(stats["boundary"]["cutoff_fraction"], .5)
        self.assertAlmostEqual(stats["accuracy_vs_random"]["point"], 0)
        self.assertEqual(stats["accuracy_vs_random"]["ci95"], [0, 0])

    def test_global_median_reused_in_slices(self):
        df = sample().iloc[:8].copy()
        df["E3"] = np.arange(len(df))
        out = e.evaluate(df, ["E3"], n_boot=10)
        stats = out["methods"]["E3"]
        self.assertEqual(stats["boundary"]["median"], 3.5)
        self.assertEqual(stats["above_median"]["all"]["point"], .5)
        self.assertEqual(stats["above_median"]["same_known_2"]["point"], .5)
        self.assertEqual(stats["above_median"]["different_known_0"]["point"], 1.)
        self.assertIsNone(stats["above_median"]["same_known_0"]["point"])
        self.assertEqual(out["support"]["different_known_0"]["positive_states"], 0)

    def test_support_and_undefined_replicates(self):
        df = sample().iloc[[1, 5]].copy()
        out = e.evaluate(df, ["E3", "base"], n_boot=111)
        auc = out["methods"]["E3"]["benefit_auc"]
        self.assertEqual(auc["point"], 1.)
        self.assertGreater(auc["valid_boot"], 0)
        self.assertLess(auc["valid_boot"], 111)
        self.assertEqual(out["support"]["all"]["initially_wrong"], 4)
        self.assertEqual(out["paired"]["base"]["benefit_auc"]["valid_boot"], auc["valid_boot"])
        self.assertIsNone(out["methods"]["E3"]["harm_rate"]["point"])

    def test_one_class_and_one_group(self):
        df = sample().iloc[[1, 7]]
        r = e.evaluate(df, ["E3"], n_boot=12)
        for key in ["benefit_auc", "fixability_auc"]:
            self.assertEqual(r["methods"]["E3"][key],
                             dict(point=None, ci95=[None, None], valid_boot=0))
        self.assertEqual(r["methods"]["E3"]["accuracy"]["valid_boot"], 12)
        single = e.evaluate(sample().iloc[:4], ["E3"], n_boot=12)
        self.assertEqual(single["bootstrap"]["draws"], 0)
        self.assertEqual(single["methods"]["E3"]["accuracy"]["ci95"], [None, None])
        json.dumps(r, allow_nan=False)

    def test_missing_labels_and_scores_use_common_rows(self):
        df = sample()
        df.loc[1, "single0"] = np.nan
        df.loc[2, "base"] = np.inf
        out = e.evaluate(df, {"E3": "E3", "probe": "base"}, n_boot=0)
        self.assertEqual(out["coverage"]["missing_labels"]["single0"], 1)
        self.assertEqual(out["coverage"]["missing_predictions"]["probe"], 1)
        self.assertEqual(out["support"]["all"]["states"], len(df) - 2)
        a = e.evaluate(df.drop(index=[1, 2]), ["E3"], n_boot=0)
        self.assertEqual(a["methods"]["E3"], out["methods"]["E3"])
        df["E3"] = np.nan
        empty = e.evaluate(df, ["E3"], n_boot=10)
        self.assertEqual(empty["status"], "empty")
        self.assertFalse(empty["methods"])

    def test_bad_labels_and_duplicate_trials_fail(self):
        df = sample()
        for x in [df.assign(trial="dup"), df.assign(gain=1.0), df.assign(same=1),
                  df.assign(single0=2), df.assign(family=None), df.drop(columns="direct1")]:
            with self.assertRaises(ValueError):
                e.evaluate(x, ["E3"], n_boot=0)
        for methods in [[], ["E3", "E3"], ["gain"]]:
            with self.assertRaises(ValueError):
                e.evaluate(df, methods, n_boot=0)

    def test_controls_use_exact_half_and_never_drop_negative_gain(self):
        df = sample()
        out = e.evaluate(df, {"E3": "E3", "copy": "E3"}, n_boot=35)
        c = out["controls"]
        self.assertAlmostEqual(c["no_ask"]["accuracy"]["point"], df.direct_accuracy.mean())
        self.assertAlmostEqual(c["always_ask"]["accuracy"]["point"], df.clarified_accuracy.mean())
        self.assertAlmostEqual(c["random_half"]["accuracy"]["point"],
                               (df.direct_accuracy + .5 * df.gain).mean())
        self.assertEqual(c["hindsight_best_half"]["selected_turns"]["point"], len(df) / 2)
        self.assertEqual(out["paired"]["copy"]["accuracy"]["ci95"], [0, 0])
        self.assertEqual(out["paired"]["copy"]["benefit_auc"]["ci95"], [0, 0])
        negative = df.loc[df.gain < 0]
        result = e.evaluate(negative, ["E3"], n_boot=0)
        best = result["controls"]["hindsight_best_half"]
        self.assertAlmostEqual(best["selected_turns"]["point"], len(negative) / 2)
        self.assertLess(best["accuracy"]["point"], negative.direct_accuracy.mean())

    def test_weighted_median_and_partial_tie(self):
        df = sample().iloc[:5].copy()
        df["E3"] = [9, 9, 9, 9, 0]
        state = e.evaluate(df, ["E3"], n_boot=0)["methods"]["E3"]
        balanced = e.evaluate(df, ["E3"], n_boot=0, balance_families=True)["methods"]["E3"]
        self.assertEqual(state["above_median"]["all"]["point"], 0)
        self.assertEqual(balanced["above_median"]["all"]["point"], .5)
        self.assertAlmostEqual(state["boundary"]["cutoff_fraction"], .625)
        self.assertEqual(balanced["boundary"]["median"], 4.5)
        self.assertEqual(balanced["selected_turns"]["point"], 4.)
        self.assertEqual(balanced["ask_fraction"]["point"], .5)

    def test_method_and_row_permutation_invariance(self):
        df = sample()
        a = e.evaluate(df, ["base", "E3"], n_boot=140)
        b = e.evaluate(df.sample(frac=1, random_state=15), ["E3", "base"], n_boot=140)
        for k in ["accuracy", "benefit_auc", "fixability_auc"]:
            np.testing.assert_allclose(a["paired"]["base"][k]["ci95"],
                                       b["paired"]["base"][k]["ci95"], atol=1e-12)
        self.assertAlmostEqual(a["paired"]["base"]["accuracy"]["point"],
                               a["methods"]["E3"]["accuracy"]["point"] -
                               a["methods"]["base"]["accuracy"]["point"])


class Replay(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(dict(trial=np.arange(7), topic_id=["A"] * 3 + ["B"] * 4,
                                    pre=[0, 0, 1, 0, 1, 1, 1], post=[0, 1, 1, 1, 1, 0, 1],
                                    E3=[0, 1, 0, 3, 3, 3, 3], base=[4, 2, 0, 0, 1, 1, 2]))

    def test_replay_half_and_matched_budget(self):
        d = self.df
        allocation = e.allocate_half(d.E3, d.topic_id)
        np.testing.assert_allclose(allocation, [.25, 1, .25, .5, .5, .5, .5])
        matched = e.matched_allocation(allocation, d.topic_id, d.pre)
        np.testing.assert_allclose(matched, [.625, .625, .25, .5, .5, .5, .5])
        for _, rows in d.groupby(["topic_id", "pre"]):
            self.assertAlmostEqual(allocation[rows.index].sum(), matched[rows.index].sum())

    def test_equal_topics_and_pooled_error_concordance(self):
        d = self.df
        out = e.evaluate_replay(d, ["E3", "base"], seed=9, n_boot=100)
        method = out["methods"]["E3"]
        self.assertAlmostEqual(method["accuracy"]["point"], (2 / 3 + 3 / 4) / 2)
        self.assertAlmostEqual(method["selected_fixes"]["point"], 1.5)
        self.assertAlmostEqual(method["selected_harms"]["point"], .5)
        self.assertEqual(method["fixability_auc"]["point"], 1.)
        self.assertAlmostEqual(method["accuracy_minus_matched"]["point"], .375 / 3 / 2)
        self.assertAlmostEqual(method["extra_fix_contribution"]["point"] +
                               method["avoided_harm_contribution"]["point"],
                               method["accuracy_minus_matched"]["point"])
        self.assertLess(method["fixability_auc"]["valid_boot"], 100)
        json.dumps(out, allow_nan=False)

    def test_topic_resampling_matches_repeated_topic_means(self):
        d = self.df
        allocation = e.allocate_half(d.E3, d.topic_id)
        accuracy = d.pre + allocation * (d.post - d.pre)
        means = accuracy.groupby(d.topic_id).mean().to_numpy()
        draws = np.random.default_rng(42).integers(2, size=(75, 2))
        interval = np.quantile(means[draws].mean(axis=1), [.025, .975])
        result = e.evaluate_replay(d, ["E3"], seed=42, n_boot=75)
        np.testing.assert_allclose(result["methods"]["E3"]["accuracy"]["ci95"], interval)

    def test_invalid_selection_inputs(self):
        for values in [[], [np.nan], [np.inf]]:
            with self.assertRaises(ValueError):
                e.allocate_half(values)
        with self.assertRaises(ValueError):
            e.allocate_half([1, 2], ["single"])
        with self.assertRaises(ValueError):
            e.matched_allocation([1.2, 0], [0, 0], [1, 0])


if __name__ == "__main__":
    unittest.main()
