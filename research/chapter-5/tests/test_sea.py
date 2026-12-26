"""CPU checks for Section 5. No model, network or task label is needed."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import log
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

BASE = Path(__file__).resolve().parents[1]
LEGACY = BASE.parent / "ask-again-uncertainty/analysis"
ARCHIVE = BASE.parents[1] / "pipeline/pretoken-steering/reclarification/followup/experiment-results.zip"


def load_module(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sea = load_module(BASE / "analysis/sea.py")


def binary_entropy(p):
    return -p * log(p) - (1 - p) * log(1 - p)


def fixture():
    """Sample frequencies exactly match all four binary predictive distributions."""
    counts = np.array([[8, 2], [6, 8]])
    draws = (np.arange(10)[None, None, :] >= counts[:, :, None]).astype(int)
    probs = np.stack([counts, 10 - counts], axis=-1) / 10
    return draws, np.log(probs), [8, 12]


class TestSEA(unittest.TestCase):
    def test_exact_binary_decomposition(self):
        draws, log_prob, labels = fixture()
        expected_h = [binary_entropy(.5), binary_entropy(.7)]
        expected_r = [binary_entropy(.8), (binary_entropy(.6) + binary_entropy(.8)) / 2]
        result = sea.estimate(draws, log_prob, labels)
        self.assertAlmostEqual(result["residual"], sum(expected_r) / 2)
        self.assertAlmostEqual(result["specification"], (sum(expected_h) - sum(expected_r)) / 2)
        self.assertAlmostEqual(result["epistemic"], binary_entropy(.6) - sum(expected_h) / 2)
        self.assertAlmostEqual(result["total"], binary_entropy(.6))
        np.testing.assert_allclose(result["per_member_total"], expected_h)
        np.testing.assert_allclose(result["per_member_residual"], expected_r)
        np.testing.assert_allclose(result["per_member_specification"], sea.empirical_mi(draws, labels))
        self.assertLess(abs(result["audit"]["additivity_error"]), 1e-14)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    @unittest.skipUnless((LEGACY / "probes.py").exists(), "Historical analysis unavailable")
    def test_repository_two_choice_equivalence(self):
        with patch.dict(sys.modules, {"analyze": load_module(LEGACY / "analyze.py")}):
            previous = load_module(LEGACY / "probes.py")
        common = dict(source_id="fixture", dataset="toy", candidate_years=[1, 2], vocabulary=["a", "b"])
        old = previous.sea([dict(common, p1=.8, p2=.2)], [dict(common, p1=.6, p2=.8)])
        new = sea.estimate(*fixture())
        for a, b in [("specification", "spec_log_1"), ("residual", "residual_log"),
                     ("epistemic", "reader_js"), ("total", "total_log")]:
            self.assertAlmostEqual(new[a], old[b][0], places=13)

    def test_dense_cross_scoring_duplicates_and_incomplete_pool(self):
        # Both candidates 0 and 1 denote A. Each is absent from one branch.
        d = [[[0, 0, 0, 2], [1, 1, 2, 2]]]
        p = [[[.2, .1, .1], [.25, .25, .25]]]
        out = sea.estimate(d, np.log(p), [5, 5, 11])
        res = -(3 * log(.3) + log(.1) + 2 * log(.5) + 2 * log(.25)) / 8
        total = -(5 * log(.4) + 3 * log(.175)) / 8
        self.assertAlmostEqual(out["total"], total)
        self.assertAlmostEqual(out["residual"], res)
        self.assertAlmostEqual(out["specification"], total - res)
        self.assertEqual(out["epistemic"], 0)
        self.assertEqual(out["partition"]["draws_per_class"], [5, 3])
        self.assertEqual(out["partition"]["strings_per_class"], [2, 1])
        self.assertEqual(out["audit"]["duplicate_draws"], 5)
        self.assertEqual(out["audit"]["within_branch_duplicates"], [[2, 2]])
        self.assertEqual(out["audit"]["draws_per_string"], [3, 2, 3])
        np.testing.assert_allclose(out["audit"]["log_pool_mass"], np.log([[.4, .75]]))

    def test_realistic_shape_against_independent_probability_space_calculation(self):
        rng = np.random.default_rng(34)
        d = rng.integers(11, size=(2, 5, 10))
        d.ravel()[:11] = np.arange(11)
        p = .85 * rng.dirichlet(np.ones(11), size=(2, 5))
        c = np.array([1, 0, 1, 4, 2, 3, 0, 4, 0, 2, 3])
        out = sea.estimate(d, np.log(p), c)
        neglog = []
        for m, z, k in np.ndindex(d.shape):
            matched = c == c[d[m, z, k]]
            distributions = p[m, z], p[m].mean(axis=0), p.mean(axis=(0, 1))
            neglog.append([-log(q[matched].sum()) for q in distributions])
        residual, member, total = np.mean(neglog, axis=0)
        expected = [residual, member - residual, total - member, total]
        keys = ["residual", "specification", "epistemic", "total"]
        np.testing.assert_allclose([out[k] for k in keys], expected, atol=1e-13)
        swapped = sea.estimate(d[::-1, ::-1], np.log(p[::-1, ::-1]), c)
        np.testing.assert_allclose([swapped[k] for k in keys], expected, atol=1e-13)

    def test_appendix_i_is_own_support(self):
        d = [[[0], [1]], [[2], [2]]]
        lp = np.log([[[.6, .1, .3], [.1, .6, .3]], [[.4, .4, .2], [.4, .4, .2]]])
        g = [0, 1, 0]
        shared = sea.estimate(d, lp, g)
        own = sea.estimate_member(d, lp, g, 0)
        self.assertEqual(own, sea.estimate_member(d, lp, g, np.uint64(0)))
        self.assertAlmostEqual(own["specification"], log(.6 / .35))
        self.assertNotAlmostEqual(own["specification"], shared["per_member_specification"][0])
        self.assertEqual(own["epistemic"], 0)
        self.assertEqual(own["audit"]["parent_candidate_ids"], [0, 1])
        self.assertAlmostEqual(sea.estimate_member(d, lp, g, 1)["total"], -log(.2))

    def test_identical_branches_and_singletons(self):
        d = [[[0, 1], [1, 1], [0, 0]]]
        lp = np.log([[[.14, .26]] * 3])
        result = sea.estimate(d, lp, [1, 9])
        self.assertEqual(result["specification"], 0)
        self.assertEqual(result["epistemic"], 0)
        self.assertGreater(sea.empirical_mi(d)[0], 0)
        lone = sea.estimate([[[0]], [[1]]], np.log([[[.8, .2]], [[.2, .8]]]), [0, 1])
        self.assertEqual(lone["specification"], 0)
        self.assertGreater(lone["epistemic"], 0)
        empty_uncertainty = sea.estimate([[[0]]], [[[0.]]], [123])
        self.assertEqual(empty_uncertainty["total"], 0)

    def test_numerical_range_and_true_zeros(self):
        tiny = sea.estimate([[[0, 1]]], [[[-1000., -1001.]]], [0, 0])
        self.assertAlmostEqual(tiny["total"], 1000 - log(1 + np.exp(-1)))
        out = sea.estimate([[[0], [1]]], [[[0., -np.inf], [-np.inf, 0.]]], [0, 1])
        self.assertEqual(out["residual"], 0)
        self.assertAlmostEqual(out["specification"], log(2))
        self.assertEqual(out["audit"]["zero_cross_scores"], 2)
        json.dumps(out, allow_nan=False)

    def test_negative_monte_carlo_estimates_and_overlapping_events_are_flagged(self):
        p = np.log([[[.1, .9], [.9, .1]]])
        out = sea.estimate([[[0], [1]]], p, [0, 1])
        self.assertAlmostEqual(out["specification"], log(.1 / .5))
        self.assertEqual(out["audit"]["negative_components"], ["specification"])
        self.assertEqual(out["audit"]["negative_member_specification"], [0])
        epi = sea.estimate([[[0]], [[1]]], p.transpose(1, 0, 2), [0, 1])
        self.assertAlmostEqual(epi["epistemic"], log(.1 / .5))
        bad = sea.estimate([[[0, 1]]], np.log([[[.75, .75]]]), [2, 2])
        self.assertAlmostEqual(bad["total"], -log(1.5))
        self.assertEqual(bad["audit"]["classes_over_unit_mass"], 1)
        self.assertEqual(bad["audit"]["branches_over_unit_mass"], 1)

    def test_invalid_inputs(self):
        d, lp, g = fixture()
        cases = [
            (d[0], lp, g), (d, lp[0], g), (d, lp[:1], g), (d[:, :, :0], lp, g),
            (d, lp, [0]), (d, lp, [[1, 2]]), (d, lp, [-1, 3]), (d, lp, [1.0, 2.0]),
            (d + 1, lp, g), (d - 1, lp, g), (d.astype(float), lp, g), (d.astype(bool), lp, g),
            (d * 0, lp, g), (d, -lp, g), (d, np.full_like(lp, np.nan), g),
            (d, np.full_like(lp, -np.inf), g), (d, np.full_like(lp, np.inf), g),
        ]
        for i, values in enumerate(cases):
            with self.subTest(index=i), self.assertRaises(ValueError):
                sea.estimate(*values)
        for member in (-1, 2, True, 1.0):
            with self.assertRaises(ValueError):
                sea.estimate_member(d, lp, g, member)


class TestBaselines(unittest.TestCase):
    def test_hou_mi_and_greedy_disagreement(self):
        # Same pooled counts. One set has predictable labels conditional on
        # clarification, the other has independent answers and clarifications.
        d = [[[0, 0], [1, 1]], [[0, 1], [1, 0]]]
        np.testing.assert_allclose(sea.empirical_mi(d), [log(2), 0])
        self.assertEqual(sea.empirical_mi(d, [5, 5]), [0., 0.])
        self.assertEqual(sea.pairwise_disagreement([[0, 1], [1, 1]]), [1., 0.])
        self.assertEqual(sea.pairwise_disagreement([[0, 1, 2]], [4, 4, 3]), [2 / 3])
        self.assertEqual(sea.pairwise_disagreement([[0]]), [0.])
        self.assertEqual(sea.empirical_mi([[[0, 0, 1, 2]]]), [0.])

    def test_hou_refusal_sensitivity(self):
        draws = np.array([[[0, 9], [1, 1], [9, 9]], [[9, 9], [9, 9], [9, 9]]])
        raw = sea.empirical_mi(draws)
        self.assertEqual(sea.hou(draws)["per_member_mi"], raw)
        result = sea.hou(draws, unknown=(draws == 9))
        # Member 0 has conditional P(A) = .75, 0, .5 with the last branch
        # removed in the paper rule. Member 1 has no usable answer.
        self.assertAlmostEqual(result["per_member_mi"][0], binary_entropy(.375) - binary_entropy(.75) / 2)
        self.assertAlmostEqual(result["released_drop_rule_mi"][0],
                               binary_entropy(1.25 / 3) - (binary_entropy(.75) + log(2)) / 3)
        self.assertEqual(result["audit"][0]["all_unknown_clarifications"], [2])
        self.assertIsNone(result["per_member_mi"][1])
        self.assertEqual(result["released_drop_rule_mi"][1], 0)
        self.assertEqual(sea.empirical_mi(draws), raw)
        for bad in (draws, [True], np.zeros((2, 3), dtype=bool)):
            with self.assertRaises(ValueError):
                sea.hou(draws, unknown=bad)

    def test_two_nli_rules_and_count_entropy(self):
        links = np.eye(4, dtype=bool)
        links[0, 1] = links[1, 0] = links[1, 2] = links[2, 1] = links[2, 3] = True
        self.assertEqual(sea.representative_partition(links), [0, 0, 1, 2])
        self.assertEqual(sea.intent_partition(links), [0, 0, 0, 0])
        self.assertEqual(sea.intent_sim(links), 0)
        # Moving the middle item to the front changes the representative.
        reorder = [1, 0, 2, 3]
        self.assertEqual(sea.representative_partition(links[np.ix_(reorder, reorder)]), [0, 0, 0, 1])
        links[2, 3] = False
        self.assertAlmostEqual(sea.intent_sim(links), binary_entropy(.75))
        self.assertAlmostEqual(sea.intent_sim(links, [0, 1, 2, 3, 3]), binary_entropy(.6))
        self.assertAlmostEqual(sea.semantic_entropy([0, 1, 0, 2], [7, 7, 3]), binary_entropy(.75))
        self.assertAlmostEqual(sea.co_sement(["US", "UK", "US", "US"]), binary_entropy(.75))
        self.assertAlmostEqual(sea.co_sement([1, 2, 1, 1]), binary_entropy(.75))

    def test_branch_js_and_reversal(self):
        p = sea.menu_probabilities(np.log([.9, .1]), np.log([.25, .75]))
        np.testing.assert_allclose(p, [.825, .175])
        self.assertAlmostEqual(sea.branch_js([.8, .2], [.2, .8]), log(2) - binary_entropy(.8))
        self.assertAlmostEqual(sea.branch_js([1, 0], [0, 1]), log(2))
        self.assertEqual(sea.branch_js([.1, .6, .3], [.1, .6, .3]), 0)

    @unittest.skipUnless(ARCHIVE.exists(), "Historical menu records unavailable")
    def test_2168_archived_branch_divergences(self):
        n = 0
        with ZipFile(ARCHIVE) as archive:
            for reader in ("llama", "qwen"):
                for dataset in ("temporal", "tables", "prose"):
                    rows = json.loads(archive.read(f"run/{reader}-{dataset}.json"))
                    for row in rows:
                        self.assertAlmostEqual(sea.branch_js(*row["branch"]), row["branch_js"], places=13)
                        n += 1
        self.assertEqual(n, 2168)

    def test_reject_missing_or_malformed_baseline_inputs(self):
        for bad in ([], ["", "X"], [True], ["A", 1], "A", [1.2], [-1]):
            with self.assertRaises(ValueError):
                sea.co_sement(bad)
        for bad in ([], [[1, 0], [0, 1]], [[True, False]], [True]):
            for method in (sea.intent_partition, sea.representative_partition):
                with self.assertRaises(ValueError):
                    method(bad)
        for method, values in (
            (sea.semantic_entropy, ([],)), (sea.semantic_entropy, ([1], [0])),
            (sea.intent_sim, (np.eye(2, dtype=bool), [0, 0])),
            (sea.pairwise_disagreement, ([-1],)), (sea.empirical_mi, ([[0, 1]],)),
            (sea.menu_probabilities, ([.4], [.2])), (sea.menu_probabilities, ([1, 2], [2, 3, 5])),
            (sea.branch_js, ([.2, .3], [.7, .3])), (sea.branch_js, ([1, 0], [0, 1, 0])),
            (sea.branch_js, ([-.1, 1.1], [.5, .5])), (sea.branch_js, ([np.nan, 0], [.5, .5])),
        ):
            with self.subTest(name=method.__name__), self.assertRaises(ValueError):
                method(*values)


if __name__ == "__main__":
    unittest.main()
