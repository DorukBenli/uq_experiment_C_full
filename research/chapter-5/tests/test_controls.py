"""Counterfactual controls on miniature fixtures and restricted pilot IDs only."""
from pathlib import Path
import importlib.util
import json
import unittest
import unicodedata

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("controls", ROOT / "analysis" / "controls.py")
c = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(c)


def examples(side="left", family="g"):
    """A is the visible key. The hidden key is A in one world and B in the other."""
    shown = int(side == "right")
    hidden = 1 - shown
    result = []
    for same in (True, False):
        case = family + ("-AA" if same else "-AB")
        answers = ["A", "A"]
        if not same:
            answers[hidden] = "B"
        for evidence in ("both", side, "hidden"):
            pid = (case if evidence == "both" else family) + "-" + evidence
            row = dict(reader="fixture", rule="strict", section="catalogue_opaque",
                       trial=case + "-" + evidence, case=case, family=family, evidence=evidence,
                       pid=pid, same=same, answers=[[x] for x in answers],
                       exact_match_pair=None if evidence == "both" else "triple_anchor")
            text = {arm: "A" for arm in c.ARMS}
            if evidence == "both":
                text[f"single{hidden}"] = text[f"reply{hidden}"] = answers[hidden]
            elif evidence == side:
                text[f"single{hidden}"] = "B"
                text[f"reply{hidden}"] = "[withheld]"
            else:
                text = {arm: "unknown" for arm in c.ARMS}
            for arm, response in text.items():
                row["pid_" + arm] = pid if arm == "direct" else pid + "-" + arm
                row["text_" + arm] = response
            for prefix in c.CONDITIONS.values():
                for i in (0, 1):
                    arm = prefix + str(i) if prefix in {"single", "reply"} else prefix
                    row[prefix + str(i)] = int(text[arm] == answers[i])
            result.append(row)
    return pd.DataFrame(result)


class InterventionControls(unittest.TestCase):
    def setUp(self):
        self.frame = pd.concat([examples(), examples("right", "h")], ignore_index=True)

    def test_partial_copy_and_branch_orientation(self):
        r = c.contrasts(self.frame, n_boot=20)
        self.assertEqual(r["identity"]["balanced_pids"], 4)
        for i, side in enumerate(["left", "right"]):
            part = r["by_evidence"][side]
            copy = part["copy"]
            self.assertEqual((copy["shown_index"], copy["withheld_index"]), (i, 1 - i))
            self.assertEqual(copy["matched_pids"], 1)
            self.assertTrue(copy["verified_ids_and_text"])
            self.assertEqual(copy["direct_copies_visible"], 1)
            self.assertEqual(copy["resolved"]["replacement"]["visible_to_alternative"], 1)
            self.assertEqual(copy["resolved"]["reply"]["visible_to_neither"], 1)
            self.assertEqual(copy["resolved"]["reply"]["shown_target_retains_visible"], 1)
            self.assertEqual(copy["reply_from_both_named"]["visible_to_literal_withheld"], 1)
            self.assertEqual(part["different"]["withheld"]["arms"]["replacement"]["point"], 1)
            self.assertEqual(part["same"]["withheld"]["arms"]["replacement"]["point"], 0)
        pooled = r["matched_partial"]["same"]["withheld_minus_shown"]
        self.assertEqual(pooled["paired"]["reply_minus_both_named"]["point"], -1)
        self.assertEqual(pooled["paired"]["reply_minus_both_named"]["ci95"], [-1, -1])
        json.dumps(r, allow_nan=False)

    def test_visible_interaction_joins_by_hidden_pid(self):
        frame = self.frame.sample(frac=1, random_state=4)
        report = c.contrasts(frame, n_boot=10)
        full = report["by_evidence"]["both"]
        self.assertEqual(full["same"]["arms"]["direct"]["point"], 1)
        self.assertEqual(full["different"]["arms"]["direct"]["point"], .5)
        effect = full["same_minus_different"]
        self.assertEqual(effect["units"], 2)
        self.assertEqual(effect["paired"]["reply_minus_both_named"]["point"], -.5)
        self.assertEqual(effect["paired"]["replacement_minus_direct"]["ci95"], [-.5, -.5])
        # Removing the linkage prevents a false pair based on neighboring rows.
        no_hidden = c.contrasts(frame.loc[frame.evidence != "hidden"], n_boot=0)
        self.assertIsNone(no_hidden["by_evidence"]["both"]["same_minus_different"])

    def test_partial_minus_both_uses_same_case(self):
        left = c.contrasts(self.frame, n_boot=0)["by_evidence"]["left"]
        for kind in ["same", "different"]:
            shift = left[kind]["partial_minus_both"]
            self.assertEqual(shift["shown"]["arms"]["reply"]["point"], 0)
            self.assertEqual(shift["withheld"]["arms"]["reply"]["point"], -1)
            self.assertEqual(shift["withheld"]["arms"]["reply"]["ci95"], [None, None])
        self.assertEqual(left["different"]["partial_minus_both"]["withheld"]["arms"]
                         ["replacement"]["point"], 0)
        self.assertEqual(left["same"]["partial_minus_both"]["withheld"]["arms"]
                         ["replacement"]["point"], -1)

    def test_permutation_and_duplicate_rows(self):
        before = c.contrasts(self.frame, n_boot=20)
        doubled = pd.concat([self.frame, self.frame.iloc[:5]]).sample(frac=1, random_state=12)
        after = c.contrasts(doubled, n_boot=20)
        self.assertEqual(after["duplicate_rows_removed"], 5)
        self.assertEqual(before["by_evidence"], after["by_evidence"])
        self.assertEqual(before["identity"], after["identity"])
        self.assertEqual(before["matched_partial"], after["matched_partial"])

    def test_resampling_weights_whole_families(self):
        df = pd.DataFrame({"family": ["a", "a", "a", "b"]})
        for name in c.CONDITIONS:
            df[name] = [0., 0., 0., 1.]
        r = c._boot(df, 77, seed=11)
        simul = np.random.default_rng(11).integers(2, size=(77, 2)).mean(axis=1)
        self.assertEqual(r["arms"]["direct"]["point"], .5)
        np.testing.assert_allclose(r["arms"]["direct"]["ci95"], np.quantile(simul, [.025, .975]))
        self.assertEqual(r["valid_boot"], 77)

    def test_mixed_rules_and_conflicting_copies_rejected(self):
        for field, value in [("rule", "loose"), ("section", "bad"), ("reader", "other"),
                             ("pid_reply1", "wrong"), ("text_reminder", "different text"),
                             ("direct0", 0), ("single1", 3)]:
            frame = self.frame.copy()
            frame.loc[frame.index[1], field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.contrasts(frame, n_boot=0)
        repeated = pd.concat([self.frame, self.frame.iloc[[1]].assign(reply1=1)])
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            c.contrasts(repeated)

    def test_loose_or_unverified_does_not_claim_raw_identity(self):
        loose = c.contrasts(self.frame.assign(rule="loose"), n_boot=10)
        self.assertIsNone(loose["by_evidence"]["left"]["copy"])
        observed = self.frame.drop(columns=[k for k in self.frame if k.startswith(("pid_", "text_"))])
        report = c.contrasts(observed, n_boot=0)
        self.assertFalse(report["identity"]["texts_checked"])
        self.assertFalse(report["by_evidence"]["right"]["copy"]["verified_ids_and_text"])
        incomplete = c.contrasts(observed[observed.same], n_boot=0)
        self.assertEqual(incomplete["identity"]["incomplete_declared_pids"], 4)
        self.assertIsNone(incomplete["matched_partial"])

    def test_pilot_reader_restriction(self):
        with self.assertRaises(ValueError):
            c.load_pilot("outside-pilot")


HAVE_PILOT = (ROOT / "build/queues/pilot/trials.json").is_file() and all(
    (ROOT / "runs/pilot" / name / "outcomes.parquet").is_file() for name in ("llama", "qwen"))


@unittest.skipUnless(HAVE_PILOT, "Restricted 16-family pilot files unavailable")
class PilotChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = {(name, rule): c.load_pilot(name, rule)
                      for name in ("llama", "qwen") for rule in ("strict", "loose")}
        cls.reports = {k: c.contrasts(frame, n_boot=100) for k, frame in cls.frames.items()}

    def test_all_rendered_ids_and_saved_texts(self):
        for key, report in self.reports.items():
            self.assertEqual((report["trials"], report["families"]), (512, 16))
            audit = report["identity"]
            self.assertEqual((audit["unique_arm_pids"], audit["direct_pids"]), (1904, 288))
            self.assertEqual((audit["shared_pids"], audit["balanced_pids"]), (160, 160))
            self.assertEqual(audit["incomplete_declared_pids"], 0)
            self.assertTrue(audit["arm_ids_checked"] and audit["texts_checked"])
            self.assertEqual(audit["hidden_alias_mentions_by_arm"], {})
            self.assertEqual(report["by_evidence"]["both"]["same_minus_different"]["units"], 32)

    def test_real_partial_counts_match_raw_hidden_key(self):
        for reader in ("llama", "qwen"):
            frame = self.frames[reader, "strict"]
            groups = self.reports[reader, "strict"]["by_evidence"]
            for side, shown in c.SHOWN.items():
                subset = frame[(frame.evidence == side) & (~frame.same)]
                self.assertEqual(subset.pid.nunique(), 64)
                def norm(text):
                    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
                visible = subset.answers.map(lambda g: norm(g[shown][0]))
                alternate = subset.answers.map(lambda g: norm(g[1 - shown][0]))
                direct = subset.text_direct.map(norm)
                reply = subset[f"text_reply{1 - shown}"].map(norm)
                copy = groups[side]["copy"]
                self.assertEqual(copy["direct_copies_visible"], int((direct == visible).sum()))
                observed = copy["resolved"]["reply"]
                self.assertEqual(observed["visible_to_alternative"],
                                 int(((direct == visible) & (reply == alternate)).sum()))
                self.assertEqual(observed["visible_to_neither"],
                                 int(((direct == visible) & ~reply.eq(visible) & ~reply.eq(alternate)).sum()))

    def test_pilot_interactions_and_permutation(self):
        frame = self.frames["qwen", "strict"]
        result = c.contrasts(frame.sample(frac=1, random_state=177), n_boot=100)
        self.assertEqual(result, self.reports["qwen", "strict"])
        for reader in ("qwen", "llama"):
            for rule in ("strict", "loose"):
                frame = self.frames[reader, rule]
                full = frame[frame.evidence == "both"]
                measured = full.groupby("same")["reply_minus_both_named"].mean()
                actual = self.reports[reader, rule]["by_evidence"]["both"]["same_minus_different"]
                self.assertAlmostEqual(actual["paired"]["reply_minus_both_named"]["point"],
                                       measured[True] - measured[False])


if __name__ == "__main__":
    unittest.main()
