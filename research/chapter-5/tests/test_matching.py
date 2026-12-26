"""Offline outcome scoring tests. No study generations are read."""
from pathlib import Path
import importlib.util
import itertools
import json
from hashlib import sha256
import tempfile
import unittest

FILE = Path(__file__).resolve().parents[1] / "data" / "matching.py"
SPEC = importlib.util.spec_from_file_location("matching", FILE)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class Credit(unittest.TestCase):
    def test_normalized_alias_equality(self):
        self.assertTrue(m.correct("  ＳＴＲＡＳＳＥ\n Nord  ", ["Straße Nord", "North"]))
        self.assertTrue(m.correct(" CENTER ", ["centre", "center"]))
        self.assertFalse(m.correct("Yes.", ["yes"]))
        self.assertFalse(m.correct("", ["no"]))
        self.assertFalse(m.correct("Yes？", ["yes?"]))
        self.assertFalse(m.correct("\n", ["yes"], "loose"))

    def test_malformed_targets_fail(self):
        for aliases in ([], "Berlin", [""], ["Berlin", " "]):
            with self.assertRaises(ValueError):
                m.correct("Berlin", aliases)
        with self.assertRaises(TypeError):
            m.correct(None, ["yes"])
        with self.assertRaises(ValueError):
            m.correct("yes", ["yes"], "unknown")

    def test_false_positive_sensitivity(self):
        for answer, gold in [
                ("America", "America/Chicago"), ("America", "America/New_York"),
                ("Yes or no?", "yes"), ("Yes or no?", "no"), ("not yes", "yes"),
                ("No, yes", "no"), ("not 3.0", "3"), ("4", "4.25"),
                ("1999 or 2008", "2008"), ("21 May 1995", "14 May 1995"),
                ("John", "1 John"), ("The", "The Gospel of Luke"),
                ("Genesis 1:1", "Genesis 1:2"), ("Paris and London", "London")]:
            with self.subTest(answer=answer, gold=gold):
                self.assertFalse(m.correct(answer, [gold]))
                self.assertTrue(m.correct(answer, [gold], "loose"))

    def test_numbers_and_word_boundaries(self):
        for answer, gold in [("1", "10"), ("3", "13"), ("4.1", "4.15"),
                             ("no", "Norway"), ("us", "Russia"), ("yes", "yesterday"),
                             ("Rome", "Romeo"), ("New", "America/New_York")]:
            self.assertFalse(m.correct(answer, [gold], "loose"))
        self.assertTrue(m.correct("4.50", ["4.5", "4.50"]))
        self.assertFalse(m.correct("4.5", ["4.50"]))

    def test_f1_threshold_and_multiplicity(self):
        self.assertTrue(m.correct("alpha beta gamma delta epsilon", ["alpha delta beta rho sigma"], "loose"))
        self.assertFalse(m.correct("alpha beta gamma delta epsilon zeta",
                                   ["alpha delta beta rho sigma"], "loose"))
        self.assertFalse(m.correct("a a a a b", ["a b c d e"], "loose"))


class Measurement(unittest.TestCase):
    def setUp(self):
        self.gold = [["blue"], ["red"]]
        self.outputs = dict(direct="blue", single0="red", single1="red")

    def test_mixed_transitions_do_not_create_net_gain(self):
        result = m.measure(self.gold, self.outputs)
        self.assertEqual([result[x] for x in ["direct0", "direct1", "single0", "single1"]],
                         [1, 0, 0, 1])
        self.assertEqual((result["fix1"], result["harm0"]), (1, 1))
        self.assertEqual((result["fixes"], result["harms"]), (1, 1))
        self.assertEqual((result["fix_rate"], result["harm_rate"]), (1.0, 1.0))
        self.assertEqual((result["gain"], result["helps"], result["harm"]), (0, 0, 0))
        self.assertFalse(any(k.startswith(("reply", "both_named", "reminder")) for k in result))
        json.dumps(result, allow_nan=False)

    def test_same_answer_gain_is_possible(self):
        same = [["blue"], ["blue"]]
        result = m.measure(same, dict(direct="no", single0="blue", single1="blue"))
        self.assertEqual((result["known"], result["helps"], result["gain"]), (2, 1, 1.0))
        self.assertEqual(result["fixes"], 2)
        self.assertIsNone(result["harm_rate"])
        result = m.measure(same, dict(direct="blue", single0="blue", single1="no"))
        self.assertEqual((result["known"], result["harm"], result["gain"]), (1, 1, -.5))
        self.assertIsNone(result["fix_rate"])

    def test_all_discrete_outcomes_and_swap_symmetry(self):
        for rule, answer in itertools.product(["strict", "loose"], ["blue", "red"]):
            gold = [["blue"], [answer]]
            for d, s0, s1 in itertools.product(["", "blue", "red", "blue or red"], repeat=3):
                out = dict(direct=d, single0=s0, single1=s1)
                scores = m.measure(gold, out, rule)
                rev = m.measure(gold[::-1], dict(direct=d, single0=s1, single1=s0), rule)
                for key in ["gain", "known", "harms", "fixes", "helps", "harm",
                            "direct_accuracy", "clarified_accuracy"]:
                    self.assertEqual(scores[key], rev[key])
                self.assertEqual(2 * scores["gain"], scores["fixes"] - scores["harms"])
                self.assertEqual(scores["helps"], scores["gain"] > 0)
                self.assertEqual(scores["harm"], scores["gain"] < 0)
                if scores["known"] == 0:
                    self.assertFalse(scores["helps"])

    def test_appended_controls_are_separate(self):
        core = m.measure(self.gold, self.outputs)
        extras = dict(reply0="blue", reply1="red", both_named="blue", reminder="")
        result = m.measure(self.gold, {**self.outputs, **extras})
        self.assertEqual({k: result[k] for k in core}, core)
        self.assertEqual(result["reply_accuracy"], 1)
        self.assertEqual(result["reply_minus_single"], .5)
        self.assertEqual(result["single_minus_both_named"], 0)
        self.assertEqual(result["reply_minus_both_named"], .5)
        self.assertEqual(result["reply_minus_reminder"], 1)
        self.assertEqual(result["reminder_gain"], -.5)
        partial = m.measure(self.gold, dict(self.outputs, reply1="red", reply0=None))
        self.assertEqual(partial["reply1"], 1)
        self.assertNotIn("reply_accuracy", partial)

    def test_missing_generations_fail(self):
        for arm in m.CORE:
            missing = self.outputs.copy()
            del missing[arm]
            with self.assertRaises(ValueError):
                m.measure(self.gold, missing)
            missing[arm] = None
            with self.assertRaises(ValueError):
                m.measure(self.gold, missing)
        with self.assertRaises(ValueError):
            m.measure([["red"]], self.outputs)

    def test_credit_rule_can_reverse_apparent_gain(self):
        outputs = dict(direct="red or blue", single0="blue", single1="none")
        self.assertEqual(m.measure(self.gold, outputs, "strict")["gain"], .5)
        self.assertEqual(m.measure(self.gold, outputs, "loose")["gain"], -.5)


class Audit(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="reader-v1-seed1", reader="unused", source="unused",
                        question="Which zone?", intents=["North", "South"],
                        answers=[["America/Denver"], ["America/Chicago"]],
                        outputs=dict(direct="America", single0="America/Denver",
                                     single1="America/Chicago", reminder=""))

    def test_blind_fields_and_reproducible_join(self):
        rows = [self.row, dict(self.row, id="reader-v2-seed1")]
        public, private = m.dispute_panel(rows, salt="fixture")
        other, _ = m.dispute_panel(rows[::-1], salt="fixture")
        changed, _ = m.dispute_panel(rows, salt="another")
        self.assertEqual(public, other)
        self.assertNotEqual(public, changed)
        self.assertEqual(len(public), 4)
        self.assertEqual(len(private), 4)
        for item in public:
            self.assertEqual(set(item), {"blind_id", "response", "aliases", "question", "intent"})
            info = private[item["blind_id"]]
            self.assertEqual(info["arm"], "direct")
            self.assertEqual(item["aliases"], self.row["answers"][info["branch"]])
            self.assertFalse(info["strict"])
            self.assertTrue(info["loose"])
        self.assertNotIn("reader", json.dumps(public))
        json.dumps(private, allow_nan=False)

    def test_optional_blind_controls_and_invalid_inputs(self):
        rows, key = m.dispute_panel([self.row], salt="x", control_fraction=1)
        self.assertEqual((len(rows), len(key)), (6, 6))
        self.assertEqual(sum(r["strict"] == r["loose"] for r in key.values()), 4)
        for args in [dict(salt=""), dict(salt="x", control_fraction=2)]:
            with self.assertRaises(ValueError):
                m.dispute_panel([self.row], **args)
        with self.assertRaises(ValueError):
            m.dispute_panel([self.row, self.row], salt="x")

    def test_cross_credit_differs_from_fragment_risk(self):
        base = dict(source="source", family="f1", same=False, answers=self.row["answers"])
        data = [base, base, dict(base, family="f2", answers=[["Mark 2:1"], ["Mark 2:2"]]),
                dict(base, family="f3", answers=[["blue"], ["BLUE"]])]
        audit = m.alias_audit(data)["source"]
        self.assertEqual(audit["different"], dict(cases=4, families=3))
        self.assertEqual(audit["strict_collision"]["cases"], 1)
        self.assertEqual(audit["loose_collision"]["cases"], 2)
        self.assertEqual(audit["loose_shared_token"]["cases"], 4)
        self.assertEqual(audit["loose_two_answers"]["cases"], 4)


class FrozenGold(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.row = dict(trial="t1", case="c1", section="place_square_named", family="f",
                        source="geonames", same=False,
                        answers=[["America/Denver"], ["America/Chicago"]])

    def store(self, rows):
        blob = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
        (self.folder / "gold.jsonl").write_bytes(blob)
        manifest = dict(sha256={"gold.jsonl": sha256(blob).hexdigest()}, trials=len(rows),
                        checks={"unique_ids": len({row["case"] for row in rows})})
        (self.folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_multiple_masks_count_once(self):
        self.store([self.row, dict(self.row, trial="t2")])
        report = m.audit_gold(self.folder)
        self.assertEqual((report["trials"], report["cases"]), (2, 1))
        self.assertEqual(report["fragment_stress"]["place_square_named"],
                         dict(different=1, loose_both=1, strict_both=0))
        json.dumps(report, allow_nan=False)

    def test_audit_catches_mask_disagreement_or_file_drift(self):
        self.store([self.row, dict(self.row, trial="t2", answers=[["X"], ["Y"]])])
        with self.assertRaisesRegex(ValueError, "across evidence masks"):
            m.audit_gold(self.folder)
        self.store([self.row, self.row])
        with self.assertRaisesRegex(ValueError, "Repeated trial"):
            m.audit_gold(self.folder)
        (self.folder / "gold.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Changed gold"):
            m.audit_gold(self.folder)


if __name__ == "__main__":
    unittest.main()
