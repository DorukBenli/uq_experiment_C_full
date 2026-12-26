"""Negative controls for masking, split separation and hash reproducibility."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "data"))
import dialogues as chat
import prepare


def case(left, right, suffix):
    return dict(id="t" + str(suffix), source="situated", family="g1", split="development",
                question="Who led the club?", answers=[[left], [right]], same=left == right,
                keys=["2020", "2023"], intents=["2020", "2023"],
                records=[dict(key="2019", value="other"), dict(key="2023", value=right),
                         dict(key="2020", value=left), dict(key="2022", value="ignored")],
                meta=dict(source_id="q1", pair_id="p1", screened=True))


class EvidenceTests(unittest.TestCase):
    def test_redaction_covers_all_arms(self):
        r = case("Alice", "Bob", 0)
        r["meta"]["secret"] = "not visible"
        for mask in ((), (0,), (1,), (0, 1)):
            view = chat.public_view(r, mask)
            arms = chat.render(view)
            self.assertEqual(set(arms), set(prepare.ARM_NAMES))
            for arm in arms.values():
                value = chat.canonical(arm)
                self.assertNotIn("not visible", value)
                self.assertEqual(arm[0]["content"], chat.ANSWER)
                self.assertEqual("Alice" in value, 0 in mask)
                self.assertEqual("Bob" in value, 1 in mask)
                self.assertEqual("other" in value, len(mask) == 2)
                self.assertEqual("ignored" in value, len(mask) == 2)
                self.assertEqual([t["role"] for t in arm][1::2], ["user"] * (len(arm) // 2))

    def test_no_hidden_or_future_information(self):
        one = case("Alice", "Bob", 0)
        two = case("Alice", "Alice", 1)
        two.update(family="arbitrary", split="test")
        for mask in ((), (0,)):
            self.assertEqual(chat.render(chat.public_view(one, mask)),
                             chat.render(chat.public_view(two, mask)))
        two["answers"] = [["xxx"], ["yyy"]]
        self.assertEqual(chat.public_view(one, (0,)), chat.public_view(two, (0,)))

    def test_no_answer_instruction_for_policy(self):
        h = chat.render(chat.public_view(case("X", "Y", 0), ()))["direct"]
        self.assertNotIn(chat.ANSWER, chat.canonical(chat.neutral(h)))
        for reverse, letter in [(False, "A"), (True, "B")]:
            c = chat.policy_choice(h, reverse)
            self.assertIn(letter + ". Ask", c[-1]["content"])
            self.assertNotIn(chat.ANSWER, chat.canonical(c))
        self.assertEqual(h[0]["content"], chat.ANSWER)

    def test_closed_does_not_reveal_branches(self):
        r = dict(source="ambigqa", question="Who won?", records=[], keys=[],
                 intents=["Who won Wimbledon?", "Who won the Open?"])
        chatlog = chat.render(chat.public_view(r, ()))
        self.assertNotIn("Wimbledon", chat.canonical(chatlog["direct"]))
        self.assertNotIn("Open", chat.canonical(chatlog["direct"]))
        self.assertNotIn("Wimbledon", chat.canonical(chatlog["single1"]))
        self.assertIn("Wimbledon", chat.canonical(chatlog["reply0"]))
        self.assertIn("Open", chat.canonical(chatlog["both_named"]))
        self.assertIn(r["question"], chatlog["reminder"][-1]["content"])
        with self.assertRaises(ValueError):
            chat.public_view(r, (1,))

    def test_perfect_matching_and_duplication(self):
        rows = [case(a, b, i) for i, (a, b) in enumerate(
            [("x", "x"), ("x", "y"), ("y", "x"), ("y", "y")])]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            results = prepare.compile_prompts(rows, {"g1": 0}, out)
            self.assertEqual(results["trials"], 16)
            self.assertEqual(results["unique_decisions"], 9)
            for p in prepare.read(out / "inputs.jsonl"):
                self.assertEqual(set(p), {"pid", "messages"})
                self.assertEqual(chat.digest(p["messages"]), p["pid"])
            self.assertEqual(prepare.compile_prompts(rows[::-1], {"g1": 0}, out), results)
            with self.assertRaisesRegex(ValueError, "Unbalanced"):
                prepare.compile_prompts(rows[:-1], {"g1": 0}, out)

    def test_family_leakage_and_record_corruption(self):
        one = case("x", "y", 0)
        other = case("x", "y", 1)
        other["family"] = "g2"
        with self.assertRaisesRegex(ValueError, "Duplicate request"):
            prepare.check_inventory([one, other])
        other["answers"][1] = ["z"]
        with self.assertRaisesRegex(ValueError, "Bad record"):
            prepare.check_inventory([other])
        one["split"] = "test"
        with self.assertRaisesRegex(ValueError, "role"):
            prepare.check_inventory([one])

    def test_opaque_triad_keeps_partial_anchor(self):
        data = []
        for i, value in enumerate(["yes", "no"]):
            keys = ["Red", ["Green", "Blue"][i]]
            row = dict(id=str(i), source="sgd", split="test", question="Does it have parking?",
                       family="abc", keys=keys, intents=keys, answers=[["yes"], [value]],
                       records=[dict(key=keys[0], value="yes"), dict(key=keys[1], value=value)],
                       same=i == 0, meta=dict(venue_ids=[17, i]))
            data.append(row)
        copy_before = copy.deepcopy(data)
        a, b = prepare.masked_variants(data)
        self.assertEqual(data, copy_before)
        for c in (a, b):
            self.assertNotIn("Red", chat.canonical(chat.render(chat.public_view(c, (0, 1)))))
        anchor = (a["meta"]["anchor_index"],)
        self.assertEqual(chat.public_view(a, anchor), chat.public_view(b, anchor))
        self.assertNotEqual(chat.public_view(a, (0, 1)), chat.public_view(b, (0, 1)))

    @unittest.skipUnless((HERE / "build/manifest.json").exists(), "Run the full data builder first")
    def test_local_lock_and_cross_split_audit(self):
        out = HERE / "build"
        expected = json.loads((HERE / "data/manifest.json").read_text(encoding="utf8"))
        self.assertEqual(prepare.audit_files(out), expected)
        keys = prepare.read(out / "gold.jsonl")
        members = {}
        for key in keys:
            partition = (key["split"], key["fold"])
            self.assertEqual(members.setdefault(key["family"], partition), partition)
            self.assertEqual(key["fold"] is not None, key["split"] == "development")
        self.assertEqual(len(members), expected["checks"]["families"])
        self.assertEqual(sum(expected["temporal_folds"]), 329)
        self.assertEqual(expected["inventory"]["ambigqa"]["families"], 316)


if __name__ == "__main__":
    unittest.main()
