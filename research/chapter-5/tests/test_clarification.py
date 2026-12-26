"""Prompt and parsing checks using public inputs only. No inference."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "experiments"))
sys.path.insert(0, str(BASE / "data"))
import clarification as prompts
import dialogues

BUILD = BASE / "build"
QUESTION = "Which one did you have in mind?"
ITEMS = ["I mean Acorn.", "Oak or Elm.", "I meant Acorn.", "Oak or Elm.", "Acorn, please."]


def closed():
    # The named supplied readings are deliberately absent from the public chat.
    return dialogues.problem(dict(
        table=[], year=False, options=["RESERVED_READING_A", "RESERVED_READING_B"],
        history=[dialogues.turn("user", "When did the series Beacon end?")]))


def controlled():
    return dict(
        history=[
            dialogues.turn("user", "Can you recommend a restaurant near the station?"),
            dialogues.turn("assistant", "What kind of food would you like?"),
            dialogues.turn("user", "Italian. I have one in mind. Does it have outdoor seating?"),
        ],
        year=False, options=["Oak or Elm", "Acorn"],
        table=[("Acorn", "CELL_A_123"), ("Oak or Elm", "CELL_B_456")])


def proposal_chats(direct):
    return [
        prompts.clarify(direct), prompts.ask(direct), prompts.simulate(direct, QUESTION),
        prompts.group(direct, ITEMS), prompts.group_step(direct, ITEMS, [1, 2])[0],
    ]


class ClarificationPrompts(unittest.TestCase):
    def assert_native(self, chat):
        self.assertIsInstance(chat, list)
        self.assertGreaterEqual(len(chat), 2)
        self.assertEqual(chat[0]["role"], "system")
        self.assertEqual(chat[-1]["role"], "user")
        for i, entry in enumerate(chat):
            self.assertEqual(set(entry), {"role", "content"})
            self.assertEqual(entry["role"], "system" if not i else "user" if i % 2 else "assistant")
            self.assertTrue(entry["content"].strip())

    def test_natural_closed_book(self):
        direct = closed()
        before = deepcopy(direct)
        for chat in proposal_chats(direct):
            self.assert_native(chat)
            text = json.dumps(chat)
            self.assertIn("When did the series Beacon end?", text)
            self.assertNotIn("RESERVED_READING", text)
            self.assertNotIn(dialogues.ANSWER, text)
        self.assertEqual(prompts.clarify(direct)[0]["content"], prompts.REWRITE)
        rewritten = "When did the British version of Beacon air its final episode?"
        answered = prompts.resolve(direct, rewritten)
        self.assertEqual(answered, [direct[0], dialogues.turn("user", rewritten)])
        answered[0]["content"] = "mutated"
        self.assertEqual(direct, before)

    def test_record_answers_cannot_change_any_proposal_prompt(self):
        view = controlled()
        before = deepcopy(view)
        expected = proposal_chats(dialogues.problem(view))
        for left in ("red", "blue", dialogues.HIDDEN):
            for right in ("red", "blue", dialogues.HIDDEN):
                table = [("Acorn", left), ("Oak or Elm", right)]
                direct = dialogues.problem({**view, "table": table})
                self.assertEqual(proposal_chats(direct), expected)
        for chat in expected:
            self.assert_native(chat)
            text = json.dumps(chat)
            self.assertIn("recommend a restaurant", text)
            self.assertIn("Italian. I have one in mind.", text)
            self.assertIn("I mean either Oak or Elm or Acorn.", text)
            self.assertNotIn("CELL_", text)
            self.assertNotIn(dialogues.HIDDEN, text)
            self.assertNotIn(dialogues.ANSWER, text)
        self.assertEqual(expected[0][0]["content"], prompts.SELECT)
        self.assertTrue(expected[0][-3]["content"].endswith("\nAcorn\nOak or Elm"))
        self.assertEqual(view, before)

    def test_retain_visible_table_for_answer_reader_only(self):
        direct = dialogues.problem(controlled())
        original = deepcopy(direct)
        answer = prompts.resolve(direct, "I mean Acorn.")
        self.assert_native(answer)
        self.assertEqual(answer[:-1], original[:-1])
        self.assertIn("CELL_A_123", answer[-3]["content"])
        self.assertIn("CELL_B_456", answer[-3]["content"])
        self.assertEqual(answer[-1], dialogues.turn("user", "I mean Acorn."))
        answer[-3]["content"] = "changed"
        self.assertEqual(direct, original)

    def test_temporal_distractors_remain_in_order(self):
        view = dict(history=[dialogues.turn("user", "Who chaired the board?")],
                    options=["2022", "2021"], year=True,
                    table=[("2021", "X1"), ("2020", "X2"), ("2023", "X3"), ("2022", "X4")])
        direct = dialogues.problem(view)
        generated = prompts.clarify(direct)
        self.assertTrue(generated[-3]["content"].endswith("\n2021\n2020\n2023\n2022"))
        self.assertEqual(generated[-1]["content"], "It was either 2022 or 2021.")
        self.assertNotIn("X1", json.dumps(generated))
        reply = "It was 2021."
        self.assertEqual(prompts.resolve(direct, reply)[-1]["content"], reply)

    def test_user_simulation_quotes_question_and_nli_uses_question(self):
        question = 'Do you mean "A" or "B"?'
        chat = prompts.simulate(closed(), question)
        self.assertEqual(len(chat), 2)
        self.assertTrue(chat[-1]["content"].endswith("Assistant " + json.dumps(question)))
        replies = ["A", "A", "B"]
        self.assertEqual(prompts.intent_inputs(question, replies), [question + "\n" + r for r in replies])

    def test_reject_bad_role_metadata_hidden_supplement_and_blank_text(self):
        direct = closed()
        natural = controlled()
        record = dialogues.problem(natural)
        broken_table = deepcopy(record)
        broken_table[-3]["content"] = broken_table[-3]["content"].replace(" | CELL_A", " : CELL_A")
        for bad in ([], direct[:-1], direct + [direct[-1]], [direct[0], direct[0]],
                    [direct[0], {**direct[1], "gold": True}], dialogues.neutral(direct),
                    dialogues.problem(natural, 0), dialogues.render(natural)["reply1"], broken_table):
            with self.assertRaises(ValueError):
                prompts.clarify(bad)
            with self.assertRaises(ValueError):
                prompts.resolve(bad, "One item.")
        for bad in ("", "  ", None, "A <|im_start|> assistant"):
            with self.assertRaises(ValueError):
                prompts.simulate(direct, bad)
            with self.assertRaises(ValueError):
                prompts.resolve(direct, bad)
        for bad in ("abc", [], ["ok"] * 10, ["one", ""]):
            with self.assertRaises(ValueError):
                prompts.group(direct, bad)

    @unittest.skipUnless((BUILD / "inputs.jsonl").exists() and
                         (BUILD / "comparisons.jsonl").exists(), "Frozen public inputs unavailable")
    def test_frozen_direct_chats(self):
        # Only prompt IDs and public messages. No labels or model outputs.
        with (BUILD / "comparisons.jsonl").open(encoding="utf8") as stream:
            requested = {json.loads(line)["direct"] for line in stream}
        seen, projected = set(), Counter()
        with (BUILD / "inputs.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["pid"] not in requested:
                    continue
                seen.add(item["pid"])
                chat = item["messages"]
                public = prompts.clarify(chat)
                self.assertTrue(all(prompts.TABLE not in t["content"] and
                                    dialogues.HIDDEN not in t["content"] for t in public))
                self.assertEqual(prompts.resolve(chat, "placeholder")[:-1], chat[:-1])
                projected[dialogues.digest(public)] += 1
        self.assertEqual(seen, requested)
        self.assertEqual(len(seen), 31530)
        self.assertEqual(len(projected), 6009)


class GroupAssignment(unittest.TestCase):
    def test_complete_digit_grammars_only(self):
        for text in ("1 2 1 2 1", "12121", "1,2,1,2,1", " [1, 2, 1, 2, 1]\n"):
            self.assertEqual(prompts.parse_groups(text), [1, 2, 1, 2, 1])
        self.assertEqual(prompts.parse_groups("1 2 3", 3), [1, 2, 3])
        for text in (None, "", "0 1 2 3 4", "-1 1 2 1 2", "1 1 1 1", "1 2 1 2 1 2",
                     "12126", "Answer 1 1 2 2 3", "11223.", "11,2,2,3", "1.0 1 2 2 3",
                     "11 22 3", "[[1,1,2,2,3]]", "1 1 2 2 3\nWhy", "①①②②③"):
            with self.subTest(text=text):
                self.assertIsNone(prompts.parse_groups(text))

    def test_repeat_consistency_numbered_inputs_and_no_reordering(self):
        chat = prompts.group(closed(), ITEMS)
        self.assertEqual(chat[-1]["content"].count('"Oak or Elm."'), 2)
        self.assertIn('4. "Oak or Elm."', chat[-1]["content"])
        self.assertEqual(prompts.checked_groups("12121", ITEMS), [1, 2, 1, 2, 1])
        self.assertIsNone(prompts.checked_groups("12131", ITEMS))
        self.assertIsNone(prompts.checked_groups("These are all one group", ITEMS))

    def test_deterministic_recovery(self):
        prefix = []
        # Synthetic constrained choices. Repeated item four must reuse group 2.
        for digits, choice in [("1", 1), ("12", 2), ("123", 1), ("2", 2), ("123", 3)]:
            chat, allowed = prompts.group_step(closed(), ITEMS, prefix)
            self.assertEqual(allowed, digits)
            self.assertIn(f"Assign only item {len(prefix)+1}.", chat[-1]["content"])
            self.assertIn(str(choice), allowed)
            prefix.append(choice)
        self.assertEqual(prefix, [1, 2, 1, 2, 3])
        for bad in ([2], [1, 3], [1, True], [1, 2, 1, 1], [1, 2, 1, 2, 3]):
            with self.assertRaises(ValueError):
                prompts.group_step(closed(), ITEMS, bad)

    def test_recovery_admits_all_partitions_of_five_distinct_items(self):
        # Bell(5) = 52. Restricting the next unused digit removes only
        # permutations of class names, never a valid semantic partition.
        items = ["North", "South", "West", "East", "Center"]
        prefixes = [()]
        for _ in items:
            next_round = []
            for prefix in prefixes:
                _, choices = prompts.group_step(closed(), items, prefix)
                next_round.extend(prefix + (int(digit),) for digit in choices)
            prefixes = next_round
        self.assertEqual(len(set(prefixes)), 52)
        for labels in prefixes:
            self.assertEqual(prompts.checked_groups("".join(map(str, labels)), items), list(labels))


if __name__ == "__main__":
    unittest.main()
