"""Deterministic tests for the withheld-row deletion sensitivity. No real queue is selected."""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import zip_longest
from pathlib import Path
from unittest.mock import patch
import copy
import json
import re
import tempfile
import unittest


HERE = Path(__file__).resolve().parents[1]
BUILD = HERE / "build"
DERIVED = BUILD / "omission"
SPEC = spec_from_file_location("omission", HERE / "data/omission.py")
omission = module_from_spec(SPEC)
SPEC.loader.exec_module(omission)
HEADER = "\n\nReference records (entry | answer)\n"
MARKER = "[withheld]"


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return sha256(raw).hexdigest()


def lines(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def fixture(table, follow=False):
    turns = [
        ("system", "Use the records. Preserve the question."),
        ("user", "Let's discuss cafés. An earlier phrase says [withheld]."),
        ("assistant", "Where?"),
        ("user", "In town.\nKeep my punctuation! " + HEADER + table),
        ("assistant", "Which entry do you mean?"),
        ("user", "I mean either Listing A or Listing B."),
    ]
    if follow:
        turns.extend([("assistant", omission.FOLLOW), ("user", "I mean Listing B.")])
    return [dict(role=role, content=content) for role, content in turns]


class OmissionUnitTests(unittest.TestCase):
    def test_partial_order_and_prior_turns_preserved(self):
        for follow in (False, True):
            for shown in ("A", "B"):
                table = "\n".join(f"Listing {k} | " + ("café" if k == shown else MARKER) for k in ("B", "A"))
                src = fixture(table, follow)
                old = copy.deepcopy(src)
                changed = omission.omit(src)
                self.assertEqual(src, old)
                self.assertEqual(changed, fixture(f"Listing {shown} | café", follow))
                self.assertIn(MARKER, changed[1]["content"])
                self.assertEqual(omission.omit(changed), changed)

    def test_whole_table_removed_and_four_row_distractors_dropped(self):
        hidden = fixture("\n".join(f"{year} | {MARKER}" for year in (2004, 2011, 2002, 2008)))
        shown = copy.deepcopy(hidden)
        shown[3]["content"] = shown[3]["content"].replace("2011 | [withheld]", "2011 | Apple")
        self.assertEqual(omission.omit(shown), fixture("2011 | Apple"))
        self.assertEqual(omission.omit(hidden)[3]["content"], "In town.\nKeep my punctuation! ")
        self.assertEqual(omission.omit(hidden)[4:], hidden[4:])

    def test_unchanged_full_and_closed_and_malformed_tables(self):
        for chat in (fixture("A | London\nB | Paris"), [dict(role="user", content="What is it?")]):
            self.assertEqual(omission.omit(chat), chat)
        for table in ("A | London\nA | Paris", "C | [withheld] appendix", "bad line", "extra | | value | more",
                      "A | London\n", " | empty", "A | test" + HEADER + "B | test"):
            with self.assertRaises(ValueError):
                omission.omit(fixture(table))
        chat = fixture("A | [withheld]")
        chat[3]["role"] = "assistant"
        with self.assertRaises(ValueError):
            omission.omit(chat)

    def test_negative_balance_and_binding_checks(self):
        group = ("test", "hidden", "square", "pid")
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            omission._validate_balance({group: [(True, ("same",))]})
        with self.assertRaisesRegex(ValueError, "arm"):
            omission._validate_balance({group: [(True, ("1",)), (False, ("2",))]})
        case = ("family", "test", None, ("A", "B"), False, [["a"], ["b"]])
        tables = dict(both=(("A", "a"), ("B", "b")), left=(("A", "a"), ("B", "b")),
                      right=(("A", MARKER), ("B", "b")), hidden=(("A", MARKER), ("B", MARKER)))
        with self.assertRaisesRegex(ValueError, "Incorrect source masking"):
            omission._case_check({"c": (case, tables)})

    def test_family_queue_selector_uses_only_ids_and_scope(self):
        # Fixtures supply no gold fields. Changing order or adding bogus outcomes
        # cannot affect the selected families.
        rows = [dict(trial=f"{i}-{section}-{e}", family=f"f{i}", section=section, evidence=e)
                for i in range(7) for section in ("sgd_named", "sgd_opaque")
                for e in ("both", "left", "right", "hidden")]
        rows.append(dict(trial="square", family="f9", section="place_square_opaque", evidence="hidden"))
        sel = omission._select(rows, view="paired_triples", n_families=2)
        altered = [dict(r, same=i % 2, answer="different") for i, r in enumerate(reversed(rows))]
        self.assertEqual(sel, omission._select(altered, view="paired_triples", n_families=2))
        self.assertEqual(sorted(Counter(sel.values()).values()), [6, 6])
        self.assertEqual(len(omission._select(rows, view="named_triple", families=["f0"])), 3)
        self.assertEqual(omission._select(rows, view="anonymous", families=["f9"]), {"square": "f9"})
        self.assertEqual(omission._select(rows, trials=["0-sgd_named-both"]), {"0-sgd_named-both": "f0"})
        for kwargs in ({}, {"trials": ["missing"]}, {"n_families": 8, "view": "named_triple"},
                       {"families": ["f9"], "view": "named_triple"}, {"families": [], "trials": []}):
            with self.assertRaises(ValueError):
                omission._select(rows, **kwargs)

    def test_schedule_deduplicates_across_arms(self):
        link = dict(trial="x", direct="abc", single0="def", single1="ghi",
                    reply0="jkl", reply1="abc", both_named="jkl", reminder="def")
        self.assertEqual(omission._schedule({"x": "family"}, [link], True),
                         {"abc": "direct", "def": "single", "ghi": "single", "jkl": "greedy"})
        self.assertEqual(len(omission._schedule({"x": "family"}, [link], False)), 3)
        with self.assertRaises(ValueError):
            omission._queue_path(Path("."), "../outside")


@unittest.skipUnless((DERIVED / "manifest.json").is_file(), "Build the paired omission files first")
class OmissionFileTests(unittest.TestCase):
    def test_source_derivative_and_census(self):
        report = omission.verify(DERIVED)
        self.assertEqual(report["parent_signature"], omission.PRIMARY)
        self.assertEqual(report["sha256"]["gold.jsonl"], omission.SOURCE["gold.jsonl"])
        for name, sha in omission.SOURCE.items():
            self.assertEqual(omission._hash(BUILD / name), sha)
        original = json.loads((BUILD / "manifest.json").read_bytes())
        for k in ("direct_by_source_view", "balanced_identical_prompt_groups", "unique_decisions", "trials"):
            self.assertEqual(report[k], original[k])
        self.assertEqual(report["unique_inputs"], 212553)
        self.assertEqual(report["changed_trials"], 31692)
        self.assertEqual(report["unchanged_trials"], 10880)
        self.assertEqual(report["input_edits"]["merged_pids"], 4902)
        self.assertEqual(sum(report["balanced_identical_prompt_groups"].values()), 8442)
        overlap = report["answer_word_overlap_by_section"].values()
        self.assertEqual(sum(r.get("hidden_alias_also_shown_as_a_value", 0) for r in overlap), 10564)
        self.assertEqual(sum(r.get("incidental_direct", 0) for r in overlap), 40)
        self.assertEqual(sum(r.get("incidental_any_arm", 0) for r in overlap), 46)

    def test_independent_all_trials_and_exact_byte_edit(self):
        owners, mapping, mask_by_pid, matches = {}, {}, {}, defaultdict(list)
        records = zip_longest(lines(BUILD / "gold.jsonl"), lines(BUILD / "comparisons.jsonl"),
                              lines(DERIVED / "comparisons.jsonl"))
        for key, old, edited in records:
            self.assertEqual(key["trial"], old["trial"])
            self.assertEqual(key["trial"], edited["trial"])
            self.assertEqual(set(edited), set(old))
            evidence = key["evidence"]
            for arm in omission.ARMS:
                src, dst = old[arm], edited[arm]
                self.assertEqual(mapping.setdefault(src, dst), dst)
                self.assertEqual(owners.setdefault(dst, key["family"]), key["family"])
                self.assertEqual(src == dst, evidence in ("closed", "both"))
                mask_by_pid[src] = evidence
            if key["exact_match_pair"]:
                name = (key["section"], evidence, key["exact_match_pair"], edited["direct"])
                matches[name].append((key["same"], tuple(edited[a] for a in omission.ARMS)))
        self.assertEqual(len(matches), 8442)
        for group in matches.values():
            self.assertEqual(sum(1 if same else -1 for same, _ in group), 0)
            self.assertEqual(len(set(pids for _, pids in group)), 1)
        self.assertEqual(len(set(owners.values())), 1911)
        self.assertEqual(len(mapping), 217455)
        self.assertEqual(len(owners), 212553)

        for item in lines(BUILD / "inputs.jsonl"):
            # Independent reconstruction using literal line endings only. Equality
            # of the complete message digest includes every role and content byte.
            pid, chat = item["pid"], item["messages"]
            condition = mask_by_pid[pid]
            if condition in ("left", "right", "hidden"):
                target, = [turn for turn in chat if HEADER in turn["content"]]
                before, sep, rows = target["content"].partition(HEADER)
                kept = [line for line in rows.splitlines() if not line.endswith(" | [withheld]")]
                self.assertEqual(len(kept), int(condition != "hidden"))
                target["content"] = before + (sep + kept[0] if kept else "")
            self.assertEqual(digest(chat), mapping.pop(pid))
        self.assertFalse(mapping)
        for item in lines(DERIVED / "inputs.jsonl"):
            self.assertEqual(set(item), {"messages", "pid"})
            self.assertEqual(item["pid"], digest(item["messages"]))
            self.assertTrue(all(MARKER not in turn["content"] for turn in item["messages"]))
            owners.pop(item["pid"])
        self.assertFalse(owners)

    def test_visible_value_token_overlap_is_flagged(self):
        direct = {row["trial"]: row["direct"] for row in lines(DERIVED / "comparisons.jsonl")}
        requested = set(direct.values())
        visible = {}
        for row in lines(DERIVED / "inputs.jsonl"):
            if row["pid"] in requested:
                block = next((m["content"] for m in row["messages"] if HEADER in m["content"]), "")
                if block:
                    visible[row["pid"]] = block.partition(HEADER)[-1].split(" | ")[-1]
        overlaps = Counter()
        for k in lines(DERIVED / "gold.jsonl"):
            if k["evidence"] in ("left", "right"):
                value = visible[direct[k["trial"]]]
                hidden = k["answers"][int(k["evidence"] == "left")]
                if any(a.casefold() != value.casefold() and
                       re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", value, re.I) for a in hidden):
                    overlaps[k["section"]] += 1
        self.assertEqual(overlaps, {"temporal_flagged": 8})

    def test_synthetic_queue_roundtrip_and_private_boundary(self):
        # Temporary synthetic fixture only. No study queue is built.
        with tempfile.TemporaryDirectory(dir=DERIVED) as tmp:
            folder = Path(tmp)
            chat = [{"role": "user", "content": "Simple fixture"}]
            pid = digest(chat)
            key = dict(trial="trial", family="f", section="sgd_named", evidence="left")
            links = dict(trial="trial", **{a: pid for a in omission.ARMS})
            files = {"inputs.jsonl": dict(pid=pid, messages=chat), "gold.jsonl": key,
                     "comparisons.jsonl": links}
            for name, value in files.items():
                (folder / name).write_bytes(json.dumps(value).encode() + b"\n")
            report = dict(parent_signature=omission.PRIMARY, sha256={n: omission._hash(folder / n) for n in files})
            report["signature"] = digest(report)
            (folder / "manifest.json").write_bytes(json.dumps(report).encode())
            with patch.object(omission, "LOCK", report["signature"]):
                info = omission.build_queue(folder, "fixture", trials=["trial"])
                (folder / "gold.jsonl").write_bytes(b"keys unavailable")
                jobs, loaded = omission.requests(folder, "fixture")
                self.assertEqual(info, loaded)
                self.assertEqual(jobs, [dict(pid=pid, messages=chat, level="direct")])
                (folder / "queues/fixture/jobs.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "schedule"):
                    omission.requests(folder, "fixture")


if __name__ == "__main__":
    unittest.main()
