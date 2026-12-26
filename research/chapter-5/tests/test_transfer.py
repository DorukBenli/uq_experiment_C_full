"""Offline transfer checks. For the full build run data/transfer.py once first."""
from pathlib import Path
from unittest.mock import patch
import importlib.util
import json
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
CACHE = PROJECT / "cache"
PARQUET = CACHE / "transfer" / "ambigqa-train.parquet"
SPEC = importlib.util.spec_from_file_location("transfer", DATA / "transfer.py")
t = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(t)


def source():
    return dict(id="Test", question="Who voiced the hero?", nq_doc_title="A story",
                annotations=dict(
                    type=["multipleQAs", "multipleQAs"],
                    qaPairs=[dict(question=["Who voiced the hero in 2001?",
                                            "Who voiced the hero in 2002?",
                                            "Who voiced the hero in 2003?"],
                                  answer=[["Ava", " AVA "], ["Ａｖａ"], ["Beth"]]),
                             dict(question=["Who voiced the hero in the video game?"],
                                  answer=[["Ava"]])]))


def sidecar(name):
    return json.loads((DATA / f"transfer_{name}.json").read_bytes())


class TransferRules(unittest.TestCase):
    def test_source_pairs_are_computed_within_annotations(self):
        pairs = dict(t.pair_candidates(source()))
        self.assertEqual(pairs, {(0, 0, 1): "identical", (0, 0, 2): "disjoint",
                                 (0, 1, 2): "disjoint"})
        self.assertEqual(t.unique_aliases(["  Ava ", "Ａｖａ", "", "A. Jones"]), ["Ava", "A. Jones"])

    def test_partial_intersection_never_becomes_a_test_pair(self):
        row = source()
        row["annotations"]["qaPairs"][0]["answer"][1].append("A. Jones")
        pairs = dict(t.pair_candidates(row))
        self.assertEqual(pairs[0, 0, 1], "shared")
        self.assertEqual(len(list(t.eligible_pairs(row, pairs))), 2)

    def test_direct_answer_on_either_side_excludes_pair(self):
        row = source()
        row["question"] = "Who voiced the hero alongside BETH?"
        choices = list(t.eligible_pairs(row, dict(t.pair_candidates(row))))
        self.assertEqual([x["pair"] for _, x in choices], [[0, 0, 1]])

    def test_previously_seen_text_or_id_is_excluded(self):
        for prior in [({"Test"}, set()), (set(), {"who voiced the hero?"})]:
            counts, remaining = t.inventory([source()], prior)
            self.assertFalse(remaining)
            self.assertEqual(counts["previous_id_or_text"], 1)

    def test_transitive_family_and_variant_links(self):
        families = t.Families()
        families.add("z", "Who wrote the first draft of Gizmo?", "Gizmo (film)")
        families.add("b", "Where was the story set?", "Gizmo (novel)", ["Where was Gizmo set?"])
        families.add("a", "Where was Gizmo set", "Setting")
        families.add("c", "Unrelated question", "Unrelated article")
        self.assertEqual(families.root("z"), families.root("a"))
        self.assertNotEqual(families.root("a"), families.root("c"))

    def test_alias_cross_credit(self):
        self.assertTrue(t.cross_credit(["Jane Smith"], ["Smith"]))
        self.assertTrue(t.cross_credit(["August 3 1998"], ["August 4, 1998"]))
        self.assertFalse(t.cross_credit(["Jane Smith"], ["John Smith"]))

    def test_swapping_preserves_gold_alignment(self):
        row = source()
        _, item = next(t.eligible_pairs(row, {(0, 0, 2): "disjoint"}))
        item["family"] = "test"
        with patch.object(t, "order", return_value="1"):
            case = t.as_case(item)
        self.assertEqual(case["meta"]["qa_indices"], [2, 0])
        self.assertEqual(case["answers"], [["Beth"], ["Ava"]])
        self.assertEqual(case["intents"], list(reversed(item["intents"])))

    def test_sampling_does_not_depend_on_file_iteration(self):
        eligible = {str(i): (source(), {(0, 0, 1): "identical"}) for i in range(200)}
        a = t.audit_sample(eligible)
        b = t.audit_sample(dict(reversed(list(eligible.items()))))
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])
        self.assertEqual(len({r["id"] for r in a}), 100)

    def test_no_silent_review_realignment(self):
        rows = [{"id": "123"}, {"id": "124"}]
        frozen = dict(sha256=t.digest(json.dumps(rows, ensure_ascii=False, indent=2)),
                      first="GU", second="GI")
        self.assertEqual(t.verify_review(rows, frozen)["both_eligible"], 1)
        with self.assertRaises(ValueError):
            t.verify_review(rows[::-1], frozen)
        with self.assertRaises(ValueError):
            t.verify_review(rows, dict(frozen, second="G"))
        with self.assertRaises(ValueError):
            t.verify_review(rows, dict(frozen, first="G?"))

    def test_hash_failure_rejects_cache_and_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                t.download(path, "invalid:never-open", "0" * 64)
            with patch.object(t, "LOCK", path), self.assertRaisesRegex(ValueError, "revision"):
                t.read_lock()


@unittest.skipUnless(PARQUET.is_file(), "Run data/transfer.py to fetch pinned AmbigQA first")
class TransferBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(t, "urlopen", side_effect=AssertionError("No network in tests")):
            cls.sample, cls.same, cls.diff, cls.counts = t.candidate_pool(CACHE)
            cls.pools = t.review_pools(cls.sample, cls.same, cls.diff)
            cls.history = t.temporal_source(CACHE)
            cls.lock = t.read_lock()
            cls.rows, cls.review = t.screen(cls.pools, cls.lock, cls.history)
            cls.audit = json.loads((DATA / "transfer-audit.json").read_bytes())

    def test_historical_inventory_and_counts(self):
        self.assertEqual(self.counts["inventory"], self.audit["inventory"])
        self.assertEqual(self.counts["selection"], self.audit["selection"])
        self.assertEqual(len(self.history), 4721)
        self.assertEqual(len(t.prior_465(self.history)[0]), 465)
        self.assertEqual(self.counts["inventory"]["previous_id_or_text"], 45)
        self.assertEqual(self.counts["inventory"]["identical_alias_sets_after_exclusion"], 420)
        self.assertEqual(self.counts["inventory"]["disjoint_after_exclusion"], 4559)
        self.assertEqual((len(self.sample), len(self.same), len(self.diff)), (100, 215, 2778))

    def test_review_decisions_match_both_independent_logs(self):
        first = sidecar("screen")["ratings"]
        second = sidecar("pairs_coordinator")
        self.assertEqual(len(first), 915)
        self.assertEqual(self.review, self.audit["blind_review"])
        self.assertEqual(self.review["review100"]["both_eligible"], 63)
        self.assertEqual(self.review["combined_test_candidates"]["both_eligible"], 408)
        for name, group in self.pools.items():
            if name == "review100":
                a = sidecar("ratings")["ratings"]
                b = sidecar("coordinator")["ratings"]
            else:
                a = [r for r in first if r["pool"] == name]
                b = second[name]
            for lo, hi, case in zip(a, b, group, strict=True):
                self.assertEqual((lo["id"], lo.get("pair")), (case["id"], case.get("pair")))
                self.assertEqual((hi["id"], hi.get("pair")), (case["id"], case.get("pair")))
            self.assertEqual("".join(x["code"] for x in a), self.lock["ratings"][name]["first"])
            self.assertEqual("".join(x.get("code", x.get("decision")) for x in b),
                             self.lock["ratings"][name]["second"])

    def test_disjoint_families_and_records(self):
        blocked = set(self.history) | {x["id"] for x in self.sample}
        blocked.update(x[0] for x in self.lock["links"])
        self.assertFalse(blocked & {r["meta"]["source_id"] for r in self.rows})
        self.assertEqual(len({r["family"] for r in self.rows}), len(self.rows))
        self.assertEqual(len({t.words(q) for r in self.rows for q in r["intents"]}), 632)
        for row in self.rows:
            self.assertEqual((row["source"], row["split"]), ("ambigqa", "test"))
            self.assertEqual((row["keys"], row["records"]), ([], []))
            self.assertFalse(row["meta"]["user_reply"])
            self.assertTrue(all("|" not in q for q in row["intents"]))
            answers = row["answers"]
            for group in answers:
                self.assertEqual(len(set(map(t.norm, group))), len(group))
            self.assertEqual(row["same"], t.cross_credit(*answers))
            for q in [row["question"], *row["intents"]]:
                for group in answers:
                    self.assertFalse(any(t.contains(t.words(q), t.words(a)) for a in group))

    def test_repeat_entity_coverage(self):
        kept = {r["meta"]["source_id"] for r in self.rows}
        groups = self.lock["within_test_entities"]
        self.assertEqual(sum(len(members) - 1 for _, members in groups), 12)
        for label, members in groups:
            self.assertEqual(len(kept.intersection(members)), 1, label)

    def test_result_fingerprint(self):
        self.assertEqual(len(self.rows), 316)
        self.assertEqual(sum(r["same"] for r in self.rows), 82)
        self.assertEqual(t.digest(t.canonical(self.rows)), self.audit["result_sha256"])


if __name__ == "__main__":
    unittest.main()
