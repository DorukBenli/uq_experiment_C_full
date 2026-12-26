"""Integrity checks for the Chapter 5 temporal dataset. Run without network.

For a new clone first run python -B research/chapter-5/data/temporal.py --download.
Then run python -B -m unittest discover -s research/chapter-5/tests -p test_temporal.py.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import copy
import importlib.util
import io
import json
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
OLD = ROOT / "pipeline/pretoken-steering/reclarification/followup_situated"
LATER = ROOT / "research/ask-again-uncertainty/holdout/data"
CACHE = PROJECT / "cache"
SPEC = importlib.util.spec_from_file_location("temporal", PROJECT / "data/temporal.py")
temporal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(temporal)


def read(path):
    return json.loads(path.read_bytes())


class Temporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.coverage, cls.stats = temporal._rebuild(CACHE)
        cls.expanded = cls.base + temporal.complements(cls.base)
        cls.first = cls.base[::4]
        cls.by_id = {c["meta"]["source_id"]: c for c in cls.first}
        cls.by_pair = defaultdict(list)
        for c in cls.expanded:
            cls.by_pair[c["meta"]["pair_id"]].append(c)

    def test_counts_are_question_not_prompt_counts(self):
        total = sum(map(Counter, self.coverage.values()), Counter())
        self.assertEqual(total["official_ids"], 4721)
        self.assertEqual(total["official_rows"], 12227)
        self.assertEqual(total["two_or_more_sampled_years"], 1269)
        self.assertEqual(total["two_or_more_univocal_years"], 1199)
        self.assertEqual(total["admits_both_pairs"], 601)
        self.assertEqual(601, 465 + total["content_exclusion"] + total["lacks_second_example_of_one_value"])
        self.assertEqual(total["balanced_four_years"], 465)
        self.assertEqual(total["additional_alias_set_candidates_unverified"], 24)
        self.assertEqual(len(self.by_id), 465)
        self.assertEqual(len(self.base), 1860)
        self.assertEqual(len(self.by_pair), 930)
        self.assertEqual(Counter(r["meta"]["cohort"] for r in self.first),
                         {"original_63": 63, "later_402": 402})
        self.assertEqual(set(read(OLD / "manifest.json")["candidate_review_exclusions"]),
                         set(temporal.EXCLUDED))
        self.assertTrue(set(self.by_id).isdisjoint(temporal.EXCLUDED))
        self.assertEqual({r["split"] for r in self.expanded}, {"development"})

    def test_replay_every_archived_row_order_and_gold(self):
        for folder, cohort in ((OLD, "original_63"), (LATER, "later_402")):
            for file, binding in (("situated", "source"), ("situated_counterfactual", "swap")):
                rows = [r for r in self.base if r["meta"]["cohort"] == cohort and
                        r["meta"]["binding"] == binding]
                path = folder / (file + ".json")
                if not path.exists() and folder == LATER:
                    # The 402 exports are local in this repository. The pinned
                    # projections in temporal._verify still cover every row.
                    continue
                reference = read(path)
                self.assertEqual(len(reference), len(rows))
                for c, ref in zip(rows, reference):
                    meta = c["meta"]
                    self.assertEqual(meta["source_id"], ref["source_id"])
                    self.assertEqual(meta["chronological_anchor"], str(ref["chronological_anchor"]))
                    self.assertEqual(meta["source_split"], ref["source_split"])
                    self.assertEqual(c["question"], ref["source_question"])
                    self.assertEqual(c["keys"], list(map(str, ref["candidate_years"])))
                    self.assertEqual(c["intents"], c["keys"])
                    self.assertEqual(c["same"], not ref["different"])
                    self.assertEqual(c["answers"], [[a] for a in ref["answers"]])
                    displayed = ref["messages"][1]["content"].splitlines()
                    self.assertEqual(displayed[1:-1], [r["key"] + " | " + r["value"] for r in c["records"]])
                    self.assertEqual(displayed[-1], c["question"])

    def test_official_data_independent_year_check(self):
        values = defaultdict(set)
        raw = dict(temporal._sources(CACHE))
        for split, rows in raw.items():
            for r in rows:
                if r["date_type"] == "sampled_year":
                    values[(split, str(r["id"]), r["date"])].update(
                        temporal.norm(v) for v in r["answer"] if v.strip())
        checked = set()
        for c in self.first:
            self.assertFalse(c["meta"]["artificial"])
            for r in c["records"]:
                key = (c["meta"]["source_split"], c["meta"]["source_id"], r["key"])
                self.assertEqual(values[key], {temporal.norm(r["value"])})
                checked.add(key)
        self.assertEqual(len(checked), 465 * 4)

    def test_counterfactual_label_and_visibility_balance(self):
        self.assertEqual(len(self.expanded), len({c["id"] for c in self.expanded}))
        report = temporal.validate_design(self.expanded)
        self.assertEqual(report["date_rule_correct"],
                         {"source": 930, "swap": 0, "complement_source": 930, "complement_swap": 0})
        self.assertEqual(report["balanced_prompt_groups"], {"left": 1860, "right": 1860, "hidden": 930})
        for rows in self.by_pair.values():
            self.assertEqual(len({r["family"] for r in rows}), 1)
            first, swapped = rows[:2]
            self.assertNotEqual(first["same"], swapped["same"])
            self.assertEqual(sum(a["value"] != b["value"]
                                 for a, b in zip(first["records"], swapped["records"])), 2)
            self.assertEqual(sum(r["meta"]["artificial"] for r in rows), 3)
            self.assertEqual(len({tuple(rec["key"] for rec in r["records"]) for r in rows}), 1)
            for side in (0, 1):
                by_visible_value = defaultdict(Counter)
                for r in rows:
                    by_visible_value[r["answers"][side][0]][r["answers"][1 - side][0]] += 1
                self.assertEqual(len(by_visible_value), 2)
                for counts in by_visible_value.values():
                    self.assertEqual(sorted(counts.values()), [1, 1])

    def test_no_shared_mutable_lists_and_no_unchecked_label(self):
        rows = copy.deepcopy(next(iter(self.by_pair.values())))
        rows[0]["keys"].reverse()
        self.assertNotEqual(rows[0]["keys"], rows[1]["keys"])
        self.assertNotEqual(rows[0]["keys"], rows[2]["keys"])
        with self.assertRaisesRegex(ValueError, "years"):
            temporal.validate_design(rows)
        rows[0]["keys"].reverse()
        rows[0]["same"] = not rows[0]["same"]
        with self.assertRaisesRegex(ValueError, "agreement"):
            temporal.validate_design(rows)
        with self.assertRaisesRegex(ValueError, "four bindings"):
            temporal.validate_design(rows[1:])
        with self.assertRaisesRegex(ValueError, "base temporal"):
            temporal.complements(rows)

    def test_all_existing_near_duplicate_families_are_nested(self):
        earlier = read(LATER / "sensitivity_clusters.json")
        fam = {qid: r["family"] for qid, r in self.by_id.items()}
        self.assertEqual(len(earlier["cluster_by_source_id"]), 368)
        for source, representative in earlier["cluster_by_source_id"].items():
            self.assertEqual(fam[source], fam[representative])
        for row in read(LATER / "near_duplicate_audit.json")["flagged"]:
            if row["matched_id"] in fam:
                self.assertEqual(fam[row["source_id"]], fam[row["matched_id"]])
        self.assertEqual(len(set(fam.values())), 254)
        self.assertEqual(self.stats["largest_component"], 58)
        for c in self.expanded:
            self.assertEqual(fam[c["meta"]["source_id"]], c["family"])
        # Different wordings and answer formats for the same topic.
        for a, b in ((56, 75), (57, 113), (138, 444), (449, 190), (238, 33)):
            self.assertEqual(self.first[a]["family"], self.first[b]["family"])

    def test_blind_review_and_matching_warnings_are_separate(self):
        rows = temporal.review_rows(self.base)
        index_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        self.assertEqual(sha256(index_bytes).hexdigest(),
                         "570fa3d44456f7ea761ebd8010beecd98689257fc9650f82ec30883445719551")
        self.assertEqual(set(rows[0]), {"i", "source_id", "question", "values", "records"})
        self.assertEqual(sum(r["meta"]["primary_eligible"] for r in self.first), 440)
        self.assertFalse(self.first[182]["meta"]["primary_eligible"])
        self.assertIn("gold_substring_overlap", self.first[140]["meta"]["review_flags"])
        self.assertTrue(self.first[140]["meta"]["primary_eligible"])

    def test_explicit_download_with_checked_local_bytes(self):
        source = CACHE / "temporal"
        if not (source / "temp.train.jsonl").exists():
            source = LATER / "source"

        def pinned_bytes(url, timeout):
            name = url.rsplit("/", 1)[-1]
            self.assertEqual(url, temporal.RAW + "/" + name)
            return io.BytesIO((source / name).read_bytes())

        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            with patch.object(temporal.urllib.request, "urlopen", side_effect=pinned_bytes) as fetch:
                target = temporal.download(tmp)
                temporal.download(tmp)
                self.assertEqual(fetch.call_count, 3)
            with patch.object(temporal.urllib.request, "urlopen", side_effect=AssertionError):
                self.assertEqual(temporal.build(tmp), self.base)
            bad = target / "temp.dev.jsonl"
            bad.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                temporal.build(tmp)


if __name__ == "__main__":
    unittest.main()
