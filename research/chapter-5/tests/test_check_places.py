"""Test the independent name and time-zone verifier, including corrupted inputs."""
from pathlib import Path
import copy
import importlib.util
import json
import unittest


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "data" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit = module("check_places")
producer = module("gazetteer")


class CheckPlaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # No download in the tests. Producer sees the already verified snapshot.
        cls.source = audit.snapshot(CACHE)
        cls.rows = producer.build(CACHE)
        cls.opaque = [producer.opaque(c) for c in cls.rows if c["meta"]["structure"] == "square"]
        family = cls.opaque[0]["family"]
        cls.square = [c for c in cls.rows if c["family"] == family]
        cls.hidden = [c for c in cls.opaque if c["family"] == family]
        gids = {gid for r in cls.square for gid in r["meta"]["venue_ids"]}
        cls.source_subset = (cls.source[0], {key: cls.source[1][key] for key in gids})

    def test_all_inventory_and_opaque_labels(self):
        report = audit._verify(self.rows, self.opaque, self.source, require_all=True)
        self.assertEqual(report["families"], 970)
        self.assertEqual(report["pairs"], 2680)
        self.assertEqual(report["same"], report["different"])
        self.assertEqual(report["square_families"], 370)
        self.assertEqual(report["triad_families"], 600)
        self.assertEqual(report["unique_geoname_ids"], 3280)
        self.assertEqual(report["opaque_distinct_prompts"],
                         {"first": 740, "second": 740, "neither": 370, "both": 1480})
        self.assertEqual(report["bare_america_bidirectional_substring_matches"], 5358)
        self.assertEqual(len(report["spelling_equivalent_names"]), 4)
        self.assertEqual(report["alias_ambiguity_with_distinct_zone"], 9)
        self.assertEqual(report["state_modal_baseline"]["correct_labels"], 2561)
        path = ROOT / "data" / "places-check.json"
        if path.exists():
            self.assertEqual(report, json.loads(path.read_bytes()))

    def test_source_truth_independent_of_producer_answers(self):
        fake = copy.deepcopy(self.square)
        key = fake[0]["keys"][0]
        fake[0]["answers"][0] = ["America/Whatever"]
        for r in fake[0]["records"]:
            if r["key"] == key:
                r["value"] = "America/Whatever"
        with self.assertRaisesRegex(ValueError, "Incorrect time zone ID"):
            audit._verify(fake, self.hidden, self.source_subset)

    def test_id_key_and_label_mutations(self):
        for name, expected in (("id", "unique primary"), ("label", "Incorrect equality"),
                               ("key", "state record"), ("split", "leakage")):
            fake = copy.deepcopy(self.square)
            if name == "id":
                fake[0]["meta"]["venue_ids"].reverse()
            if name == "label":
                fake[0]["same"] = not fake[0]["same"]
            if name == "key":
                fake[0]["records"][0]["key"] = "Missing state"
            if name == "split":
                fake[0]["split"] = "diagnostic"
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, expected):
                audit._verify(fake, self.hidden, self.source_subset)

    def test_complete_crossings_and_anonymity(self):
        with self.assertRaisesRegex(ValueError, "crossing"):
            audit._verify(self.square, self.hidden[:-1], self.source_subset)
        fake = copy.deepcopy(self.hidden)
        fake[0]["history"] = [{"role": "user", "content": "I know the state."}]
        with self.assertRaisesRegex(ValueError, "nonopaque identity"):
            audit._verify(self.square, fake, self.source_subset)
        fake = copy.deepcopy(self.hidden)
        fake[0]["records"].reverse()
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            audit._verify(self.square, fake, self.source_subset)

    def test_prompt_text_has_no_extra_information(self):
        def render(row, mask):
            keys = row["keys"]
            fields = [row["question"]]
            for r in row["records"]:
                v = r["value"] if keys.index(r["key"]) in mask else "unavailable"
                fields.append(r["key"] + " | " + v)
            return "\n".join(fields)

        self.assertEqual(audit.check_rendered(self.opaque, render), 4 * 1480)
        with self.assertRaisesRegex(ValueError, "Hidden assignment changes"):
            audit.check_rendered(self.hidden, lambda row, mask: render(row, mask) + row["id"])
        with self.assertRaisesRegex(ValueError, "loses public information"):
            audit.check_rendered(self.hidden, lambda row, mask: row["question"])

    def test_external_corpus_collisions(self):
        duplicate = dict(self.square[0], id="new-id", family="new-family", question="new question")
        with self.assertRaisesRegex(ValueError, "Place key reused"):
            audit._verify(self.square, self.hidden, self.source_subset, other_cases=[duplicate])
        other = dict(duplicate, source="other", question=self.square[0]["question"])
        with self.assertRaisesRegex(ValueError, "Request repeated"):
            audit._verify(self.square, self.hidden, self.source_subset, other_cases=[other])


if __name__ == "__main__":
    unittest.main()
