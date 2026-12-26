"""No network needed. The end-to-end checks also run if archives are cached."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "data"))
import catalogue as dataset
from catalogue_verify import verify
from catalogue_manifest import manifest


def candidate(index=0, shared="yes"):
    """A hand-built three-record fixture with no real user data."""
    other = "no" if shared == "yes" else "yes"
    names = ["Iris", "Daisy", "Oak"]
    return dict(source="sgd", source_split="dev", service="Hotels_3", domain="hotel",
                dialogue_id=f"fixture-{index}", source_file="dev/dialogues_001.json",
                source_turn=0, raw_turns=[f"Hotel in {index} please"], target="pets_welcome",
                params={"location": str(index)},
                venues=[dict(name=f"{key} {index}", id=f"{key}-{index}",
                             value=value, marks=(f"place:{index}-{key}",))
                        for key, value in zip(names, (shared, shared, other))])


class ConstructionTests(unittest.TestCase):
    def test_archive_exposure_manifest(self):
        cached = dataset._manifest()
        self.assertEqual(len(cached["excluded_dialogues"]), 144)
        self.assertEqual({k: len(v) for k, v in cached["prior_shown_ids"].items()},
                         {"hotel": 33, "restaurant": 110})
        if (BASE.parents[1] / "pipeline/pretoken-steering/reclarification/followup/experiment-results.zip").is_file():
            self.assertEqual(cached, manifest())

    def test_hide_the_correct_answer(self):
        sample = candidate()
        bad = sample["venues"] + [dict(name="Dog Hotel", value="yes"), dict(name="Unknown", value="?")]
        self.assertEqual(dataset._no_clues(["I need a hotel."], "pets_welcome", bad), sample["venues"])
        self.assertEqual(dataset._no_clues(["Traveling with a dog."], "pets_welcome", bad), [])
        self.assertFalse(dataset._safe_pair("expensive", "very expensive"))
        self.assertFalse(dataset._safe_pair("4", "4.3"))
        self.assertTrue(dataset._safe_pair("4.2", "4.3"))
        self.assertFalse(dataset._safe_pair("cheap", "cheapest"))
        self.assertTrue(dataset.DELEGATED.search("Can you choose for me?"))
        self.assertTrue(dataset.DELEGATED.search("What do you recommend?"))

    def test_no_obvious_venue_alias(self):
        aliases = dataset._similar_names({"restaurantoak", "newrestaurantoak", "unionhotel", "unionhotels", "else"})
        self.assertEqual(aliases["restaurantoak"], {"newrestaurantoak"})
        self.assertEqual(aliases["unionhotel"], {"unionhotels"})
        self.assertEqual(aliases["else"], set())

    def test_joint_boolean_balance(self):
        c1, c2 = candidate(1, "yes"), candidate(2, "no")
        audit = {"sgd_inventory": {}}
        self.assertEqual(dataset._select([c1], audit, "sgd"), [])
        dup = deepcopy(c1)
        dup["dialogue_id"] = "fixture-another"
        chosen = dataset._select([c1, c2, dup], audit, "sgd")
        rows = [r for assigned in chosen for r in dataset._rows(assigned)]
        self.assertEqual(len(rows), 4)
        self.assertEqual(dataset.validate(rows), 2)
        for side in [0, 1]:
            counts = Counter((r["same"], r["answers"][side][0]) for r in rows)
            self.assertEqual(len(counts), 4)
            self.assertEqual(set(counts.values()), {1})
        for assignment in chosen:
            left, right = dataset._rows(assignment)
            self.assertEqual(left["history"], right["history"])
            self.assertNotEqual(left["same"], right["same"])
            self.assertEqual(len(set(left["keys"]) & set(right["keys"])), 1)
            self.assertEqual(len(left["records"]), 2)
        tampered = deepcopy(rows)
        tampered[0]["answers"][0] = ["invalid"]
        with self.assertRaises(ValueError):
            dataset.validate(tampered)
        tampered = deepcopy(rows)
        tampered[0]["meta"]["prior_venue_exposure"] = True
        with self.assertRaises(ValueError):
            dataset.validate(tampered)

    def test_reject_shared_number(self):
        c1, c2 = candidate(1, "yes"), candidate(2, "no")
        for r in (c1, c2):
            r["venues"][0]["marks"] += ("phone:999",)
        self.assertEqual(dataset._select([c1, c2], {"sgd_inventory": {}}, "sgd"), [])

    def test_full_source_rebuild_when_cached(self):
        cache = BASE / "cache"
        if not all((cache / "catalogue" / (key + ".zip")).is_file() for key in dataset.SOURCES):
            self.skipTest("Run catalogue.py --cache research/chapter-5/cache to fetch pinned sources.")
        rows, summary = dataset.build_with_audit(cache)
        self.assertEqual(summary, json.loads((BASE / "data/catalogue-audit.json").read_bytes()))
        self.assertEqual(summary["validated_families"], 375)
        self.assertEqual(Counter((r["source"], r["split"]) for r in rows),
                         {("multiwoz", "diagnostic"): 72, ("sgd", "test"): 678})
        self.assertEqual(summary["sgd_inventory"]["shared_binary_answers"], {"yes": 123, "no": 123})
        self.assertEqual(verify(rows, cache), json.loads((BASE / "data/catalogue_verified.json").read_bytes()))

        # The earlier pipeline included attractions too. Check all three
        # catalogues against selected names, independently of candidate filters.
        with ZipFile(cache / "catalogue" / "multiwoz.zip") as archive:
            old = {dataset._token(entry["name"]) for domain in ("hotel", "restaurant", "attraction")
                   for entry in json.loads(archive.read(archive.namelist()[0] + f"db/{domain}_db.json"))}
        new = {dataset._token(name) for r in rows if r["source"] == "sgd" for name in r["keys"]}
        self.assertEqual(len(new), 1017)
        self.assertFalse(old & new)
        aliases = dataset._similar_names(old | new)
        self.assertFalse(any(aliases[key] & old for key in new))


if __name__ == "__main__":
    unittest.main()
