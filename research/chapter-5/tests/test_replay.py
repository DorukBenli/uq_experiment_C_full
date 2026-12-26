"""Run offline after replay.py --download. Private archive checks skip on a fresh clone."""
import copy
import csv
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("replay", PROJECT / "data/replay.py")
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)
EXPECTED = json.loads((PROJECT / "data/replay-audit.json").read_bytes())
CACHE = PROJECT / "cache"
PUBLIC = next((folder for folder in (CACHE / "replay", replay.LOCAL, replay.OLD_CACHE)
               if all((folder / name).is_file() for name in replay.FILES)), None)
RESULTS = replay.CONTINUATION / "experiments/results"
HISTORICAL = all(any((folder / f"{m}.jsonl").is_file() for folder in
                     (CACHE / "replay", replay.LOCAL, RESULTS)) or
                 (replay.OLD_CACHE / f"ask-again-clariq-{m}-20261211.zip").is_file() for m in replay.MODELS)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows_digest(rows):
    return digest("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())


def tsv(name):
    with (PUBLIC / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class SyntheticTrainingTests(unittest.TestCase):
    @unittest.skipUnless((replay.ROOT / replay.TABLE_PATH / replay.TABLES).is_file() or
                        (CACHE / "replay" / replay.TABLES).is_file(), "Public synthetic ZIP unavailable")
    def test_public_probe_controls_are_aligned_and_disjoint_from_training(self):
        left, left_scores = replay.probe_controls("llama")
        right, right_scores = replay.probe_controls("qwen")
        self.assertEqual(left, right)
        self.assertEqual(len(left), 640)
        unique = {rows_digest(messages) for messages in left}
        self.assertEqual(len(unique), 620)
        train = {rows_digest(r["messages"]) for tag in replay.CALIBRATION for r in replay.calibration(tag)}
        self.assertTrue(train.isdisjoint(unique))
        self.assertEqual(len(left_scores), len(right_scores))
        self.assertNotEqual(left_scores, right_scores)
        self.assertTrue(all(set(r) == {"original_mid", "retrained_mid"} for r in left_scores + right_scores))
        for model, values in (("llama", left_scores), ("qwen", right_scores)):
            self.assertEqual(rows_digest(values), EXPECTED["synthetic_controls"]["margins_sha256"][model])

    def test_all_synthetic_labels_reconstructed_from_visible_turns(self):
        for name, n in (("original_mid", 48), ("retrained_mid", 192)):
            rows = replay.calibration(name)
            self.assertEqual(len(rows), n)
            self.assertEqual(rows_digest(rows), EXPECTED["synthetic_calibration"][name]["sha256"])
            self.assertEqual(Counter(r["different"] for r in rows), {0: n//2, 1: n//2})
            for r in rows:
                self.assertEqual(set(r), {"messages", "different"})
                self.assertEqual([t["role"] for t in r["messages"]], ["system", "user", "assistant", "user"])
                _, user, first, reply = [t["content"] for t in r["messages"]]
                lines = user.splitlines()
                target = lines[-1].split()[3]
                field = first.split()[1].removesuffix("?")
                table = [dict(kv.split("=") for kv in row.split(", ")) for row in lines[1:-1]]
                candidates = [row[target] for row in table if row[field] == reply.removesuffix(".")]
                self.assertEqual(len(candidates), 2)
                self.assertEqual(int(candidates[0] != candidates[1]), r["different"])
                if name == "original_mid":
                    self.assertEqual(sorted(Counter(row[target] for row in table).values()), [1, 3])
                else:
                    self.assertIn(sorted(Counter(row[target] for row in table).values()), ([4, 4], [2, 3, 3]))
        with self.assertRaises(ValueError):
            replay.calibration("wrong")

    def test_predecessor_sources_and_cached_calibration_when_present(self):
        root = replay.ROOT / "pipeline/pretoken-steering/reclarification"
        sources = {
            root / "run.py": "b9ee3ac1300a4ae493a0fb02fe5c24eedb8910d8af9469348346e190d28d3f6e",
            root / "replicate.py": "c1a299f20deda5287cc2e8dfcc16df4332a567439f6c5da60a3bdc7d5040186d",
            root / "swap.py": "c1765fa2960043cf198e2eba04cdd7db846a90b5f19086a10a34779f62cabab6",
            root / "followup/worlds.py": "886e2cd7ecbf66e3a5814922ffc944959ae58c3e61c7b2005abb14f92675a581",
            root / "followup/evaluate.py": "c1d6af1b789670cd6d8055454212ea4f8d41fd3e956466b9ba158d6a56385e8d",
            replay.CONTINUATION / "code/model_inference.py": replay.INFERENCE,
            replay.CONTINUATION / "code/prepare.py": "af2d457a2f4dad1a19569d6277d056273bfa6829589e3f28e5c75d2796c54caf",
            replay.CONTINUATION / "code/analyze_policy.py": "5dae7e75afe6c955f1d386fbe2414d46d0009b4ae8380e2c4d30dbee8538a188",
        }
        for path, sha in sources.items():
            if path.is_file():
                self.assertEqual(digest(path.read_bytes().replace(b"\r\n", b"\n")), sha, str(path))
        cal = replay.OLD_CACHE / "calibration.jsonl"
        if cal.is_file():
            self.assertEqual(digest(cal.read_bytes()), rows_digest(replay.calibration("retrained_mid")))


@unittest.skipUnless(PUBLIC, "Run data/replay.py --download for ClariQ checks")
class ReplayInputTests(unittest.TestCase):
    def test_inputs_match_aggregate_and_all_archived_records(self):
        with patch.object(replay, "urlopen", side_effect=AssertionError("Unexpected network")):
            public = {k: v for k, v in EXPECTED.items() if k not in ("archived_only", "synthetic_controls")}
            self.assertEqual(replay.audit(CACHE), public)
            full, _ = replay._records(CACHE)
        self.assertEqual(rows_digest(full), replay.RECORDS)
        for directory in (replay.ROOT / "research/oracle-gap/data", replay.LOCAL, replay.OLD_CACHE):
            path = directory / "records.jsonl"
            if path.is_file():
                self.assertEqual(digest(path.read_bytes()), rows_digest(full))

    def test_independent_source_and_goal_join(self):
        menus = defaultdict(dict)
        for r in tsv(replay.FACETS):
            menus[r["topic_id"]][r["facet_id"]] = r["facet_desc"].strip()
        keys = ("initial_request", "question1", "answer1", "question2", "answer2")
        expected = {}
        for row in tsv(replay.DIALOGUES):
            k = (row["topic_id"], row["facet_id"]) + tuple(row[f].strip() for f in keys)
            if len(menus[k[0]]) > 1 and all(k):
                expected.setdefault(k, "clariq-" + row["Unnamed: 0"])
        gold = replay.targets(CACHE)
        rows = replay.build(CACHE, "post")
        self.assertEqual(len(rows), 450)
        self.assertEqual(set(gold), set(expected.values()))
        for r, (k, uid) in zip(rows, expected.items()):
            self.assertEqual(uid, r["id"])
            self.assertEqual(k, (r["topic_id"], gold[uid], r["request"], r["q1"], r["a1"], r["q2"], r["a2"]))
            self.assertEqual({o["id"]: o["text"] for o in r["options"]}, menus[k[0]])
            expected_order = sorted(menus[k[0]], key=lambda f: digest(f"ask-again/option/{k[0]}/{f}".encode()))
            self.assertEqual([o["id"] for o in r["options"]], expected_order)

    def test_stage_specific_access_and_all_prompt_bytes(self):
        # Digests independently obtained from the original model_inference.py
        # history/facet/ask functions on the verified historical JSONL.
        expected_jobs = {
            "pre": "81162e5cd13e7a9d9bf1207fa57ccc2a6a5b072446afdc539979e6c0eb42a523",
            "question_only": "91d587d3e6ae85dc2d30b06b41af0f442a713349573a612a57a94c2c97a2edb4",
            "post": "2106d855c6d67e650069057a8a862fca2b47b53e4661f3517886554fb56af919",
            "ask": "869ab995929d7e4517680e228152f68b5d8906307da9e829177b94feb09daea5",
        }
        common = {"id", "topic_id", "request", "q1", "a1", "options"}
        for stage in replay.STAGES:
            allowed = common | (set() if stage == "pre" else {"q2"}) | ({"a2"} if stage == "post" else set())
            rows = replay.build(CACHE, stage)
            jobs = replay.prompts(CACHE, stage)
            self.assertEqual(len(jobs), 900)
            self.assertEqual(rows_digest(jobs), expected_jobs[stage])
            for r, first, second in zip(rows, jobs[::2], jobs[1::2]):
                self.assertEqual(set(r), allowed)
                self.assertEqual([first["id"], second["id"]], [r["id"]] * 2)
                self.assertEqual(first["option_ids"], second["option_ids"][::-1])
                if stage == "ask":
                    self.assertEqual(first["option_ids"], ["ASK", "STOP"])
                    self.assertEqual(first["text"].split("\n\nActions:")[0], second["text"].split("\n\nActions:")[0])
        with self.assertRaises(ValueError):
            replay.build(CACHE, "other")

    def test_no_forward_leakage_in_pre_text(self):
        row = dict(request="Need", q1="First?", a1="Reply", q2="Next?", a2="Future",
                   options=[dict(id="goal1", text="One"), dict(id="goal2", text="Two")],
                   facet_id="goal1", topic_id="not-for-model", id="not-for-model")
        clean = {k: row[k] for k in ("request", "q1", "a1", "options")}
        self.assertEqual(replay.facet(row), replay.facet(clean))
        self.assertNotIn("goal1", replay.facet(row)[0])
        self.assertNotIn("not-for-model", replay.facet(row)[0])
        self.assertNotIn("Future", replay.ask(row)[0])
        self.assertNotIn("Future", replay.facet(row, "question_only")[0])
        with self.assertRaises(KeyError):
            replay.facet(clean, "post")

    def test_changed_sources_are_rejected_without_fallback(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            with patch.object(replay, "urlopen", return_value=io.BytesIO(b"changed")):
                with self.assertRaisesRegex(ValueError, "Unexpected replay"):
                    replay.download(tmp)
            path = Path(tmp) / "replay" / replay.DIALOGUES
            self.assertFalse(path.exists())
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Unexpected replay"):
                replay.build(tmp)


@unittest.skipUnless(PUBLIC and HISTORICAL, "Historical JSONLs and source TSVs required")
class HistoricalTests(unittest.TestCase):
    def test_full_archive_hashes_and_previous_summaries(self):
        audit = replay.audit(CACHE, history=True)
        self.assertEqual(audit, {k: v for k, v in EXPECTED.items() if k != "synthetic_controls"})
        for model in replay.MODELS:
            name = model + ".jsonl"
            for folder in (replay.LOCAL, RESULTS):
                if (folder / name).is_file():
                    self.assertEqual(digest((folder / name).read_bytes()), replay.ARCHIVES[model])
            zip_path = replay.OLD_CACHE / f"ask-again-clariq-{model}-20261211.zip"
            if zip_path.is_file():
                with ZipFile(zip_path) as z:
                    self.assertEqual(digest(z.read(name)), replay.ARCHIVES[model])
            path = RESULTS / f"analysis-{model}.json"
            if path.is_file():
                reported = json.loads(path.read_bytes())["posthoc_stratified_auc"]
                found = audit["archived_only"][model]
                self.assertEqual(found["initial_errors"], reported["initial_errors"])
                self.assertEqual(found["fixed"], reported["corrections"])
                self.assertEqual(found["harmed"], reported["induced_errors"])
                self.assertAlmostEqual(found["correction_entropy_auc"],
                                       reported["entropy"]["correction_among_initial_errors"])

    def test_archive_joins_reject_tampering(self):
        first, second = replay.build(CACHE)[:2]
        saved = replay.archive("llama", CACHE)[0]
        with self.assertRaisesRegex(ValueError, "row join"):
            replay._check_record(second, saved)
        for field in ("option_ids", "probs", "logits"):
            bad = copy.deepcopy(saved)
            bad["stages"]["post"]["reverse"][field].pop()
            with self.assertRaises(ValueError):
                replay._check_record(first, bad)
        bad = copy.deepcopy(saved)
        bad["ask"]["mean_ask_probability"] += 0.01
        with self.assertRaisesRegex(ValueError, "ASK"):
            replay._check_record(first, bad)
        bad = copy.deepcopy(saved)
        bad["probe_balanced_mid"] += 0.01
        with self.assertRaisesRegex(ValueError, "margin"):
            replay._check_record(first, bad)

    def test_projection_has_no_dialogue_or_gold_and_is_bound_to_archive(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            # A cache-only clone may have neither sibling repository.
            folder = Path(tmp) / "replay"
            folder.mkdir()
            for name in replay.FILES:
                (folder / name).write_bytes((PUBLIC / name).read_bytes())
            for model in replay.MODELS:
                data = replay.archive(model, CACHE)
                payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data).encode()
                self.assertEqual(digest(payload), replay.ARCHIVES[model])
                (folder / f"{model}.jsonl").write_bytes(payload)
            path = replay.export_references(tmp)
            for model in replay.MODELS:
                lookup = replay.references(model, tmp)
                self.assertEqual(len(lookup), 450)
                self.assertTrue(all(not set(row).intersection({"request", "q1", "a1", "q2", "a2", "facet_id"})
                                    for row in lookup.values()))
                self.assertEqual(replay.compare_choices(model, lookup, tmp), {"pre": [], "post": []})
                key = next(iter(lookup))
                lookup[key]["post"] = "mismatch"
                self.assertEqual(replay.compare_choices(model, lookup, tmp)["post"], [key])
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "projection"):
                replay.references("llama", tmp)


if __name__ == "__main__":
    unittest.main()
