"""Audit previous catalogue exposure from checked-in inputs and result archives.

Run once from the checked-out repository if changing historical exclusions.
The generated manifest ships with catalogue.py, so Colab needs no git checkout.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
AUDIT = REPO / "pipeline/pretoken-steering/reclarification/followup_audit"
RUN_ZIP = AUDIT.parent / "followup/experiment-results.zip"


def manifest():
    digests = {}

    def get(filename):
        data = (AUDIT / filename).read_bytes().replace(b"\r\n", b"\n")
        digests[filename] = sha256(data).hexdigest()
        return json.loads(data)

    cohorts = {name: get(name + ".json") for name in (
        "all-natural-variable-properties", "natural-cases",
        "hybrid-balanced-cases", "supplement-hybrid", "goal-contracts-manifest")}
    hashes = {}
    for split in get("supplement-coverage.json").values():
        hashes.update(split["input_hashes"])
    hybrid = cohorts["hybrid-balanced-cases"] + cohorts["supplement-hybrid"]
    assert len(hybrid) == 156 and len({r["id"] for r in hybrid}) == 156
    source_ids = {r["id"] for r in hybrid}
    assert {r["source_id"] for r in cohorts["goal-contracts-manifest"]} <= source_ids
    excluded = {r["dialogue_id"] for rows in cohorts.values() for r in rows}
    shown, eligible = {}, {}
    with ZipFile(RUN_ZIP) as arc:
        for filename in ("hybrid-balanced-cases", "supplement-hybrid"):
            old = json.loads(arc.read("run/" + filename + ".json"))
            assert old == [dict(r, split=r.get("split", "test")) for r in cohorts[filename]]
            for model in ("llama", "qwen"):
                scored = json.loads(arc.read(f"run/{model}-{filename}-external.json"))
                assert [(r["id"], r["n_shown"]) for r in scored] == [
                    (r["id"], len(r["shown_ids"])) for r in old]
        for info in arc.infolist():
            if info.filename.endswith((".json", ".jsonl")):
                # Includes legacy prose records and secondary analyses if present.
                ids = set(re.findall(r'\b[A-Z]{2,8}\d{3,6}\.json\b', arc.read(info).decode()))
                assert ids <= excluded, (info.filename, ids - excluded)
    for domain, n in [("hotel", 33), ("restaurant", 110)]:
        selected = [r for r in hybrid if r["domain"] == domain]
        shown[domain] = sorted({v for r in selected for v in r["shown_ids"]})
        eligible[domain] = sorted({v for r in selected for v in r["eligible_ids"]})
        assert len(shown[domain]) == n
        for r in selected:
            catalog = r["messages"][0]["content"].split("Complete catalog for " + domain + ":\n")[1]
            assert len(catalog.splitlines()) == n + 1
    return {
        "base_revision": "ef84f08",
        "prior_inputs_sha256_lf": digests,
        "frozen_cohort_sizes": {k: len(v) for k, v in cohorts.items()},
        "scored_hybrid_dialogues": len({r["dialogue_id"] for r in hybrid}),
        "excluded_dialogues": sorted(excluded),
        "prior_shown_ids": shown,
        "prior_eligible_ids": eligible,
        "multiwoz_sha256": dict(sorted(hashes.items())),
    }


if __name__ == "__main__":
    result = manifest()
    (HERE / "catalogue_sources.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("Prior dialogue exclusions", len(result["excluded_dialogues"]))
    print("Previously displayed venues", {k: len(v) for k, v in result["prior_shown_ids"].items()})
