"""Write the dated transfer protocol, pre-inference filters and exact model hashes.

The lock references only development models. It is deliberately independent of
all test outcomes. Once written it refuses to overwrite a different record.
"""
from pathlib import Path
from hashlib import sha256
import json

ROOT = Path(__file__).resolve().parents[1]


def digest_file(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lock(root=ROOT):
    output = root / "transfer-lock.json"
    participants = {}
    for reader in ("llama", "qwen"):
        data = read(root / "runs/development" / reader / "config.json")
        fit = read(root / "runs/fits" / reader / "fit_manifest.json")
        participants[reader] = {
            "revision": data["pin"], "training_examples": fit["examples"],
            "groups": fit["groups"], "target": fit["target"], "input_columns": fit["predictors"],
            "training_ids": fit["training_ids"], "models": fit["models"],
        }
    manifest = {
        "study": "Chapter 5, transfer freeze", "date_utc":"2026-12-26",
        "base_revision":"ef84f08462422025275be3d44fb746ab9b681e1c",
        "development_already_observed":True, "test_outcomes_used":False,
        "readers": participants, "generator":"qwen",
        "nli_revision":"7296194b9009373def4f7c5dad292651e4b5cf4e",
        "sampling_seeds":[20261221,20261222,20261223],
        "bootstrap_seed":20261226, "bootstrap_unit":"family or ClariQ topic",
        "panels":{p:read(root/"build/panels"/p/"plan.json") for p in ("main","external")},
        "queues":{p:read(root/"build/queues"/p/"summary.json")
                  for p in ("development","transfer","flagged","diagnostic")},
        "omission":read(root/"build/omission/queues/omit_dev/summary.json"),
        "research_readings":(root/"decisions.md").read_text(encoding="utf8").split("## Reading checks")[1].split(
            "## Before looking")[0].strip().split("\n* "),
        "files_lf_sha256": {},
    }
    for path in ["decisions.md","transfer-protocol.md","data/manifest.json","data/prepare.py",
                 "data/dialogues.py","data/matching.py","data/omission.py","data/replay.py",
                 "experiments/queues.py","experiments/reader.py","experiments/greedy.py",
                 "experiments/panels.py","experiments/clarification.py","experiments/draw.py",
                 "experiments/cross.py","experiments/sampling.py","experiments/semantic.py",
                 "experiments/replay_reader.py","analysis/sea.py","analysis/primary.py",
                 "analysis/probes.py","analysis/panel_fit.py","analysis/evaluation.py",
                 "analysis/observe.py","analysis/sensitivity.py","analysis/replay_results.py"]:
        manifest["files_lf_sha256"][path] = digest_file(root/path)
    if output.exists() and read(output)!=manifest:
        raise ValueError("An earlier lock exists. Preserve it and document any changes separately.")
    output.write_bytes((json.dumps(manifest,sort_keys=True,ensure_ascii=False,indent=2)+"\n").encode())
    print("Transfer lock",digest_file(output))
    return manifest


if __name__=="__main__":
    lock()
