"""Select whole families before inference. Only anonymous chats reach the reader."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
from dialogues import digest, canonical
from prepare import read, dump, audit_files

LOCK = "b8c07f66198248a53af69c2066badfc5915023025ca514fd5a693166b36aefaa"
SEED = 20261226
CORE = ["direct", "single0", "single1"]
APPENDED = ["reply0", "reply1", "both_named", "reminder"]


def ordered(seq, salt):
    return sorted(seq, key=lambda item: digest([SEED, salt, item]))


def pilot_parents(keys):
    candidates = defaultdict(set)
    for k in keys:
        if k["section"] == "temporal":
            candidates[k["family"]].add(k["parent"])
    groups = ordered(candidates, "pilot-families")[:16]
    return {ordered(candidates[f], "parent")[0] for f in groups}


def queue(name, selection, links, folder, *, controls=True):
    """Make the join in the preparation process. Send no gold to generation."""
    folder.mkdir(parents=True, exist_ok=True)
    selected = {k["trial"] for k in selection}
    arms = CORE + (APPENDED if controls else [])
    keep, singles, direct = set(), set(), set()
    for c in links:
        if c["trial"] in selected:
            keep.update(c[a] for a in arms)
            direct.add(c["direct"])
            singles.update(c[a] for a in CORE[1:])
    # Store requested extraction levels separately from the chat itself.
    # No value in this schedule is tokenized.
    levels = {pid: "direct" if pid in direct else "single" if pid in singles else "greedy"
              for pid in sorted(keep)}
    groups = {k["family"] for k in selection}
    if not keep or not groups:
        raise ValueError("Empty schedule")
    info = dict(name=name, seed=SEED, families=len(groups), trials=len(selected),
                prompt_counts=dict(Counter(levels.values())), input_signature=LOCK,
                levels_sha256=digest(levels), trials_sha256=digest(sorted(selected)))
    for key, doc in [("jobs", levels), ("trials", sorted(selected)), ("summary", info)]:
        path = folder / f"{key}.json"
        value = canonical(doc) + "\n"
        if path.exists() and path.read_text(encoding="utf8") != value:
            raise ValueError(f"Refusing to reuse a different frozen schedule at {path}")
        path.write_bytes(value.encode())
    return info


def build(build_dir, names=("pilot",)):
    manifest = audit_files(build_dir)
    if manifest["signature"] != LOCK:
        raise ValueError("Run only on the verified input snapshot")
    gold = read(build_dir / "gold.jsonl")
    links = read(build_dir / "comparisons.jsonl")
    ids = pilot_parents(gold)
    pilot = [k for k in gold if k["section"] == "temporal" and k["parent"] in ids]
    if len(pilot) != 512 or len({k["family"] for k in pilot}) != 16:
        raise ValueError("Wrong development pilot")
    options = {
        "pilot": (pilot, True),
        "development": ([k for k in gold if k["section"] == "temporal"], True),
        "flagged": ([k for k in gold if k["section"] == "temporal_flagged"], False),
        "transfer": ([k for k in gold if k["split"] == "test"], True),
        "diagnostic": ([k for k in gold if k["source"] == "multiwoz"], True),
    }
    reports = []
    for name in names:
        selected, controls = options[name]
        reports.append(queue(name, selected, links, build_dir / "queues" / name, controls=controls))
    return reports


def requests(build_dir, name):
    """Use public messages and the execution schedule. No key file is opened."""
    path = build_dir / "queues" / name
    info = json.loads((path / "summary.json").read_text())
    levels = json.loads((path / "jobs.json").read_text())
    if info["input_signature"] != LOCK or digest(levels) != info["levels_sha256"]:
        raise ValueError("Schedule changed")
    results = []
    with (build_dir / "inputs.jsonl").open(encoding="utf8") as fp:
        for line in fp:
            item = json.loads(line)
            pid = item["pid"]
            if pid in levels:
                if set(item) != {"pid", "messages"} or digest(item["messages"]) != pid:
                    raise ValueError("Input mismatch")
                results.append({**item, "level": levels[pid]})
    if len(levels) != len(results):
        raise ValueError("Schedule missing some chats")
    return results, info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=["pilot"])
    args = p.parse_args()
    print(json.dumps(build(ROOT / "build", args.names), indent=2))
