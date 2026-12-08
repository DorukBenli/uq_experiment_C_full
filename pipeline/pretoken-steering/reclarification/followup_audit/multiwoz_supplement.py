"""Freeze separate supplementary official dev/train cohorts and audit their controls."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score
from multiwoz import HERE, dump, fingerprint


def get(root, name):
    return json.loads((root / name).read_bytes())


def paired_cap(cases, maximum):
    groups = defaultdict(lambda: defaultdict(list))
    for r in cases:
        groups[r["domain"], r["target"], min(5, r["n_eligible"])][r["label"]].append(r)
    pairs = []
    for group, classes in sorted(groups.items()):
        classes = {k: sorted(v, key=lambda x: fingerprint("secondary-v1/" + x["id"]))
                   for k, v in classes.items()}
        assert len(classes[0]) == len(classes[1])
        pairs.extend(zip(classes[0], classes[1]))
    pairs.sort(key=lambda p: fingerprint("cap-v1/" + p[0]["id"] + "/" + p[1]["id"]))
    return [r for pair in pairs[:maximum // 2] for r in pair]


def characterize(data):
    y = [r["label"] for r in data]
    shared_conversations = defaultdict(set)
    for r in data:
        shared_conversations[r["dialogue_id"]].add(r["label"])
    scores = {k: [] for k in ("candidate_count", "same_count_bucket", "global_minimum_present",
                              "transcript_length", "distinct_catalog_answers", "catalog_mode_frequency")}
    for r in data:
        freq = list(r["shown_distribution"].values())
        values = (r["n_eligible"], min(5, r["n_eligible"]), r["rare_present"],
                  sum(len(t) for t in r["raw_turns"]), len(freq), max(freq) / sum(freq))
        for k, v in zip(scores, values):
            scores[k].append(v)
    return {"n": len(y), "n_dialogues": len(shared_conversations),
            "both_labels_in_same_dialogue": sum(len(s) == 2 for s in shared_conversations.values()),
            "labels": dict(Counter(y)), "domains": dict(Counter(r["domain"] for r in data)),
            "input_auc": {k: float(roc_auc_score(y, v)) for k, v in scores.items()}}


def main(a):
    output = []
    coverage = {}
    natural = []
    for split, folder in [("test", a.test_dir), ("dev", a.dev_dir), ("train", a.train_dir)]:
        if split == "test":
            cohort = get(folder, "hybrid-balanced-cases.json")
        else:
            cap = 118 if split == "train" else 10
            cohort = sorted(paired_cap(get(folder, "hybrid-balanced-cases.json"), cap), key=lambda r: r["id"])
            output.extend(dict(r, split=split) for r in cohort)
        coverage[split] = get(folder, "multiwoz-coverage.json")
        coverage[split]["frozen_evaluation"] = characterize(cohort)
        for r in get(folder, "natural-cases.json"):
            natural.append({k: r[k] for k in ("dialogue_id", "id", "raw_turns", "label", "domain",
                                             "target", "n_eligible", "answers")} | {"split": split})
    assert len({r["id"] for r in output}) == len(output)
    test_ids = {r["dialogue_id"] for r in get(a.test_dir, "hybrid-balanced-cases.json")}
    assert not test_ids.intersection(r["dialogue_id"] for r in output)
    assert not {r["dialogue_id"] for r in output if r["split"] == "dev"}.intersection(
        r["dialogue_id"] for r in output if r["split"] == "train")
    dump(HERE / "supplement-hybrid.json", output)
    dump(HERE / "all-natural-variable-properties.json", natural)
    dump(HERE / "supplement-coverage.json", coverage)
    print(sha256((HERE / "supplement-hybrid.json").read_bytes()).hexdigest())
    print(json.dumps({k: v["frozen_evaluation"] for k, v in coverage.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for split in ("test", "dev", "train"):
        parser.add_argument(split + "_dir", type=Path)
    main(parser.parse_args())
