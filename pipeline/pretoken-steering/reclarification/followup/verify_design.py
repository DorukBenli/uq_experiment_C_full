"""Audit row labels directly from the rendered dialogues, without model inference."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replicate import chat, fresh
from run import make_scenes
from worlds import bridge, generate


def table(messages):
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    content = messages[1]["content"].splitlines()
    entries = [dict(part.split("=", 1) for part in line.split(", ")) for line in content[1:-1]]
    assert len(entries) in (4, 8, 12) and all(tuple(r) == tuple(entries[0]) for r in entries)
    target = re.fullmatch(r"What is the (.+) of my (.+)\?", content[-1]).group(1)
    group_field = re.fullmatch(r"Which (.+)\?", messages[2]["content"]).group(1)
    group_value = messages[3]["content"].removesuffix(".")
    surviving = [r for r in entries if r[group_field] == group_value]
    assert len(surviving) == 2 and target != group_field
    return entries, surviving, target


def audit_row(r):
    source, chosen, target = table(r["messages"])
    field = re.fullmatch(r"Which (.+)\?", r["clarification"]).group(1)
    assert field != target
    assert len(set(r["clarifier_replies"])) == 2
    gold = []
    for reply in r["clarifier_replies"]:
        selected = [v for v in chosen if v[field] == reply]
        assert len(selected) == 1
        gold.append(selected[0][target])
    assert gold == r["answers"] and int(gold[0] != gold[1]) == r["different"]
    counts = Counter(v[target] for v in source)
    assert set(counts) == set(r["vocabulary"])
    required = {"bridge": [2, 2], "balanced": [len(source)//2]*2,
                "factorial": [2, 3, 3]}[r["dataset"]]
    assert sorted(counts.values()) == required
    if r["dataset"] == "factorial":
        rare = min(counts, key=counts.get)
        assert int(rare in gold) == r["rare"]
    return counts


def audit_old(states):
    messages = []
    for initial in states:
        r = fresh(initial)
        msg = chat(r)
        source, chosen, target = table(msg)
        assert sorted(Counter(v[target] for v in source).values()) == [1, 3]
        field = r["fields"][r["varied"]]
        gold = [next(v[target] for v in chosen if v[field] == reply)
                for reply in r["replies"][r["varied"]]]
        assert [r["answers"][i] for i in r["gold"]] == gold
        assert int(gold[0] != gold[1]) == r["split_answer"]
        messages.append(msg)
    return messages


def compare_rows(rows):
    scene_groups = defaultdict(list)
    for r in rows:
        audit_row(r)
        scene_groups[(r["dataset"], r["scene_id"])].append(r)
    for (kind, _), block in scene_groups.items():
        labels = Counter(r["different"] for r in block)
        assert labels[0] == labels[1]
        if kind == "balanced":
            assert len({r["messages"][1]["content"].rsplit("\n", 1)[0] for r in block}) == 1
            assert len(block) in (8,12)
            prevalence = [sum(r["different"] for r in block if r["prop"] == k) for k in (0,1)]
            assert sorted(prevalence) == [2, len(block)//2-2]
            for group in {r["group"] for r in block}:
                a, b = [r for r in block if r["group"] == group]
                assert a["messages"][2:] == b["messages"][2:]
                assert a["messages"][1] != b["messages"][1]
                assert a["different"] != b["different"] and a["prop"] != b["prop"]
        elif kind == "bridge":
            assert len(block) == 4
            for group in {r["group"] for r in block}:
                a, b = [r for r in block if r["group"] == group]
                assert a["messages"][2:] == b["messages"][2:]
                assert a["different"] != b["different"]
                assert histogram(a) == histogram(b)
        elif kind == "factorial":
            assert len(block) == 4
            assert len({(r["rare"], r["different"]) for r in block}) == 4
            for r in block:
                assert r["messages"][2:] == block[0]["messages"][2:]
                assert histogram(r) == histogram(block[0])


def histogram(r):
    return Counter(re.findall(r"\w+|[^\w\s]", r["messages"][1]["content"]))


def signatures(messages):
    exact, canonical, worlds = set(), set(), set()
    for msg in messages:
        source, _, target = table(msg)
        world = tuple(sorted(tuple(sorted(row.items())) for row in source))
        worlds.add(world)
        canonical.add((world, target, msg[2]["content"], msg[3]["content"]))
        exact.add(tuple(m["content"] for m in msg))
    return {"exact_prompts": exact, "row_order_invariant_prompts": canonical,
            "row_order_invariant_complete_tables": worlds}


def overlap(a, b):
    left, right = signatures(a), signatures(b)
    return {k: {"train_unique": len(v), "test_unique": len(right[k]),
                "overlap": len(v & right[k])} for k, v in left.items()}


def scene_repetitions(rows):
    scenes = defaultdict(list)
    exact = set()
    for r in rows:
        prompt = tuple(m["content"] for m in r["messages"])
        scenes[r["scene_id"]].append(prompt)
        exact.add(prompt)
    return {"rows":len(rows), "unique_prompts":len(exact), "scene_ids":len(scenes),
            "unique_scene_prompt_sets":len({tuple(sorted(v)) for v in scenes.values()})}


def verify():
    source = make_scenes()
    old_train = [r for r in source if r["split"] == "cal"]
    old_test = [r for r in source if r["split"] == "test"]
    assert {r["family"] for r in old_train}.isdisjoint(r["family"] for r in old_test)
    old_cal = audit_old(old_train)
    old_eval = audit_old(old_test)
    cal, test = generate("calibration", 4), generate("evaluation", 8)
    short = bridge()
    compare_rows(cal + test + short)
    assert {r["scene_id"] for r in cal}.isdisjoint(r["scene_id"] for r in test)
    assert {r["domain"] for r in cal} == {r["domain"] for r in test}
    for r in cal + test:
        assert r["scene_id"].split("-")[1] == r["domain"]
    ms = lambda block: [r["messages"] for r in block]
    comparisons = {
        "original_cal_vs_original_eval": overlap(old_cal, old_eval),
        "original_cal_vs_all_new_tables": overlap(old_cal, ms(short + test)),
        "new_cal_vs_all_new_tables": overlap(ms(cal), ms(short + test)),
    }
    for kind in ("balanced", "factorial"):
        by_kind = lambda data: [r for r in data if r["dataset"] == kind]
        comparisons["new_cal_vs_new_eval_" + kind] = overlap(ms(by_kind(cal)), ms(by_kind(test)))
    for pair, metrics in comparisons.items():
        assert all(m["overlap"] == 0 for m in metrics.values()), pair
    result = {"new_calibration_rows":len(cal), "original_calibration_rows":len(old_cal),
            "held_out_table_rows":dict(Counter(r["dataset"] for r in short + test)),
            "within_test": {k:scene_repetitions([r for r in short + test if r["dataset"] == k])
                            for k in ("bridge", "balanced", "factorial")},
            "overlaps":comparisons}
    if (HERE/"confirm.py").exists():
        from confirm import six_worlds
        six = six_worlds()
        compare_rows(six)
        assert {r["domain"] for r in six}.isdisjoint(r["domain"] for r in cal + test + short)
        six_vs_cal = overlap(ms(cal), ms(six))
        assert all(rec["overlap"] == 0 for rec in six_vs_cal.values())
        result["six_group_evaluation"] = {
            "test": scene_repetitions(six), "calibration_overlap": six_vs_cal}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(), indent=2)
    if args.out: args.out.write_text(result + "\n", encoding="utf-8")
    print(result)
