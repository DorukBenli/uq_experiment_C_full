"""Audit frequency shortcuts and the value of asking in the archived pilot.

Run python audit.py from any directory. Requires Python 3 and NumPy.
Inputs are the original three zip files beside this folder. Outputs are
audit-results.json in this folder. No remote calls or neural model required.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parent


def load(archive, name):
    with ZipFile(DATA / archive) as data:
        return json.loads(data.read(name))


def table(history):
    lines = history.splitlines()
    rows = [dict(field.split("=", 1) for field in line.split(", ")) for line in lines[1:5]]
    group = lines[-2].removeprefix("Assistant: Which ").removesuffix("?")
    selected = lines[-1].removeprefix("User: ").removesuffix(".")
    target = list(rows[0])[-1]
    return rows, group, selected, target


def switch_binding(rows, group, target):
    """Exchange the singleton value with its counterpart in the other group."""
    counts = Counter(row[target] for row in rows)
    assert sorted(counts.values()) == [1, 3]
    odd = next(r for r in rows if counts[r[target]] == 1)
    candidates = [r for r in rows if r[group] != odd[group]]
    shared = [
        r for r in candidates
        if any(r[field] == odd[field] for field in r if field not in (group, target))
    ]
    assert len(shared) == 1
    other = shared[0]
    odd[target], other[target] = other[target], odd[target]


def replay(s, chat, swap):
    rows, group, _, target = table(s["history"])
    if chat:
        rng = random.Random("reclar-chat-301/" + s["pair"])
        if rng.randrange(2):
            switch_binding(rows, group, target)
        rng.shuffle(rows)
    if swap:
        switch_binding(rows, group, target)
    lines = s["history"].splitlines()
    body = [", ".join(f"{k}={v}" for k, v in row.items()) for row in rows]
    return "\n".join([lines[0], *body, *lines[5:]])


def read_signals(history):
    rows, group, selected, target = table(history)
    counts = Counter(r[target] for r in rows)
    assert sorted(counts.values()) == [1, 3]
    rare, common = sorted(counts, key=counts.get)
    odd = next(r for r in rows if r[target] == rare)
    candidates = [r[target] for r in rows if r[group] == selected]
    local_ambiguity = int(len(set(candidates)) == 2)
    # This predictor reads the exceptional row's group and the user's reply.
    # It never compares the answers in the two selected candidate records.
    rare_row_matches = int(odd[group] == selected)
    return local_ambiguity, rare_row_matches, common


def check_diagnostics(states, chat):
    source = "chat-replication.zip" if chat else "reclarification-results.zip"
    filename = "llama_chat-replication.json" if chat else "llama-swap.json"
    series = load(source, filename)
    if chat:
        series = series["scores"]
    labels = {}
    for r in series:
        if r["style"] not in (0, "original"):
            continue
        query = r["question"] if chat else r["history"].splitlines()[-1]
        labels[(r["pair"], query, r["swapped"])] = r["label" if chat else "gold"]
    rows = []
    by_pair = defaultdict(list)
    for s in states:
        if s["split"] != "test":
            continue
        for swap in (0, 1):
            text = replay(s, chat, swap)
            y, pred, _ = read_signals(text)
            key = (s["pair"], text.splitlines()[-1], swap)
            assert labels.pop(key) == y
            records, group, selected, _ = table(text)
            last_record = int(records[-1][group] == selected)
            rows.append((swap, y == pred, y == last_record))
            by_pair[(s["pair"], selected)].append((pred, y))
    assert not labels
    return {
        "states_per_binding": len(by_pair),
        "scenes": len({key[0] for key in by_pair}),
        "rare_rule_correct_original": sum(int(ok) for swap, ok, _ in rows if swap == 0),
        "rare_rule_correct_swapped": sum(int(ok) for swap, ok, _ in rows if swap == 1),
        "rare_rule_correct_direction": sum(
            int(p1 - p0 == y1 - y0 and y1 != y0)
            for (p0, y0), (p1, y1) in by_pair.values()
        ),
        "last_row_only_correct_original": sum(int(ok) for swap, _, ok in rows if swap == 0),
        "last_row_only_correct_swapped": sum(int(ok) for swap, _, ok in rows if swap == 1),
    }


def compare_policies(name, states):
    archived = load("routed-dialogues.zip", name + "-gate.json")
    outcomes = defaultdict(list)
    for r in archived:
        if r["channel"] == "honest":
            outcomes[(r["family"], r["pair"], r["history"])].append(r)
    # Independent reconstruction is validated on all deployed chat prompts.
    rebuilt = {
        (s["family"], s["pair"], replay(s, True, False)) for s in states
        if s["split"] == "test" and 4 <= s["i"] < 12
    }
    assert set(outcomes) == rebuilt and len(rebuilt) == 64
    records = []
    for (family, scene, h), two in sorted(outcomes.items()):
        assert {r["intent"] for r in two} == {0, 1} and len(two) == 2
        y, rare, common = read_signals(h)
        r = two[0]
        assert y == rare == r["different"]
        direct = np.mean([x["direct_correct"] for x in two])
        after = np.mean([x["after_correct"] for x in two])
        modal = np.mean([x["gold"] == common for x in two])
        records.append((family, scene, float(rare), r["p"] >= .5, direct, after, modal))
    family, scene, rare, probe, direct, after, modal = zip(*records)
    rare, probe, direct, after, modal = map(
        lambda x: np.asarray(x, dtype=float), (rare, probe, direct, after, modal)
    )
    k = int(probe.sum())
    assert rare.sum() == 32 and k >= rare.sum()
    # Use all high-priority cases, then allocate the remaining budget uniformly
    # among tied low-priority cases. Fractions are exact expected outcomes.
    same_k = rare + (1 - rare) * (k - rare.sum()) / (1 - rare).sum()
    assert abs(same_k.sum() - k) < 1.e-8
    policies = {}
    matrices = {}
    for title, ask, direct_branch in [
        ("native_direct", np.zeros(64), direct),
        ("global_mode_direct", np.zeros(64), modal),
        ("neural_gate", probe, direct),
        ("rare_rule_only", rare, direct),
        ("rare_rule_equal_budget", same_k, direct),
        ("rare_rule_with_mode_direct", rare, modal),
        ("uniform_equal_budget", np.full(64, k / 64), direct),
    ]:
        accuracy = direct_branch + ask * (after - direct_branch)
        utility = accuracy - .10 * ask
        policies[title] = dict(ask=float(ask.mean()), accuracy=float(accuracy.mean()),
                               utility_cost_point_one=float(utility.mean()))
        matrices[title] = accuracy

    # This is conditional on the observed allocations and their fixed budgets.
    # Resample paired scenes within each of the four observed test domains.
    keys = sorted(set(zip(family, scene)))
    rng = np.random.default_rng(74153)
    groups = [[j for j, v in enumerate(keys) if v[0] == f] for f in sorted(set(family))]
    draw = np.concatenate([rng.choice(g, (10000, len(g))) for g in groups], axis=1)
    differences = {}
    for ref in ("global_mode_direct", "rare_rule_only", "rare_rule_equal_budget"):
        delta = matrices["neural_gate"] - matrices[ref]
        clusters = np.array([
            np.mean([v for v, f, t in zip(delta, family, scene) if (f, t) == key])
            for key in keys
        ])
        interval = np.quantile(clusters[draw].mean(axis=1), [.025, .975])
        differences[ref] = {"delta": float(delta.mean()), "ci95": interval.tolist()}
    return {"n_states": len(records), "n_scenes": len(keys), "questions_in_neural_gate": k,
            "policies": policies, "neural_minus_comparator_accuracy": differences}


def check_frequency_counterexample():
    # One fixed selected group, four candidate pairs. Every table contains
    # exactly two A, three B and three C. Rarity and local ambiguity cross.
    counts = Counter("AABBBCCC")
    cells = []
    for local in ("AA", "AB", "BB", "BC"):
        residual = counts - Counter(local)
        total = list(local) + list(residual.elements())
        assert Counter(total) == counts
        cells.append({"selected_answers": list(local), "other_answers": total[2:],
                      "rare_A_present": "A" in local, "clarification_needed": local[0] != local[1]})
    assert len({(r["rare_A_present"], r["clarification_needed"]) for r in cells}) == 4
    return cells


def main():
    states = load("reclarification-results.zip", "states.json")
    result = {
        "base_diagnostic": check_diagnostics(states, False),
        "chat_diagnostic": check_diagnostics(states, True),
        "routing": {m: compare_policies(m, states) for m in ("llama_chat", "qwen_chat")},
        "factorial_counterexample": check_frequency_counterexample(),
    }
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (HERE / "audit-results.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
