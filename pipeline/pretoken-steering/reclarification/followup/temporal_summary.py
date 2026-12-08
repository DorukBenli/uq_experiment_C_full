"""Analyze matched, source-grounded and counterfactual SituatedQA histories."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


WORLDS = ("situated", "situated_counterfactual")
METRICS = ("original_mid", "retrained_mid", "self_ask", "first_entropy",
           "direct_entropy", "branch_js", "calendar_rule")


def median_rule(r):
    years = sorted(int(x["year"]) for x in r["source_records"])
    lo, hi = sorted(r["candidate_years"])
    return int(lo <= years[1] < hi)


def organize(rows):
    grouped = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        world, y = r["dataset"], r["different"]
        assert world in WORLDS and y in (0,1) and y == (len(set(r["answers"])) == 2)
        original_label = y ^ int(world == WORLDS[1])
        slot = grouped[r["scene_id"]][world]
        assert original_label not in slot
        r["calendar_rule"] = median_rule(r)
        slot[original_label] = r
    grid = [[[
        grouped[s][world][original_label] for original_label in (0,1)
    ] for world in WORLDS] for s in sorted(grouped)]
    assert len(rows) == len(grid)*4
    for scene in grid:
        for same, diff in scene:
            assert same["source_question"] == diff["source_question"] and same["gap"] == diff["gap"]
            assert len(set(same["candidate_years"]) & set(diff["candidate_years"])) == 1
        for a,b in zip(*scene):
            assert a["source_question"] == b["source_question"] and a["source_split"] == b["source_split"]
            assert a["candidate_years"] == b["candidate_years"] and a["messages"][2:] == b["messages"][2:]
            assert Counter(a["messages"][1]["content"].split()) == Counter(b["messages"][1]["content"].split())
            assert a["different"] + b["different"] == 1
    return grid


def array(grid, key):
    result = np.array([[[row[key] for row in world] for world in scene] for scene in grid], dtype=float)
    assert np.isfinite(result).all()
    return result


def resample(grid):
    strata = defaultdict(list)
    for i, scene in enumerate(grid):
        strata[scene[0][0]["source_split"]].append(i)
    rng = np.random.default_rng(728491)
    return np.concatenate([rng.choice(v, size=(5000,len(v)), replace=True)
                           for k,v in sorted(strata.items())], axis=1)


def estimate(per_scene, draws):
    x = np.asarray(per_scene, dtype=float)
    assert x.ndim == 1 and len(x) == draws.shape[1]
    bounds = np.quantile(x[draws].mean(1), [.025,.975])
    return [float(x.mean()), *bounds.tolist()]


def win(difference):
    return (difference > 0).astype(float) + .5*(difference == 0)


def compare(x, draws):
    # Third axis always indexes the label in the official world, including in the swapped world.
    delta = (x[:,1,:] - x[:,0,:]) * np.array([1,-1])
    paired = win(delta)
    def summarize(d):
        return dict(
            signed_change=estimate(d.reshape(len(x),-1).mean(1), draws),
            concordance=estimate(win(d).reshape(len(x),-1).mean(1), draws),
            increased=int((d>0).sum()), tied=int((d==0).sum()), decreased=int((d<0).sum()),
        )
    report = dict(both_directions=summarize(delta), official_same_to_split=summarize(delta[:,0]),
                  official_split_to_same=summarize(delta[:,1]))
    for w, world in enumerate(WORLDS):
        # In the altered archive the state derived from the official "same" pair now needs a question.
        d = (x[:,w,1] - x[:,w,0]) * (1-2*w)
        report["within_"+world] = summarize(d)
    return report, paired.mean(1)


def policy_by_scene(score, direct, after):
    # Spend exactly one question in each matched pair of states within each world.
    choose_original_split = win(score[:,:,1] - score[:,:,0])
    weights = np.stack([1-choose_original_split, choose_original_split], axis=2)
    return (direct + weights*(after-direct)).mean(2)


def free_responses(grid):
    counts = defaultdict(lambda: Counter(states=0,question_mark=0))
    for scene in grid:
        for world in scene:
            for r in world:
                if "natural_response" in r:
                    k = r["dataset"] + ("_split" if r["different"] else "_same")
                    counts[k]["states"] += 1
                    counts[k]["question_mark"] += int("?" in r["natural_response"])
    return {k:dict(v) for k,v in counts.items()}


def summarize(rows):
    grid = organize(rows)
    n = len(grid)
    draws = resample(grid)
    y, direct, after = (array(grid,k) for k in ("different", "direct_acc","after_acc"))
    calendar = array(grid,"calendar_rule")
    scores = {k:array(grid,k) for k in METRICS}
    mode = {}
    winrate = {}
    policy = {}
    for k,x in scores.items():
        mode[k], winrate[k] = compare(x, draws)
        policy[k] = policy_by_scene(x, direct, after)
    policies = {"never":direct.mean(2), "always":after.mean(2),
                "random_half":((direct+after)/2).mean(2), "gold_need_half":policy_by_scene(y,direct,after),
                **policy}
    def by_world(mat):
        return {**{w:estimate(mat[:,i],draws) for i,w in enumerate(WORLDS)},
                "both":estimate(mat.mean(1),draws)}
    return dict(
        n_questions=n, states_per_world=2*n, matched_history_swaps=2*n,
        split_questions=dict(Counter(s[0][0]["source_split"] for s in grid)),
        authorship="The initial Natural Questions query is human-sourced. SituatedQA's temporal labels come "
                   "from annotated timelines. Archive presentation and all clarification turns are scripted. "
                   "Counterfactual historical entries are deliberately altered and not factual claims.",
        intervals="Values with intervals are [mean, percentile 2.5%, percentile 97.5%]. The bootstrap resamples "
                  "5,000 times at the source-question level within original source splits, keeping all four states. "
                  "It conditions on this selected dataset. Intervals are descriptive and unadjusted for multiplicity.",
        primary_definition="For the same query, year pair and dialogue, compare the score across archive versions. "
                           "Take score when a second question is needed minus score when the answer is determined. "
                           "Positive is correct; concordance gives a tie half credit. There are two swaps per source "
                           "question, weighted equally. Each within-world comparison also shares one candidate year and "
                           "matches the exact number of years separating the candidates.",
        units="Probe outputs are linear decision scores. self_ask is conditional on the two action letters and "
              "averaged across their order. Entropies and branch Jensen–Shannon divergence are in nats. "
              "branch_js uses two hypothetical informative replies. Only compare direction rates across differently scaled scores.",
        calendar_accuracy={**{w:float((calendar[:,i,:]==y[:,i,:]).mean()) for i,w in enumerate(WORLDS)},
                           "pooled":float((calendar==y).mean())},
        metrics=mode,
        concordance_contrasts={f"original_mid_minus_{k}":estimate(winrate["original_mid"]-winrate[k],draws)
                               for k in METRICS if k!="original_mid"},
        scripted_allocation=dict(
            definition="Exactly one perfect year question per two states within each source question and world. "
                       "The highest score gets the question. Ties are split equally in expectation. Model answers "
                       "are forced-choice after direct input or after the correct scripted year reply. This paired "
                       "50% budget tests ranking and use of the reply; it is neither a deployable single-item gate "
                       "nor a test of whether a model can write a useful question. A perfect reader achieves 1.0 "
                       "under gold-need allocation and 0.75 when never asking.",
            actual_accuracy={k:by_world(a) for k,a in policies.items()},
            original_minus_baselines={k:by_world(policy["original_mid"]-policy[k])
                                      for k in ("self_ask","first_entropy","direct_entropy","branch_js","calendar_rule")}),
        native_question_mark_counts=free_responses(grid),
    )


def main(root):
    results = {}
    for m in ("llama","qwen"):
        path = root / f"{m}-temporal.json"
        if not path.is_file(): continue
        result = summarize(json.loads(path.read_bytes()))
        results[m] = result
        print(m,"questions",result["n_questions"],"cross-world concordance",
              {k:v["both_directions"]["concordance"] for k,v in result["metrics"].items()},flush=True)
    if not results:
        raise FileNotFoundError("Expected {llama,qwen}-temporal.json in "+str(root))
    (root/"temporal-summary.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
