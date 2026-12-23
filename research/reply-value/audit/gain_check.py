"""Recompute expected-gain allocations and intervals from exported held-out cases."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
from expected_gain import features, score

DATA = BASE / "experiments" / "results"


def read(name):
    with (DATA / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check(key, summary):
    model, turn = key.split("_turn")
    stem = key.replace("_", "-")
    rows, old = read(stem + "-gain.csv"), read(stem + ".csv")
    assert len(rows) == len(old) == summary["n"]
    for left, right in zip(rows, old):
        assert (left["topic"], left["id"]) == (right["topic"], right["id"])
        np.testing.assert_allclose(float(left["observed_change"]), float(right["post"]) - float(right["pre"]))
    vec = lambda data, field: np.array([float(r[field]) for r in data])
    s = vec(rows, "score_points")
    np.testing.assert_allclose(s, 100*(vec(rows,"p_repair")-vec(rows,"p_harm")), atol=1e-12)
    np.testing.assert_allclose(sum(vec(rows, "p_"+name) for name in ("repair", "harm", "same")), 1.)
    topics = np.array([r["topic"] for r in rows])
    by_topic = []
    for k in sorted(set(topics)):
        ix = np.flatnonzero(topics == k)
        values = s[ix]
        w = []
        for v in values:
            ahead = np.count_nonzero(values > v)
            tied = np.count_nonzero(values == v)
            w.append(max(0., min(1., (0.5*len(ix)-ahead)/tied)))
        np.testing.assert_allclose(w, vec(rows,"weight")[ix])
        change = vec(rows,"observed_change")[ix]
        a = vec(old,"pre")[ix]
        h = vec(old,"w_entropy")[ix]
        by_topic.append([np.mean(a+w*change), np.mean(a+h*change), np.mean((w-h)*change)])
    assert len(by_topic) == 51
    draws = np.random.default_rng(9421).integers(0, 51, (10000,51))
    for name, values in zip(["accuracy", "entropy_accuracy", "minus_entropy"], np.array(by_topic).T):
        np.testing.assert_allclose(summary[name]["mean"], values.mean(), atol=1.e-12)
        intervals = np.percentile(values[draws].mean(axis=1), [2.5,97.5])
        np.testing.assert_allclose(summary[name]["ci95"], intervals, atol=1.e-12)
    p, c = [.9,.1], [[.6,.4,0],[.4,.6,0]]
    value = score(p, c, model, int(turn))
    assert -100 <= value <= 100
    assert value == score(p[::-1], c[::-1], model, int(turn))
    np.testing.assert_allclose(value, score(p, [r[::-1] for r in c], model, int(turn)))
    print(key, "passed")


if __name__ == "__main__":
    np.testing.assert_allclose(features([.5,.5], [[1,0,0],[0,1,0]]), [np.log(np.log(2)),1.])
    assert features([1.,0.], [[1,0,0],[1,0,0]])[1] == 0.
    for k, result in json.loads((DATA / "expected-gain.json").read_text(encoding="utf8")).items():
        check(k, result)
