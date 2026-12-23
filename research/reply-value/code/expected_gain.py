"""Expected change in assigned-intent accuracy, in percentage points.

Use score(prior, replies, model, turn) before seeing the answer. The saved
coefficient file is sufficient for inference with Python's standard library.
Running this module fits and evaluates using the earlier replay artifacts.
"""
from pathlib import Path
from math import exp, fsum, isfinite, log
from functools import lru_cache
import json

RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "results"
PARAMS = RESULTS / "expected-gain-models.json"


def _probabilities(row):
    v = [float(a) for a in row]
    if not all(isfinite(a) and a >= 0 for a in v) or fsum(v) <= 0:
        raise ValueError("Expected nonnegative finite mass with positive sum.")
    total = fsum(v)
    return [a / total for a in v]


def features(prior, replies):
    """One aligned row of [yes, no, other] per candidate goal."""
    p = _probabilities(prior)
    c = [_probabilities(row) for row in replies]
    if len(p) < 2 or len(c) != len(p) or any(len(row) != 3 for row in c):
        raise ValueError("Supply at least two goals and one three-way reply forecast per goal.")
    i, j = sorted(range(len(p)), key=p.__getitem__, reverse=True)[:2]
    h = -fsum(a * log(a) for a in p if a > 0)
    distance = 0.5 * fsum(abs(a-b) for a, b in zip(c[i], c[j]))
    return [log(max(h, 1.e-12)), distance]


def _prob(x, pars):
    # Coefficients are on the original feature scale, in order -1, 0, +1.
    z = [b + fsum(a * u for a, u in zip(row, x))
         for b, row in zip(pars["intercept"], pars["coefficients"])]
    weights = [exp(v - max(z)) for v in z]
    return _probabilities(weights)


@lru_cache(maxsize=1)
def _models():
    return json.loads(PARAMS.read_text(encoding="utf8"))


def score(prior, replies, model, turn):
    """Return a single signed score between -100 and +100. Use qwen or llama, turn 2 or 3."""
    pars = _models()[f"{model}_turn{turn}"]
    harm, _, repair = _prob(features(prior, replies), pars)
    return 100 * (repair - harm)


def fit(x, y):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scale = StandardScaler().fit(x)
    estimator = LogisticRegression(C=1.0, solver="lbfgs", tol=1.e-10, max_iter=1000)
    estimator.fit(scale.transform(x), y)
    assert estimator.classes_.tolist() == [-1, 0, 1] and estimator.n_iter_.max() < 1000
    coef = estimator.coef_ / scale.scale_
    pars = dict(intercept=(estimator.intercept_ - coef @ scale.mean_).tolist(),
                coefficients=coef.tolist())
    np.testing.assert_allclose([_prob(row, pars) for row in x],
                               estimator.predict_proba(scale.transform(x)), rtol=0, atol=1.e-12)
    return pars


def crossfit(x, y, replay):
    import numpy as np
    out = np.full((len(y), 3), np.nan)
    for ix in replay.groups:
        train = replay.t != replay.t[ix[0]]
        assert not train[ix].any() and len(set(replay.t[train])) == 50
        pars = fit(x[train], y[train])
        out[ix] = [_prob(row, pars) for row in x[ix]]
    assert np.all(out >= 0) and np.allclose(out.sum(axis=1), 1.)
    return out


def evaluate(model, turn):
    import csv
    import numpy as np
    from extension import second, third, top, Replay, load_csv
    from scores import unit, allocation, H

    rows = list((second if turn == 2 else third)(model))
    inputs = [(unit(list(a.values())), unit(c).mean(axis=1)) for _, a, _, c in rows]
    x = np.array([features(p, c) for p, c in inputs])
    entropy = np.array([H(p) for p, _ in inputs])
    topics = np.array([r['topic_id'] for r, *_ in rows])
    pre = np.array([float(top(a) == r['facet_id']) for r, a, _, _ in rows])
    post = np.array([float(top(b) == r['facet_id']) for r, _, b, _ in rows])
    replay = Replay(topics, pre, post)
    y = replay.d
    probabilities = crossfit(x, y, replay)
    gain = probabilities[:, 2] - probabilities[:, 0]
    one = crossfit(x[:, :1], y, replay)
    wa, wh, wo = [allocation(v, replay.groups) for v in (gain, entropy, one[:, 2]-one[:, 0])]
    old = load_csv(RESULTS / f"{model}-turn{turn}.csv")
    assert [r["id"] for r, *_ in rows] == [r["id"] for r in old]
    np.testing.assert_allclose(wh, [float(r["w_entropy"]) for r in old])
    np.testing.assert_allclose(y, [float(r["post"])-float(r["pre"]) for r in old])
    assert np.allclose(replay.M @ wa, 0.5) and np.all(np.abs(gain) <= 1.)
    summary = replay.summary
    stats = dict(n=len(y), topics=replay.n, values="fractions",
                 accuracy=summary(pre+wa*y), entropy_accuracy=summary(pre+wh*y),
                 minus_entropy=summary((wa-wh)*y),
                 minus_entropy_only_fit=summary((wa-wo)*y),
                 diff_repairs=summary((wa-wh)*(y>0)), diff_harm_cost=summary((wh-wa)*(y<0)),
                 all_predicted_gain=summary(gain), all_realized_gain=summary(y),
                 bins={})
    for low, high in [(-1., 0.), (0., .05), (.05, .15), (.15, 1.01)]:
        mask = (gain >= low) & (gain < high)
        if mask.any():
            stats["bins"][str(low)] = dict(n=int(mask.sum()), predicted=gain[mask].mean(),
                                           observed=y[mask].mean(), repairs=int(sum(y[mask]>0)),
                                           harms=int(sum(y[mask]<0)))
    assert sum(v["n"] for v in stats["bins"].values()) == len(y)
    with (RESULTS/f"{model}-turn{turn}-gain.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["id", "topic", "log_entropy", "reply_tv", "p_harm", "p_same", "p_repair",
                      "score_points", "observed_change", "weight", "entropy_weight"])
        for i, (r, *_) in enumerate(rows):
            out.writerow([r["id"], topics[i], *x[i], *probabilities[i], 100*gain[i], y[i], wa[i], wh[i]])
    return stats, fit(x, y)


if __name__ == "__main__":
    from cohort import dump
    results, params = {}, {}
    for turn in (2, 3):
        for model in ("qwen", "llama"):
            key = f"{model}_turn{turn}"
            result, params[key] = evaluate(model, turn)
            results[key] = result
            print(key, result["accuracy"]["mean"], result["minus_entropy"],
                  result["minus_entropy_only_fit"]["mean"])
    dump(RESULTS / "expected-gain.json", results)
    dump(PARAMS, params)
    print("Illustrative inputs, Qwen turn 2:", score([.9, .1], [[.6,.4,0],[.4,.6,0]], "qwen", 2))
