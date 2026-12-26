# Evaluation of clarification benefit

[Evaluation code](evaluation.py) implements the [Chapter 5 protocol](../../chapter-5-research-plan.md). Inputs are fixed predictions from a single reader, seed and evaluation slice. Keep source, prompt protocol, evidence condition and access to candidate intents explicit in the calling code. Compare like with like. Compute costs separately.

## Calling the evaluator

```python
from evaluation import evaluate, evaluate_replay

methods = {"E3": "pred_e3", "SEA": "specification"}
report = evaluate(frame, methods, seed=20261226, n_boot=1000)
balanced = evaluate(frame, methods, seed=20261226, n_boot=1000, balance_families=True)
comparison = report["paired"]["SEA"]["accuracy"]
```

Pass a list of forecast column names or a mapping from display name to forecast column. Higher values must mean greater predicted benefit. All policies use the same eligible rows. Read `coverage` before interpreting a comparison. Nonfinite or missing predictions and labels remove the row for every method. The report shows missingness by field, the total removed and the group count before and after removal. A comparison with missing rows describes the observed subset. Resolve missing outputs before claiming complete-cohort results. Duplicate trial IDs, missing groups, invalid binary values and inconsistent derived outcomes raise errors. An empty intersection returns `status="empty"`.

QA frames need `family`, `trial`, `same` and [scoring fields](../data/matching-notes.md) from one rule. Those fields are `direct0`, `direct1`, `single0`, `single1`, `direct_accuracy`, `clarified_accuracy`, `gain`, `helps`, `harm` and `known`. Each row is one ambiguous state. Repeated generations, orderings and masks do not create independent families.

## Two ranking questions

- **Benefit AUROC** compares states where mean accuracy improves against states with zero or negative gain. The two possible intents have equal weight.
- **Fixability AUROC** compares corrected and persistent errors among initially wrong intent branches. A state with two initial errors contributes both branches with the same pre-reply score. A state can contain one repair and one harm even at zero net gain.

For each metric a positive ranked higher than a negative earns one, and a tie earns half. The implementation sorts once per method. Within each distinct score it multiplies negative weight by the positive weight strictly above it plus half of tied positive weight. Divide the sum by total positive weight times total negative weight. This gives the same concordance as enumerating all pairs, including tied branches in the same state. The rank statistic has no decision threshold.

## Decision at a half budget

Rank all states in the evaluation slice together. Give states above the cutoff one turn, states below it zero, and the tied group the remaining budget divided by tied mass. Odd counts and ties therefore give an expected policy value. Average direct accuracy plus selection probability times the signed state gain. The four controls ask nobody, ask with probability one half, ask on the best observed half by signed gain, or ask everyone. The hindsight control is an upper bound for the specified budget, including when spending the full budget requires selecting negative gains.

`selected_fixes`, `selected_harms` and `selected_turns` are expected counts in the actual rows. `fix_rate` divides selected repairs by all initially wrong branches. `harm_rate` divides selected harms by all initially correct branches. `accuracy_vs_random` uses the exact random-half expectation. `support` reports raw class counts, distinct groups and weighted denominators. Zero correctly answered substitutions structurally preclude improvement.

The default gives every state weight one. The sensitivity run gives each state the reciprocal of its retained family size, so each family contributes a total weight of one. These weights govern both AUROCs, rates, accuracy, the median, and the half-budget cutoff. With unequal family sizes this can require a different raw number of turns. Report `ask_fraction` and `selected_turns` together.

**Flags above the median** use a strict comparison to the full-slice median for all states and each combination of answer agreement and zero, one or two correct substitutions. An exact half-mass gap uses the midpoint between adjacent values. A tie spanning the middle contributes no above-median flags. For identical scores the half-budget policy selects each state with probability 0.5 and the flag rate is zero.

## Paired uncertainty

Draw as many families as observed, uniformly with replacement, keeping every member of each drawn family. Recompute rankings by their weighted multiplicities, the half-budget cutoff, strict median and all outcomes. Repeat with the same draws across all scores and controls. The output contains the point estimate, 2.5th and 97.5th bootstrap percentiles and `valid_boot` for each statistic. Undefined ratios and one-class AUROCs have JSON null estimates. Undefined replicates are omitted separately for each metric. With fewer than two groups, or zero requested draws, only point estimates are returned.

`paired[name]` gives reference minus comparator in every paired draw, using E3 as the default reference. A positive gain in accuracy favors the reference. A positive difference in harms means more harm from the reference. If the reference is absent no contrasts are computed. Intervals condition on fixed predictions. They exclude model refitting, prompt selection, additional readers and generation seeds as sources of resampling variation.

## Second-exchange replay

`evaluate_replay(frame, methods, seed=20261226, n_boot=1000, reference="E3")` accepts unique `trial`, `topic_id`, binary correctness `pre` and `post`, and aligned pre-reply scores. Average the two option-order forecasts before evaluating. Keep assigned goals and the second exchange out of every forecast.

`allocate_half(scores, topics)` spends half of each topic’s conversation count in expectation and needs only the scores and topic identifiers. Replay accuracy is the mean of topic accuracies. Branch rates use the same topic weights. For comparability with the historical cohort, the two AUROCs pool individual conversations, and `error_selection_rate` counts selected initial mistakes among all initial mistakes. The evaluator resamples complete topics.

After the policy is fixed, `matched_allocation(allocation, topics, pre)` replaces each selection probability by its mean within the topic and initial-correctness stratum. This exactly preserves the expected number of turns given to wrong and right answers in each topic. It computes the randomization expectation without simulation noise. The difference `accuracy_minus_matched` measures extra value after holding error targeting fixed. Its repair and harm contributions sum to that difference. This diagnostic requires initial correctness and is unavailable for live allocation.

## Verification

```shell
python -B -m unittest discover -s research/chapter-5/tests -p test_evaluation.py -v
```

The tests use only synthetic inputs. They compare efficient weighted results against explicit positive-negative pairs and physically repeated family blocks, including paired percentile differences, missing outcomes, score ties, conditional randomization, equal-topic replay and one-class samples. A synthetic local CPU timing with 2,000 states, 35 methods and 1,000 resamples took about 3–4 seconds per weighting scheme. Runtime on other hardware can differ.
