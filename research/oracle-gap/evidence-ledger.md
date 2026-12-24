# Evidence ledger for ClariQ allocation

Working evidence for independent review, 24 December 2026. [Methods and estimands](methodology.md) · [Original plan](plan.md) · [Model and analysis lock](lock.md) · [Experiment registry](study/registry.jsonl)

**Scope decision.** The locked Qwen3-4B ranking reversal failed. The best supported extension measures how much extra accuracy becomes available when the same turn allowance can cover a second logged follow-up in some conversations. Hindsight improves more than the predictor on every reader. The absolute distance to hindsight therefore grows. On the primary reader, the interval for the learned depth gain includes zero even after matching expected spending. This is an exploratory account of logged outcomes and allocation limits. It does not establish a superior uncertainty metric, a transferable policy or a change in human utility.

All accuracy levels below are percentages. Differences and interval endpoints are percentage points. Means give each of the 51 topics equal weight. Intervals use paired whole-topic resampling. The primary simultaneous procedure and generic-control family are identified separately. Remaining intervals are nominal 95% intervals, conditional on saved predictions where fitting is involved. Each additional reader reuses the topics.

## 1. Fixed-ranking test on all 450 episodes

The [six reader summaries](study/main/) and [primary table](study/figures/table-2.csv) compare the predicted value of a three-category reply channel B with entropy H under the same half budget. The same T_U endpoint and allocations are used for both fallback prompts. M is B policy accuracy minus H policy accuracy. L is the change in M when repeating the request. Intervals use the three-comparison simultaneous procedure.

| Reader | Original M(U) | Repeat M(R) | L | Zero B rows |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | −2.32 [−3.99, −0.79] | −2.38 [−4.11, −0.77] | −0.06 [−0.52, +0.45] | 385 |
| Qwen3-1.7B | −0.90 [−2.40, +0.64] | −1.10 [−3.11, +1.03] | −0.19 [−1.27, +1.10] | 391 |
| **Qwen3-4B** | **−1.49 [−3.34, +0.29]** | **−2.43 [−4.56, −0.43]** | **−0.95 [−2.49, +0.30]** | **415** |
| Qwen3-8B | −1.63 [−3.34, −0.02] | −1.85 [−3.61, −0.17] | −0.22 [−0.87, 0.00] | 399 |
| Qwen2.5-7B | −1.55 [−3.46, +0.18] | −2.14 [−3.95, −0.52] | −0.59 [−2.06, 0.00] | 397 |
| Llama-3.1-8B | −2.52 [−4.78, −0.56] | −4.06 [−6.31, −2.07] | −1.53 [−2.92, −0.44] | 422 |

**Failed primary.** All six point estimates favor entropy in both conditions. Llama shows a larger negative margin under repetition while retaining the same winner. On [4B](study/main/q3_4.json), the rankings move 20.37 percentage points of selection probability mass and differ in 50 topics. Only 19 rows contribute nonzero terms to the paired change. Six contribute +0.52 points and 13 contribute −1.47. The failed test leaves room for meaningful changes in margins.

**Cue controls.** At 4B the direct and logged-reply accuracies are 82.80 and 92.26 under U, 78.04 and 89.16 under R, and 82.59 and 91.85 under C. Thus the same-wording gains are +9.46, +11.12 and +9.26. Repetition lowers both component accuracies. The larger signed gain partly reflects deterioration of the fallback. M(R)−M(C) is −0.70 [−1.97, +0.37] and the crossed gain interaction is +1.86 [−0.34, +4.42] using the two 97.5% intervals. The generic-control criterion fails. Median D prompt lengths are 146, 156 and 157 tokens for U, R and C. No isolated repetition mechanism is identified. The [component table](study/figures/table-4.csv) covers all readers.

**Ties matter.** The 4B channel score is zero on 415 of 450 rows under the numerical convention in [core.py](analysis/core.py). Breaking B ties with H gives 90.59, only −0.07 [−0.21, 0.00] versus H. Across readers that difference ranges from −0.18 to +0.07 points. These results apply to this coarse forecast and tie rule. They do not test the optimal value of an actual free-text reply. Averaging identical histories changes 4B B accuracy by +0.07 and H by −0.03 points. The joint predictor already shares predictions within these histories.

## 2. Can a ranking close the original gap?

[Paired policy estimates](study/main/) · [Overview](study/figures/table-1.csv) · [Text, risk and peers](study/figures/table-3.csv) · [Changed fallback](study/figures/table-5.csv)

| Reader | Random half | H | Text ridge | Joint ridge | Joint minus H | History bound | Episode bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 79.44 | 82.50 | 79.79 | 82.95 | +0.45 [−1.23, +2.01] | 87.82 | 88.19 |
| Qwen3-1.7B | 85.70 | 87.63 | 87.08 | 88.51 | +0.89 [−0.55, +2.33] | 91.94 | 92.54 |
| **Qwen3-4B** | 87.53 | 90.66 | 89.66 | 91.09 | +0.43 [−1.63, +2.25] | 93.71 | 94.31 |
| Qwen3-8B | 87.58 | 90.48 | 91.44 | 91.71 | +1.23 [−0.08, +2.67] | 93.46 | 94.06 |
| Qwen2.5-7B | 87.30 | 90.14 | 90.73 | 91.29 | +1.15 [−0.19, +2.69] | 93.29 | 93.63 |
| Llama-3.1-8B | 86.77 | 89.49 | 89.87 | 90.39 | +0.89 [−0.47, +2.29] | 92.26 | 92.80 |

**Secondary prediction.** On 4B, revealing every second exchange repairs 59 errors and introduces 10 errors, counted over rows. At half budget the joint policy gains +3.56 [+2.01, +5.02] over random and retains 3.22 [1.59, 5.24] points of episode regret. It recovers 52.48% of the random-to-oracle difference, versus 46.21% for entropy. The paired gain over H remains uncertain on every reader.

**Specificity checks.** The 4B hidden-only policy reaches 91.39 and a direct-error target reaches 91.18. The scalar block reaches 89.44. Train-only text ridge is −1.43 [−3.21, +0.58] relative to joint on 4B and −0.28 [−1.74, +1.36] on 8B. The 8B text score exceeds entropy. Three shuffled-label controls reach 87.68, 88.55 and 86.66 on 4B. No unique advantage of combining features or predicting signed gains is established. At 4B the joint-minus-H point difference changes sign across both budgets and menu orientations. At 25% the accuracies are 90.06 versus 89.14 and at 75% they are 91.68 versus 92.45. With frozen rankings, the original display order gives 89.55 versus 88.88 and the reverse gives 90.18 versus 90.24.

**Changing the reader.** The 4B U/R/C direct mixture scores 81.54 as a standalone fallback. Paired with T_U it changes neither joint accuracy nor the 94.31 episode ceiling. Mixing both actions reduces joint accuracy by 0.48 and its ceiling by 0.56. The apparent 0.08 reduction in regret comes with lower accuracy. A [six-reader mixture](study/figures/table-6.csv) gives an episode ceiling of 93.57, −0.74 [−1.71, +0.08] versus 4B. Mixing all three cues and six readers gives 93.26, −1.05 [−2.01, −0.25]. The [peer comparison](study/main/peer-results.json) improves substantially over H on 0.6B using peer error, +2.70 [+0.85, +4.74], but gives −0.12 [−1.97, +1.42] on 4B. This additional compute provides no consistent remedy.

## 3. Allowing two follow-ups on 449 complete episodes

The [depth results](study/turns/turns.json) use proportions. Tables here multiply accuracies and contrasts by 100. Each topic has **at most** 0.5 expected additional turns per episode. The forecast chooses all actions before either new reply. The first column counts rows wrong on D and T but correct on T3. One-turn and two-turn bounds use the same eligible episodes and cap.

| Reader | Only repaired at depth two | Episode bound, one → two | Episode increase | History increase | Forecast gap to episode bound, one → two |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 26 | 88.18 → 92.75 | +4.57 [+2.91, +6.35] | +3.92 [+2.35, +5.63] | 5.28 → 8.51 |
| Qwen3-1.7B | 22 | 92.52 → 96.81 | +4.29 [+2.60, +6.16] | +3.72 [+2.17, +5.46] | 4.52 → 7.18 |
| **Qwen3-4B** | 19 | 94.30 → 97.56 | +3.27 [+1.90, +4.82] | +2.72 [+1.43, +4.19] | 3.27 → 5.14 |
| Qwen3-8B | 19 | 94.05 → 97.72 | +3.67 [+2.09, +5.45] | +3.26 [+1.77, +4.94] | 2.29 → 4.74 |
| Qwen2.5-7B | 20 | 93.62 → 97.31 | +3.69 [+2.09, +5.52] | +2.88 [+1.56, +4.38] | 2.55 → 3.89 |
| Llama-3.1-8B | 19 | 92.78 → 96.43 | +3.65 [+2.05, +5.43] | +3.01 [+1.55, +4.65] | 2.11 → 4.77 |

The expanded optimum cannot be smaller by construction. The empirical result is its magnitude under a two-unit charge and shared visible histories. On 4B the 19 additional repairable episodes span 16 topics. The history bound rises from 93.75 to 96.47. Letting the one-turn episode oracle spend less than half changes its value by zero on all six readers. The 4B episode oracle actually spends 0.114 and 0.180 turns per case for the two action sets. Limited knowledge of which cases benefit is an important constraint even when the cap is slack in hindsight.

| Reader | Forecast under cap, one → two | Actual expected turns | Forecast increase | Increase at exactly 0.5 turns |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 82.90 → 84.24 | 0.439 → 0.482 | +1.34 [−0.10, +2.85] | +1.25 [−0.16, +2.72] |
| Qwen3-1.7B | 88.00 → 89.63 | 0.406 → 0.447 | +1.63 [−0.29, +3.73] | +1.36 [−0.61, +3.49] |
| **Qwen3-4B** | 91.02 → 92.42 | 0.459 → 0.484 | +1.40 [−0.24, +3.34] | +1.29 [−0.35, +3.24] |
| Qwen3-8B | 91.76 → 92.98 | 0.429 → 0.464 | +1.22 [+0.17, +2.41] | +1.22 [+0.17, +2.41] |
| Qwen2.5-7B | 91.07 → 93.42 | 0.433 → 0.476 | +2.35 [+0.99, +3.86] | +2.09 [+0.82, +3.55] |
| Llama-3.1-8B | 90.68 → 91.66 | 0.462 → 0.496 | +0.98 [−0.23, +2.32] | +1.23 [−0.08, +2.63] |

**Allocation accounting.** The [4B allocations](study/turns/q3_4-allocations.csv) put 61.09% of probability on answering now, 29.46% on one additional exchange and 9.45% on two. Against D, the one-turn forecast repairs 9.45 points and harms 1.30. The expanded forecast repairs 10.27 and harms 0.73. The change in topic accuracy is positive in eight topics, negative in three and zero in 40 to numerical tolerance. The 4B direct reference is 82.87. Random half at one turn gives 87.56 and random quarter at two gives 85.71. Simply buying more depth per selected episode can lose accuracy.

**Matched spending.** The [exact-budget controls](study/turns/depth.json) show the same two-turn accuracy to displayed precision under the cap and exact spending for all readers. Spending probabilities differ. The 4B one-turn exact policy gives 91.13. At exactly half a turn its two-turn alternative beats one-turn entropy by +1.74 [−0.28, +3.78] and the rule selected from 15 simple candidates by +2.23 [+0.25, +4.24]. The selected rule actually scores 90.19 against 90.68 for fixed one-turn entropy. The selected rule is stronger on 1.7B, where the two-turn joint policy minus the selected rule is −0.37 [−2.75, +2.02].

## 4. Competing explanations and sensitivity

These comparisons were added during exploration. The [two-output ablations](study/turns/ablations.json) use the same upper cap as the main depth predictor. The [adaptive rule](study/turns/adaptive.json) shares first-stage entropy within identical histories and uses the observed first extra reply to allocate revisits. Compare it to joint at exactly half a turn. The [split ranges](study/turns/splits.json) use ten alternative five-fold topic partitions and report the joint cap gain from adding depth.

| Reader | Scalar only | Hidden only | Text only | Joint | Adaptive entropy | Adaptive minus exact joint | Five-fold gain range |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 83.78 | 82.52 | 80.12 | 84.24 | 82.92 | −1.32 [−2.84, +0.18] | +0.10 to +1.83 |
| Qwen3-1.7B | 87.80 | 89.28 | 86.80 | 89.63 | 90.11 | +0.48 [−2.18, +3.08] | +0.83 to +2.78 |
| **Qwen3-4B** | 90.18 | 93.13 | 89.61 | 92.42 | 91.11 | −1.31 [−3.07, +0.35] | −0.34 to +1.34 |
| Qwen3-8B | 88.45 | 93.05 | 91.62 | 92.98 | 91.39 | −1.59 [−3.73, +0.42] | +0.25 to +1.88 |
| Qwen2.5-7B | 90.46 | 92.05 | 91.17 | 93.42 | 90.05 | −3.37 [−5.39, −1.51] | +1.13 to +2.59 |
| Llama-3.1-8B | 89.57 | 91.84 | 90.68 | 91.66 | 90.24 | −1.42 [−3.43, +0.59] | −0.07 to +1.02 |

At 4B the hidden-only comparison with joint is +0.71 [−0.62, +2.15]. Text is −2.81 [−4.76, −0.98], but on 8B it is −1.36 [−3.36, +0.75]. Revisiting by updated entropy compared to the matched static rule gives +0.84 [−0.03, +1.80] on 4B and +1.00 [+0.39, +1.68] on 8B. Qwen2.5 gives the strongest joint contrast with adaptive entropy. It remains a secondary reader. Nine of ten alternative splits have positive joint depth gains on 4B, with median +0.90. These are overlapping sensitivity runs. Favorable intervals in individual rows do not confer confirmatory status on this analysis.

## 5. Verification and remaining questions

* **Files and scoring.** All 63 entries across seven raw hash manifests matched their archived files. All 17 [initial analysis digests](analysis/initial-lock.json) match after LF normalization. The two passes use the same pinned revision, chat template, letter tokens, precision and batch size per reader. The full [input audit](data/replay-audit.json) matches the restored records. Recomputing the six D/T cue outcomes per row and the 449 third endpoints per reader from aligned order probabilities reproduced the labels.
* **Independent arithmetic.** Reconstructed the primary simultaneous intervals from saved per-row scores and outcomes for every reader. The separate [original comparison checker](analysis/independent.py) agrees on both rankings and both oracle levels for all nine action pairs per reader. Direct counts reproduce the depth episode bounds. Recomputing the ten main depth policies from their action probabilities reproduced topic budgets, accuracy and percentile intervals. The [independent linear-program check](analysis/check_turns.py) passed for all six readers, including history constraints and paired contrasts. This verifies the saved calculations. It does not validate the assigned intents or provide an independent population.
* **Earlier objections.** The [first review](../ask-again-uncertainty/reviews/round-01.md) asked whether a prompt change altered a consequential policy choice away from the temporal scaffold. ClariQ supplies a different decision with actual logged question costs and the missing crossed generic control. The foreseen reversal fails. The earlier score failure, eligibility-dependent reversal and absence of direct semantic validation remain in force. The depth cohort shares the same topics and does not repair those failures.
* **Contribution boundary.** The [prior-work comparison](literature-review.md) already identifies uncertainty ranking, downstream information value, selective prediction, probes and budgeted decisions as established ideas. What this replay quantifies is the gap between extra repairs obtainable with hindsight and their forecastability when a further exchange costs another turn. A broad policy claim needs a separately locked test on untouched topics, an endpoint validated against intended user goals, explicit costs and a competitive adaptive policy. No successful result on those criteria is recorded here.

## 6. Fresh-data screen and next decision

**No eligible unused topic appeared in the local screen.** Both ClariQ source tables identified by the [cohort builder](../reply-value/code/prepare.py) cover the same 61 topics. The current replay includes all 51 having two or more facets. The remaining ten supply the 19 excluded single-facet cases. A reader forced to choose the only listed facet cannot gain accuracy from another turn. The [earlier inventory](../ask-again-uncertainty/reviews/independence-audit.md) also identifies the repeated ClariQ projects, the temporal scaffold, and [MultiWOZ extracts](../../pipeline/pretoken-steering/reclarification/followup_audit/multiwoz-audit.md). The latter include opening exchanges with constructed goals and a small natural property audit. These saved extracts do not establish an untouched sample of comparable, multi-exchange intent decisions.

**Exclusion sensitivity.** The other 30 excluded records share the request, assigned facet and first two exchanges with retained records. They make 30 pairs across 16 already included topics. All 30 have different third answers, and 19 also have different third questions. Thus 479 complete labeled paths exist among the multifacet topics before prefix deduplication. The main depth estimates use 449, following the original first-occurrence rule. A bounded sensitivity test could keep the forecast and allocations fixed and replace the two-turn outcome in these 30 cases with the alternate outcome or the within-pair average. Each original prefix would retain the same weight. Such a test would quantify path dependence in the archived sample. It cannot add independent topics or justify treating any alternate continuation as a reply under an unobserved intervention.

**Decision for another iteration.** Further tuning on the same six readers cannot resolve the missing independent population or establish the meaning of a logged facet for a real user. A defensible new test would freeze an exact-budget depth policy and a competitive adaptive comparison before collecting unseen topics. Define eligibility independently of success, validate goals without showing reader outputs and preserve incomplete trajectories in a missingness analysis. The across-topic standard deviation of the 4B cap contrast is 6.59 points. As a rough planning calculation only, a normal approximation for a two-sided 5% test at 80% power gives about 341 independent topics for a one-point difference if this variability holds. This estimate concerns the observed cap contrast. A new primary comparator, topic distribution, refitting scheme or multiple testing plan needs its own precision calculation. The present evidence supports a descriptive study of depth and hindsight, with the original negative test retained.

## 7. Round 2 decision and bounded follow-up

The [independent Main review](reviews/round-02.md) returned **REJECT_RETHINK** with high confidence. It recovered the locked estimates and verified the depth arithmetic. It found the failed reversal and the increase in the logged hindsight bound supportable within their stated limits. Neither finding met the requested Main contribution threshold. The [closing audit plan](reviews/audit-plan.md) targets interpretation and reproducibility. Its proposed measurements are separate from the evidence above.

| Review issue | Status at the decision | Implication |
|---|---|---|
| R2-001, fixed ranking | Blocking | No reversal or tested equivalence. The channel score ties on most rows. A fresh decision test needs a competitive ordering and disjoint evidence. |
| R2-002, depth | Blocking | The extra repairs are measurable. An expanded action set guarantees a nondecreasing optimum. A new consequential claim needs independent validation. |
| R2-003, endpoint | Limited to literal replay | Q and Q3 ablations can distinguish prompt increments on the same paths. They cannot validate semantic usefulness or actual interaction costs. |
| R2-004, prediction | Conditional description only | Shared topics, overlapping fits, extra model calls and inconclusive practical comparisons preclude a general policy advantage. |
| R2-005, history consistency | Partial | Section 4 uses shared initial adaptive scores. Recompute all three locked contrasts after averaging H and B within identical visible histories and preserve the raw table. |
| R2-006, reproducibility | Local checks passed, release unresolved | Complete the command and input inventory for retrospective analyses. Verify source permissions before any distribution. |

No repeat formal review is warranted on the same archive alone. An audit of question text or of the excluded continuations can clarify what the ceiling measures. It cannot supply the missing independent test.

## 8. Closing audit findings

| Claim | Status | Evidence |
|---|---|---|
| A final question alone suffices for most of the 19 incremental 4B repairs | Contradicted | Zero of the 19 are correct in that view. One separate repair appears only with the question. [paths-q3_4](study/turns/paths.json) |
| The archived 4B forecast gains 1.68 pp from restoring the last reply at its selected weights | Supported for this text contrast | [Paired decomposition and intervals](reviews/round-02-response.md). Overall two-versus-one gain is 1.40 pp. |
| The six forecasts are uniformly insensitive to alternate continuations | Contradicted | The 1.7B average changes by 0.12 pp. There are only 30 paired continuations. [Paths](study/turns/paths.csv) |
| Identical inputs give bitwise invariant scores across batches and environments | Contradicted | Eleven repeated full decisions change on three readers, and two helper allocations differ between environments. [Verification](reviews/round-02-response.md#cross-environment-verification) |
| Shared visible histories produce a reversal | Contradicted for these readers | [Simultaneous sensitivity](study/main/history-check.json) |
| The evidence establishes a deployable predictive advantage | Unsupported | [Review](reviews/round-02.md), [closing status](status.md) |
