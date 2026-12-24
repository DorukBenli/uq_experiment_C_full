# Can a change of wording change which ranking wins?

These checks followed the [first review](round-01.md). Both reuse existing data. The original H2 analysis asked whether a mean gain changed. Here the outcome is which of two fixed rankings achieves higher accuracy at the same budget. The paired comparisons are retrospective and the intervals do not cover selection of comparisons or training sets.

## Temporal replay with a fixed ranking

Keep the same 1,608 states from 402 questions per model, the same original trained joint score and JS, the same 50% budget, and the same truthful outputs T. Change only the fallback X that an unselected case receives. Here J is the joint score combining menu features and layer 16. Each state gets a fractional selection weight if the cutoff is tied.

    margin(X) = mean[(w_J − w_JS)(T − X)]
    margin(N) − margin(P) = mean[(w_J − w_JS)(P − N)]

T and X denote state-level accuracies. Truthful responses cancel from the change in the margin. A uniform rise in fallback accuracy also cancels because the two rankings select equal mass. Any movement in the margin therefore depends on *which* responses change where the rankings disagree. This observation requires no assumption about what a probe learned.

The table reports joint minus JS accuracy in percentage points with 95% paired intervals. Positive values favor the joint ranking. All scores used the original wording U. The first four rows also keep the truthful response generated under U.

| Fallback | Llama 3.1 8B | Qwen 2.5 7B |
|---|---:|---:|
| P, “I only know it was one of those two years.” | +5.29 [3.92, 6.69] | +11.41 [9.67, 13.09] |
| N, “I mean either YEAR1 or YEAR2.” | +2.36 [1.00, 3.92] | −2.24 [−3.51, −0.62] |
| D, answer before another question | +1.00 [−0.47, 2.55] | +5.07 [3.42, 6.87] |
| C, generic reminder on P alone | −3.08 [−4.42, −1.52] | +3.82 [2.27, 5.63] |
| Change from P to N | −2.92 [−3.79, −1.90] | −13.65 [−15.08, −11.97] |

On Qwen, both unresolved replies leave the same two years possible. The model sees those years in the previous user turn. The joint ranking wins under P and loses under N. On Llama its margin shrinks but stays positive. Under C, only Llama changes winner. The experiment did not run a generic reminder on T. C is consequently an asymmetric check, with no estimate of a full generic-reminder interaction. Response form, proximity of the dates and length vary together.

When both truthful and unresolved responses are instead taken from the repeated-question arm R, the original frozen rankings give J minus JS of −1.27 [−2.55, −0.06] on Llama and −1.71 [−3.26, 0.00] on Qwen for P. Re-estimating a separate joint predictor on the R development responses yields +1.18 and +0.87. These comparisons answer different questions. The [allocation audit](allocation-audit.md) shows how the rankings distribute their budget across same-string and different-string cases. The [action audit](arms-audit.md) distinguishes D from P.

The [script](frozen-controls.py) uses score thresholds and conditional tie mass to recompute 5,000 paired question bootstrap draws. It checks that T cancels exactly in the N versus P comparison and verifies the U estimates and intervals for both P and D against prior results. The second implementation in [allocation-audit.py](allocation-audit.py) reproduced the N point estimates. [Full numerical results](frozen-controls.json) also include RN, RD and all changes specified in the [plan](revision-plan.md).

## A different check in the existing ClariQ replay

The [initial archive audit](independence-audit.md) found no adequate reply control for independent confirmation. Full text versus literal yes/no can remove facts. In the second exchange, 54 nonidentical answers differ from a canonical yes/no only by capitalization or punctuation under a simple pattern. This subset is already covered by the earlier analysis of formatting and cannot independently confirm the result above.

A separate presentation control is available in the **original reader's** archived outputs, distinct from the separate judge described in the inventory. Each pre-reply and post-reply facet prediction has two candidate menu orders. The task facts and target facet are identical. The [evaluation plan](order-check-plan.md) records the decision rule before the new orientation results were calculated. This is the project's own [ClariQ facet replay](../../clarification-results.md), using existing predictions on 450 second exchanges in 51 topics. These data were already analyzed. This check changes option order, not how an unresolved user replies.

Use the original forecasted Bayes gain and entropy rankings with an expected half budget within topic. These differ from the temporal J and JS rankings. Hold the post-reply choice fixed using its mean probability vector. Change the no-ask choice between the two stored presentations. Average topics equally. All values are gain ranking minus entropy in percentage points. The change is forward minus reverse, with paired Bonferroni-adjusted bounds across six contrasts using 10,000 topic resamples.

| Reader | Original order average | Forward fallback | Reversed fallback | Change [adjusted interval] |
|---|---:|---:|---:|---:|
| Llama | −2.31 | −2.26 | −2.74 | +0.48 [−0.80, 2.39] |
| Qwen | −1.85 | −2.28 | −1.85 | −0.42 [−1.60, 0.00] |

**Neither model met the reversal criterion.** The point estimates favor entropy in both orders. This limits the case for a broader measurement claim. It neither establishes invariance nor addresses a matched repetition intervention. The [computation](order-check.py) uses original score functions and validates the archived probabilities, hashes and case alignment. The [results](order-check.json) include full action accuracies, consistently ordered pre/post sensitivity, and counts of previously corrected errors.

For reproduction, run the scripts in this directory in a separate working copy of the saved artifacts with fresh output paths. All scripts use local records only. They open output files in exclusive mode.
