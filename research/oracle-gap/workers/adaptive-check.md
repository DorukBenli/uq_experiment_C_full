# Retrospective adaptive entropy control

On the 449 complete recorded episodes across 51 topics, select `k = clip(floor(n/3 + 0.5), ceil(n/4), floor(n/2))` episodes by original D_U entropy H. Observe the second-turn reply only on those selected episodes, then rank those k by the entropy of the actual T_U outcome to allocate the remaining `n/2 − k` third-turn slots. The matched static comparator selects the same k and allocates its revisit slots by original H. Ties at the initial cutoff are integrated exactly over all uniformly weighted subsets; ties at the second cutoff receive equal fractional probability. No model scores for an unselected reply enter its priority. Every topic spends exactly 0.5 extra turns on average. The 2-turn endpoint charges both user turns and uses the logged third outcome.

All values below are topic-macro accuracy percentages; deltas are percentage points, with paired 10,000-topic-bootstrap 95% percentile intervals (seed 9421). These are unadjusted, retrospective diagnostics conditional on logged conversations and stored model outputs.

| Reader | adaptive | matched static | adaptive − static [95% CI] | exact-cost joint | adaptive − exact joint [95% CI] |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 82.96 | 82.54 | +0.41 [−0.62, 1.44] | 84.24 | −1.28 [−2.79, 0.21] |
| Qwen3 1.7B | 90.02 | 88.52 | +1.50 [0.34, 2.78] | 89.63 | +0.39 [−2.28, 3.02] |
| Qwen3 4B | 91.08 | 90.21 | +0.87 [−0.02, 1.84] | 92.42 | −1.34 [−3.12, 0.32] |
| Qwen3 8B | 91.35 | 90.33 | +1.03 [0.39, 1.71] | 92.98 | −1.62 [−3.78, 0.40] |
| Qwen2.5 7B | 90.12 | 90.27 | −0.15 [−1.35, 0.99] | 93.42 | −3.30 [−5.31, −1.47] |
| Llama 3.1 8B | 90.20 | 90.05 | +0.15 [−0.70, 0.97] | 91.66 | −1.46 [−3.47, 0.55] |

The saved at-most joint forecast has the same accuracy point estimates and paired differences as exact-cost joint for these six readers, but its mean spend is 0.482, 0.447, 0.484, 0.464, 0.476, and 0.496 turns respectively; it is not an exact-cost match. `adaptive.json` also contains the original history-shared static entropy one- and two-turn plans and all corresponding paired differences and per-topic spend bounds. Comparisons against multiple controls are exploratory; no selection or multiple-testing adjustment is claimed.

**History-consistency limitation:** The matched k-rule uses raw per-episode H, while the saved joint and original static entropy plans average pre-reply scores over identical visible histories. Of 10 duplicated-visible-history groups, the new rule gives nonidentical initial-selection probabilities within 3, 2, 1, 1, 2, and 2 groups for the six readers in table order. Numerical differences can therefore affect this comparator; it should not be portrayed as strictly history-consistent. Differences in second-stage decisions after observing genuinely different logged replies are possible by design. This analysis does not establish feasibility of third questions or actual human user costs and does not identify causal benefit of uncertainty.

Input file hashes are recorded in `study/turns/adaptive.json`. Raw T_U argmax accuracy was independently checked against every saved T_U label. Each topic passed selected-count, probability and exact-spend checks. Synthetic analytic tests checked all-tie uniformity, selection counts, and that changing entropies of unselected cases cannot alter the decision. Two earlier import-path errors in an ad hoc check were corrected by adding the analysis directory before testing; no study result was changed because of those checks.

## Shared-initial-history sensitivity

A sensitivity replaces each original H with its mean across identical visible histories before making either the adaptive or matched-static initial selection. Uniform initial tie handling gives identical marginal initial-selection probabilities to every episode with the same visible history; this is asserted for all groups. It does not force a common realized sample outcome across group members. Second-stage decisions still depend only on selected episodes' observed T_U entropy, and each topic spends exactly 0.5 expected turns.

| Reader | shared-H adaptive − shared-H matched static, pp [95% CI] | shared-H adaptive − exact joint, pp [95% CI] |
|---|---:|---:|
| Qwen3 0.6B | +0.49 [−0.57, 1.52] | −1.32 [−2.84, 0.18] |
| Qwen3 1.7B | +1.56 [0.44, 2.80] | +0.48 [−2.18, 3.08] |
| Qwen3 4B | +0.84 [−0.03, 1.80] | −1.31 [−3.07, 0.35] |
| Qwen3 8B | +1.00 [0.39, 1.68] | −1.59 [−3.73, 0.42] |
| Qwen2.5 7B | −0.25 [−1.41, 0.84] | −3.37 [−5.39, −1.51] |
| Llama 3.1 8B | +0.13 [−0.72, 0.94] | −1.42 [−3.43, 0.59] |

Original raw-H results remain in the same JSON under the original fields. Both versions use the identical `probs` routine and synthetic checks established that changing entropies for unselected episodes leaves the adaptive action unchanged. The sensitivity does not eliminate the broader exploratory and logged-trajectory limitations.
