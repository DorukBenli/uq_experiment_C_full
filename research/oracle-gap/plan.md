# Which conversations should receive a second clarification?

Internal protocol for EMNLP Main, 24 December 2026. Set before any new study outcomes were examined by the coordinator. Freeze the reader revisions, input manifests, exact prompts and analysis implementation before unblinding. This iteration follows the [first Main review](../ask-again-uncertainty/reviews/round-01.md) and [proposed test](../ask-again-uncertainty/reviews/next-test.md). The [decision record](decisions.md) distinguishes new measurements from reused material.

## Questions and scope

1. **Primary test.** Does the choice between two fixed question rankings reverse when a reader gets a different instruction for answering without another user turn? A general increase in answer accuracy is insufficient. The test asks whether the change differs on the cases where the rankings spend their budgets differently.
2. **Secondary objective.** Can a predictor trained on other topics select questions that recover more of the attainable hindsight gain than prior entropy? Separate better allocation at fixed reader endpoints from an improved answer when no question is asked.
3. **Secondary comparisons.** Estimate how those results differ by reader, prompt and available information. No monotone scaling law or general policy improvement is assumed.

The original SituatedQA decision score failed its locked superiority test. The later fresh-ID study identified a prompt-dependent change in the measured benefit of scripted replies. The strongest fixed-ranking reversals were retrospective and depended on the reader and control. This study uses human exchanges and an existing facet-identification decision off the four-row scaffold. It does not revise either earlier result.

## Cohort and unit

Use the [original ClariQ replay](../clarification-results.md) and [selection code](../reply-value/code/prepare.py), revision `46885a544581a0af8aff0681d29e4971807e2912`. The pinned records at `research/reply-value/local-data/records.jsonl` have SHA-256 `7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788`. Of 499 human-generated records, the original process removed 19 with only one facet and 30 repeated exchanges. Preserve all 450 retained episodes over 51 topics with two to eight candidates. There are 427 distinct visible histories through the proposed second question. The prior 449 third exchanges involve the same topics.

The target is the assigned facet ID. This is the project's existing replay endpoint, separate from an official benchmark score. Role-play replies can be vague, misleading or inconsistent with an assigned goal. Supply no privileged interpretation of them. Keep both successful and harmful clarifications and handle all predetermined cases irrespective of correctness. Check unique row IDs, topic menus, assigned facet membership, dialogue fields and joins. Audit duplicate requests across topics before any claim of generalization. No semantic-equivalence or human-utility claim is planned without a separate validated measurement. Document data provenance and redistribution limits.

**Independence.** The source topics and some older readers' results are already known. The new reader × cue outcomes are prospective measurements within this cohort. The sample is the full fixed available population of eligible episodes. There is no new-topic test set, no outcome-dependent sample extension, and no assurance of independence from pretraining. Each topic is held out for learned prediction and is the unit of uncertainty. The 51 clusters limit precision. Reader sizes reuse those same clusters.

## Reader and inputs

Primary reader is `Qwen/Qwen3-4B`, standard checkpoint, non-thinking chat mode. Planned size checks are `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-8B` in the same mode. If available, include the original Llama-3.1-8B-Instruct reader as a cross-family check. Pin each actual commit before running. Report unavailable models and failed runs. Do not replace the primary reader based on observed results. The size comparisons are descriptive. Architecture, calibration and tokenizer choices can also vary.

Use the [second-turn reader](../reply-value/gpu/matched2.py) as the prompt reference. Keep the same initial instruction, dialogue field labels, facet text, original hashed option order and its reversal. For each orientation sum logit mass over the bare and space-prefixed single-token versions of each valid option letter, counting each token once. Normalize over available letters, restore facet-ID order, average probabilities arithmetically and choose the maximum, with exact ties resolved by smallest lexicographic facet ID. Validate tokenizer coverage, conditional normalization, menu mass and option alignment. Keep both orientations and token counts. Compare orientations separately as a sensitivity check. Use the same choice rule for all experimental arms.

| View | Dialogue shown to the reader | Use |
|---|---|---|
| D | Request, first clarification and first reply | Direct action before q2, under U, R and C |
| T | D plus the logged second question and its actual reply | Ask action under U, R and C |
| Q | D plus the proposed second question without an answer | Pre-reply predictor input under U |
| Y, N | D plus the second question and a simulated Yes or No | Hypothetical pre-reply reader under U |

U is the original wording. R appends `Original request: ` plus the unchanged request before the final answer cue. C inserts `Original request: Please use the information in this conversation.` at that same position. Both actions receive all three versions. Position is matched. Token length is measured and can differ. The repeat uses information already present. Its whole wording, timing and length change together. No assertion of exact token matching, a unique mechanism or a uniquely effective reminder follows from this design.

Use a separate [three-category forecast](../reply-value/gpu/channel_v2.py) for each hypothetical facet based only on request, q1, a1, q2 and that option's text. Normalize and average the two category orders for Yes, No and other contentful response. The three-way forecast is a coarsening of a full reply. Keep all conditional probabilities and input hashes. Training-only labels, IDs, option keys, observed a2, future turns and any features of T must be excluded from predictor inputs. IDs are only for alignment and grouping. Q2 is a proposed known question at selection time. This is not a question-generation task.

## Fixed rankings and primary endpoint

Let p be the order-averaged D_U distribution, cᵢ the category probabilities given hypothetical facet i and H natural-log entropy. The [reference decision score](../reply-value/code/scores.py) and comparator are

    H(p) = −sum_i p_i log p_i
    B(p,c) = sum_r max_i (p_i c_ir) − max_i p_i.

Clip numerical zeros as in the reference code. Record exact zeros and fractionally weighted cutoff ties. B uses a hypothetical Bayes reader after the coarsened reply. Neither a correct posterior nor a Bayes-optimal response model is assumed. Both H and B remain fixed across the altered fallback and response arms.

Within each topic, rank high scores first. Allocate exactly half the topic's episodes in expectation, assigning equal fractions to all tied cases at the boundary. Never break a tie by row or label order. Let angle brackets denote the mean of topic means. Let D_z and T_z denote 0/1 assigned-facet correctness under cue z. For allocation weights w,

    V(w,d,t) = ⟨D_d + w (T_t − D_d)⟩
    M(d) = V(w_B,d,U) − V(w_H,d,U)
    L = M(R) − M(U) = ⟨(w_B − w_H)(D_U − D_R)⟩.

The same logged reply is used whenever a question is allocated. T_U cancels from L. The equal per-topic budget cancels any constant improvement shared by all cases within a topic. Check that identity to numerical precision. Report absolute arm and policy values, opposing selection mass (half the mean absolute weight difference), topics with distinct choices, benefit and harm counts and contributions on the cases selected differently. For transparency give M(C) and all nine D-by-T policy combinations without selecting a favored contrast.

**Decision.** Qwen3-4B has one compound primary hypothesis. A reversal requires opposite signs for M(U) and M(R), with simultaneous intervals excluding zero on opposite sides and an interval for L excluding zero in the corresponding direction. Otherwise the reversal hypothesis fails its test. Report supported changes without a reversal separately. Use 10,000 paired whole-topic resamples, seed 9421, with each topic sampled with replacement and kept intact across readers and arms. Use percentile endpoints 0.05/6 and 1−0.05/6 for each of these three comparisons. Ties in the original within-topic allocation are preserved in every copy of that topic. No switch of primary reader, budget, comparison, direction or reference is allowed after outcome inspection.

For the generic-control sensitivity, report M(R)−M(C) and the paired fully crossed interaction ⟨(T_R−D_R)−(T_C−D_C)⟩. These are secondary. Require both corresponding two-sided 97.5% intervals to exclude zero before asserting a differential effect on both ranking and mean benefit compared with this particular generic cue. No matching beyond what was actually implemented is implied. Include ⟨T_z⟩, ⟨D_z⟩ and signed T_z−D_z components for all three z, never just a combined gain. A decreased gain from worse T does not establish better direct answers.

## Reducing regret

For each fixed endpoint pair, the hindsight oracle ranks the realized signed change T_t−D_d, including harms, with the identical half budget. Report direct-only, ask-all, random half, H, B, learned and oracle accuracy. Ask-all and direct-only are reference levels with different budgets. Report headroom O−random, absolute regret O−V, and the percentage of headroom recovered (V−random)/(O−random) when the denominator is positive. Retain negative recovery and flag negligible denominators. Absolute paired differences are the basis of interpretation.

As an additional upper bound for a policy consistent with the recorded visible histories, group episodes within topic by the exact displayed request, q1, a1, q2 and ordered menu. Rank groups by empirical mean signed change, using their episode masses and splitting the final group fractionally. This oracle also uses hindsight. It distinguishes inconsistency across indistinguishable episodes from opportunities available to a consistent decision. Check that it never exceeds the episode oracle. Avoid giving repeated visible prompts distinct learned scores on the basis of IDs or batch noise. Record repeated-prompt variation and evaluate shared scores as a sensitivity if it occurs.

**Fixed secondary predictor.** For each reader, fit an independent ridge predictor of T_U−D_U. For every held-out topic train on the other 50 only. Fit preprocessing, centering, vocabulary and labels using training rows only. The primary learned comparison uses an equal average of two normalized linear kernels, one on standardized scalar features and one on the mean of the two order-specific last-prefix midpoint hidden vectors of D_U. Center each feature block on its training mean, normalize its Gram matrix by its mean training diagonal with a small floor, and use ridge penalty 1 with an unpenalized intercept. No hyperparameter search, layer selection, test-topic adaptation or pooling across reader sizes. Retain per-case out-of-topic predictions and fold identities.

Scalar inputs fixed before outcome analysis cover H, B, answer–reply mutual information, forecasted gain from the hypothetical Y/N reader with direct fallback on other, 1−max p, 1−sum p², second minus first probability, marginal and conditional reply entropies, D_U orientation disagreement, pairwise and three-way JS of direct cues, direct decision switches and total-variation shifts, entropy of the cue mixture, Q entropy, Q uncertainty and shift, and confidence gains estimated from Y/N with each direct cue supplying the prior and fallback. The implementation must disclose exact transformations and avoid including a duplicated feature under another name. Include simple margin, channel and entropy baselines, separate scalar and hidden kernels, an ablation without R/C features, a train-only lexical baseline and a train-only label permutation control. Record any unavailable ablation as missing.

The scalar block also includes the [spherical information gain](../reply-value/code/spherical.py) with order two. This differs from the prior Gini impurity 1−sum p². A separate lexicographic B-then-H baseline uses H only to resolve exact B ties.

The learned comparison is V(joint,U,U)−V(H,U,U). This equals the reduction in regret to the same oracle. Report the simpler competitors on the same folds, their cost, and paired 95% topic intervals. These intervals describe variation conditional on fitted out-of-topic predictions. They do not include dependence from overlapping training folds. No independent superiority or generalization claim will rely solely on those intervals. Any refitting or added model after inspecting outcomes is exploratory.

**Changed fallback.** Let D_E select the largest component of the arithmetic average of the three aligned direct probability vectors, using the same tie rule. This costs extra reader passes and uses no additional user response. Hold T_U and each stored ranking fixed when evaluating D_E. Report V, recomputed oracle O_E, the change in accuracy and the change in regret separately. An apparent gap reduction due only to a lower attainable ceiling is not an improvement. A higher ceiling requires O_E > O_U. Also consider the fixed D_R and D_C actions separately. Never choose the best cue retrospectively for each test case.

## Execution and stopping

Use one already authorized Colab runtime, serialized through the parent operator. Append a new study section to the same notebook. Preserve old inputs, cells, outputs and earlier reports. Work only in this project and fresh run-specific runtime directories. No new paid services. Before full jobs, validate data and input isolation, toy cases with ties, negative gains, overlapping histories and known oracle bounds, checkpoint pins, tokenization, orientation alignment, non-thinking mode, and a small pilot for execution integrity. Avoid inspecting study performance before the lock. Record any overlap of smoke fixtures and study inputs.

Priority is the full primary reader, then the three additional sizes and a cross-family comparison subject to available GPU time and storage. Do not scale or stop based on favorable outcomes. Retain failures and unavailable readers in the registry, along with hashes, runtime versions, prompts, row-level forecast and endpoint records, resource use and independent arithmetic checks. The historical episode exclusions, known prior exposure and any unfulfilled controls remain visible to review. Submit the complete evidence to a fresh independent EMNLP Main reviewer. No readiness claim follows from running the protocol.
