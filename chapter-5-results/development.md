# Development findings from 329 time questions

[Return to the plan](../research/chapter-5-research-plan.md) · [Full results in Colab](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=c6msQIQQ7wIk) · [Tables](tables/primary.csv) · [Frozen comparison](../research/chapter-5/transfer-protocol.md)

**A hidden-state probe can predict gains in this constructed temporal task. Whether it still helps with complete evidence depends on the reader and layer.** The headline comparison uses a frozen model's layer 16, one pre-answer token and a grouped logistic fit. The five output features are next-token entropy, average surprisal of the greedy answer, the negative top-token gap, the letter-balanced probability of asking, and whether an unconstrained greedy answer asks a question. This comparison uses matched supervision on the same rows. Some of these output features require additional inference.

## What was measured

We sampled no extra source questions through augmentation. For every one of 329 questions, two year pairs crossed with four answer assignments and four evidence layouts give 32 labeled rows. Of 10,528 rows, 2,632 retain original year assignments and 7,896 use constructed assignments. Only 5,922 pre-reply chats are distinct. All versions are assigned together to one of five outer folds by 184 linked groups. Fits on the entire development set are reserved for transfer.

For example, a question about NBA three-point shots has year pairs 2006/2013 and 2021/2006. Its answer strings are Reggie Miller and Ray Allen. Each pair has four assignments, including both possible orders of different answers and each answer repeated. If both answers are hidden, the four assignments produce the same input. If just one value is shown, there are two possible inputs. Thus each year pair has 4 + 2 + 2 + 1 = 9 distinct chats. They remain in the same fold. A probe cannot infer which unobserved assignment actually occurred from identical visible text.

The direct response gets scored against two equally likely answers. For the primary outcome, substitute the resolved request and score both possibilities separately. The benefit label is positive when the mean accuracy increases. In the separate dialogue comparison the user provides an additional turn. Intervals resample whole groups 1,000 times for rankings and 2,000 times for treatment contrasts.

## Primary out-of-fold results

| Reader | Improved / tied / worsened | Groups with a gain | E3 benefit AUROC | Output AUROC | Combined AUROC | E3 fixability AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Llama | 2,863 / 6,518 / 1,147 | 172 of 184 | .731 [.712, .757] | .590 | .740 | .765 |
| Qwen | 1,924 / 7,112 / 1,492 | 181 of 184 | .839 [.821, .860] | .569 | .843 | .899 |

The paired AUROC advantage of E3 over these five supervised outputs is .141 [.110, .168] for Llama and .270 [.239, .304] for Qwen. Among initially wrong intent branches, 3,377 of 15,636 were repaired for Llama and 2,143 of 10,854 for Qwen. The same pre-reply prediction covers both branches. The ambiguity probe alone had benefit AUROCs of .477 and .538. The answer-difference probe alone had .594 and .528. [All controls](tables/primary.csv) · [Denominators](tables/primary-support.csv) · [Above-median rates](tables/primary-flags.csv)

| Reader | No follow-up | Random half | Output half | E3 half | Combined half | Always | Hindsight half |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama | 25.74% | 30.58% | 32.56% | 35.04% | 35.47% | 35.41% | 41.52% |
| Qwen | 48.45% | 49.81% | 50.40% | 55.21% | 55.23% | 51.16% | 58.51% |

Compared with random allocation of the same budget, E3 gains 4.47 percentage points [3.80, 5.20] and 5.40 [4.78, 6.15], respectively. Qwen exceeds always asking in this mixture partly because asking can be harmful when the intended record is missing. The frequencies of evidence layouts and constructed assignments here are experimental choices.

## What happens when both records are visible?

![Held-out AUROC by layer and visibility for Llama and Qwen](tables/temporal-layers.png)

| Reader | Layer 8 | Layer 16 | Layer 24 | Final block | Supervised outputs | Next-token entropy |
|---|---:|---:|---:|---:|---:|---:|
| Llama | .590 | .686 | .635 | .585 | .561 | .597 |
| Qwen | .523 | .526 | .804 | .743 | .607 | .643 |

Each entry is the benefit AUROC across 2,632 fully visible rows. Qwen's pooled .839 at layer 16 drops to .526 [.502, .545] when evidence is complete. Layer 24 exceeds layer 16 by .278 [.240, .329] here. For Llama the same difference is −.052 [−.075, −.025]. On just the 658 original assignments with complete records, these layer 16 and 24 values are .529 and .852 for Qwen, and .689 and .659 for Llama. The exploratory layer comparison preserves the planned layer 16 endpoint.

Holding the year pair and question fixed, changing the visible answer strings from matching to different raises Qwen's average E3 prediction by .001 at layer 16 and .346 at layer 24. For Llama those shifts are .134 and .079. With either record hidden, the sets of visible inputs coincide across assignments and averaged predictions coincide. This contrast is consistent with a later representation of answer disagreement in Qwen. It does not identify a causal circuit or establish that the model knows a missing fact. Qwen layer 24 still ranks gains within the visible shared-answer group at .772 and the different-answer group at .662. [Layer comparisons](tables/layer-slices.csv) · [Within-pair contrasts](tables/binding-deltas.csv)

## Turns that add information and turns that repeat the question

These are row-weighted exact-alias accuracies for the 1,316 fully visible rows per answer relation. The reply, naming both years and the reminder are all appended turns.

| Reader and answer relation | Direct | Resolved request | Truthful reply | Both years named | Reminder |
|---|---:|---:|---:|---:|---:|
| Llama, different | 33.5% | 71.0% | 69.1% | 38.8% | 40.7% |
| Llama, shared | 58.3% | 71.3% | 69.8% | 74.1% | 73.3% |
| Qwen, different | 43.6% | 90.3% | 87.3% | 43.8% | 45.5% |
| Qwen, shared | 85.5% | 90.2% | 88.8% | 80.6% | 72.3% |

Giving each family equal weight instead, the truthful reply beats naming both years by 30.89 points [26.76, 34.90] for Llama and 46.33 [44.31, 48.34] for Qwen on different answers. The effect is smaller for shared answers by 37.43 [33.79, 41.04] and 38.49 [35.53, 41.38] points. [All arm contrasts](tables/temporal-arms.csv)

**Scoring matters.** On fully visible shared-answer cases the sign of Llama's reply effect changes when harmless formatting is accepted. We reviewed a shuffled deck of 999 distinct response, question, intended reading and alias combinations. It covered all 895 disputes in that slice, with other strata and sampled agreements mixed in. The deck withheld model and arm labels. A deterministic rule handled 639 equivalent strings. AI interpretation handled the rest. Equal response and key texts were considered together while keeping year-specific exceptions. This is an adjudication sensitivity without independent human ratings.

| Rule | Llama benefit rows | Llama reply minus naming both | Qwen benefit rows | Qwen reply minus naming both |
|---|---:|---:|---:|---:|
| Exact alias | 318 | −6.54 pp | 120 | +7.84 pp |
| Typography and trailing punctuation | 125 | +6.13 pp | 120 | +8.01 pp |
| Blinded adjudication | 137 | +6.16 pp | 122 | +7.95 pp |
| Historical loose matcher | 132 | +5.95 pp | 117 | +7.43 pp |

The counts concern substitution, while the paired effect concerns an appended reply. Using the frozen layer 16 predictions with typography-normalized outcomes on all development rows gives benefit AUROCs .700 and .839, compared with .578 and .568 for supervised outputs. On strict appended replies the corresponding E3 values are .717 and .843, falling to .662 and .496 on fully visible rows. The original December 21 cases are still missing. This analysis cannot diagnose their individual causes. [Review decisions](../research/chapter-5/data/temporal_review.json) · [Paired outcomes](tables/dispute-sensitivity.csv) · [Sensitivity intervals](tables/sensitivity.csv)

**Missing records.** Across the 2,632 distinct partially visible chats, when asked about the hidden year, Qwen returned the literal placeholder on 1,009 occasions and Llama on 238. In 932 and 126 of those respective cases, the direct answer had copied the visible value. This makes placeholder copying a plausible contributor to losses on shared answers. The separate omission analysis removes the hidden row entirely.

## Scope

These are internal estimates on previously studied questions. One family can contribute both a gain and a harm. No cell has more than 184 independent development groups. The 39,151 distinct generations per reader include the resolved and additional dialogue controls. Peak allocated memory was 19.42 GiB for Llama and 17.78 GiB for Qwen. The 32-token limit was reached in 572 and 136 responses. All remain in the analysis. See [costs](tables/greedy-costs.csv), [knowledge strata](tables/knowledge.csv) and [the transfer protocol](../research/chapter-5/transfer-protocol.md).
