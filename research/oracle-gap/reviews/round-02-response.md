# What the second review changed

[Independent Main review](round-02.md) · [Audit plan](audit-plan.md) · [Closing status](../status.md)

The internal verdict remains **REJECT_RETHINK**. This response records work performed after the verdict. The reviewer has not approved any of these changes. No study outcome was replaced.

| Issue | Evidence and disposition |
|---|---|
| R2-001 · original hypothesis | **Blocking.** Repeating the request reduced direct accuracy on the primary reader. It did not reverse the ranking. The coarse Bayes score gave zero to 415 of 450 rows. Breaking its ties with entropy brings its original 4B accuracy to 90.59% against entropy's 90.66%. Across six readers the difference ranges from −0.18 to +0.07 points. The conclusion is specific to the channel and handling of ties. No equivalence claim follows. [Scores](../study/main/scores.csv) |
| R2-002 · originality of the depth result | **Blocking.** The observed expansion has a count-based explanation. Giving the oracle more choices can only maintain or raise its optimum. Our 4B selector leaves a larger absolute gap after the expansion. The extra controls below explain what the new action contains. An independent decision test remains missing. [Depth results](../study/turns/turns.csv) |
| R2-003 · what a reply contributes | **Partly addressed for the literal replay.** Added Q and Q3 views, repeated T3 views and the 30 alternative continuations. The checks below isolate text increments. Human interpretation, reply availability, costs, and downstream retrieval remain unknown. |
| R2-004 · policy selection | **Open.** The hidden-only alternative is competitive, and the 4B advantage over the shared adaptive baseline is uncertain. The 10 partitions reuse all topics. Intervals condition on the stored fits. Model-specific differences across several policies remain exploratory. [Features](../workers/depth-ablations.md) · [Adaptive analysis](../workers/adaptive-check.md) · [Equal costs](../study/turns/depth.csv) |
| R2-005 · shared histories | **Reanalysis supplied.** Averaging signals over identical visible histories before allocation makes within-group selection probabilities agree. With simultaneous intervals the 4B Bayes-minus-entropy margins are −1.39 [−3.24, 0.38] and −2.34 [−4.45, −0.32] points. The change is −0.95 [−2.49, 0.30]. Neither tie convention produces a simultaneous reversal on any reader. [All contrasts](../study/main/history-check.json) · [Checks](../workers/history-check.md) |
| R2-006 · reproducibility | **Local replay verified.** The [commands](../README.md#reproduce) cover all numerical outputs. The eight exports contain 87 verified files. A separate offline analysis reproduced the saved result tables. The source license for distribution outside the workspace remains unresolved. [Source terms](../data/source-terms.md) |

## How much does the question itself explain?

The experiment starts after the first exchange. Here, “third question” means the second follow-up. A full repair is a case wrong at the direct endpoint and after the next exchange, but right after the third exchange. “Also Q3” counts repairs already correct after just the third question. “Only Q3” counts cases wrong at both early endpoints, correct on the third question alone and wrong once its reply is added. Both hindsight optimizations charge two turns to the last endpoint under the same half-turn cap. The artificial question-only cost holds the comparison fixed.

| Reader | Full repairs | Also Q3 | Only Q3 | Q3 ceiling | Full ceiling | Repeat changes |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 26 | 6 | 0 | 89.31% | 92.75% | 6 |
| Qwen3 1.7B | 22 | 4 | 1 | 93.55% | 96.81% | 3 |
| Qwen3 4B | 19 | 0 | 1 | 94.49% | 97.56% | 0 |
| Qwen3 8B | 19 | 0 | 1 | 94.25% | 97.72% | 2 |
| Qwen2.5 7B | 20 | 4 | 1 | 94.34% | 97.31% | 0 |
| Llama 3.1 8B | 19 | 1 | 1 | 93.13% | 96.43% | 0 |

For Qwen3-4B, replacing the last question and reply with just the question lowers the reoptimized ceiling by 3.07 points [1.61, 4.67]. The full endpoint defines the 19-case subset, so the conditional count alone cannot identify the value of the reply. Across all 449 cases the question alone changes 3 errors to correct answers and 25 correct answers to errors relative to the preceding exchange. Adding the associated reply fixes 42 errors and introduces 12. The reader sees both the text and its formatting. These are changes in agreement with the assigned key.

The **frozen 4B forecast** assigns probabilities before seeing either new reply. Switching from one possible follow-up to two changes which cases receive at least one. This redistribution contributes +0.21 points [−1.08, 1.87]. On the cases allocated two turns, adding the third question contributes −0.49 [−1.47, 0.00] and its reply contributes +1.68 [0.42, 3.21]. The batch residual is zero on this reader. The components add to +1.40 [−0.24, 3.34]. Intervals are paired by topic and their endpoints do not add. See the [complete signed accounting](../study/turns/paths.json), [six-reader table](../study/turns/paths.csv) and [code](../analysis/path_audit.py).

## Continuations and repeated inference

For each of 30 prefixes with a second recorded ending, keep its original weight and split it equally across the two endings. The other 419 rows keep their original endpoints. The forecast changes by +0.12 points on 1.7B and zero on the other readers. Versus paired repeats, one answer improves on 1.7B and one on 8B, with no losses. The fixed selector assigned the changed 8B case zero weight at depth two. All six episode ceilings held their original values under the averaged paths. The comparison covers only 16 familiar topics with paired endings.

Repeated full prompts changed 11 correctness decisions across 2,694 reader-case pairs. The largest change in an aligned averaged option probability was about 0.400, even though 4B's predicted options were stable. This limits probability-level claims. The decomposition keeps the earlier endpoints and shows the signed repeat residual. No cause of this numerical variation is assumed.

## Cross-environment verification

A stand-alone fresh offline replay reproduced all 42 core output files byte for byte other than the separate timing-bearing summary. Only the elapsed seconds changed in that summary. All six supplemental JSON analyses agreed after omitting path-dependent provenance fields. The independent [LP verifier](../analysis/check_paths.py) matched the ceiling, repair counts, paired path averages and associated intervals for every reader. The [input reconstruction](../data/check_inputs.py) matched all six input and runner digests and all ID orders. It checked 1,916 raw prompt strings. This verifies the reconstruction against recorded input hashes. Exact rendered token arrays were not archived.

Across the seven displayed Colab summary tables and their local CSVs, one helper baseline differed. The Qwen3-8B helper ridge scored 90.26% in Colab and 90.32% locally. Absolute score differences were at most 3.1 × 10⁻¹⁴. Two weights changed on topic 207, for clariq-157 and clariq-496. Colab assigned 0.50 and 1.00, while the offline run assigned 0.75 to each. Rounding both score vectors at 12, 10, 8 or 6 decimal places before allocation gave identical decisions across environments. This is a sensitivity only. The original tables stand. See [the live check](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=jZDNZ941nW64).
