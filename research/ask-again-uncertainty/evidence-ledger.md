# Evidence ledger for internal review

**EMNLP Main internal review materials, 24 December 2026.** Status applies to the exact wording of each claim and conveys no reviewer verdict. Estimates come from saved outputs of two frozen readers in constructed dialogues. [Methods](methodology.md) define the quantities, comparisons and resampling units. The [run registry](experiments/registry.jsonl) links the runs to their models, configurations, code and artifacts.

## Original hypothesis and score controls

| ID | Claim | Status | Evidence and limits |
|---|---|---|---|
| H1 | On full-evidence Llama, S allocates truthful replies better than JS at 50%. | contradicted | S 50.00%, JS 52.78%. The paired difference is −2.78 pp [−5.16, 0.00]. The upper endpoint meets the [prespecified contrary-evidence rule](plan.md) exactly. The interval includes zero. This rules out claiming demonstrated superiority for S and supplies no population equivalence bound. [Corrected scores](analysis/corrected.json), [independent Llama check](analysis/check-corrected-llama-full.json) |
| H1a | Other reader or evidence conditions establish an advantage for S. | unsupported | Qwen full −1.29 pp [−3.73, 0.63], Llama masked −1.70 [−4.66, 1.27], Qwen masked +0.29 [−0.69, 1.79]. All intervals span zero. [Qwen full](analysis/check-corrected-qwen-full.json), [Llama masked](analysis/check-corrected-llama-masked.json), [Qwen masked](analysis/check-corrected-qwen-masked.json) |
| H1b | S has a demonstrated advantage in the catalogue transfer. | unsupported | Llama 0.00 pp [−2.98, 0.68], Qwen −0.35 [−2.45, 2.05] from 142 states resampled by 114 dialogue IDs. Merging duplicate transcripts into 112 clusters gives [−2.91, 0.67] and [−2.46, 2.10]. [Transfer analysis](transfer/transfer_analysis_final.json) |
| D1 | The truthful-versus-unresolved gap exceeds the improvement from aligning the same truthful outputs with the correct year. | supported | Across all 252 temporal development states, Llama G is +67.46 pp and G_align +19.84. Their difference is +47.62 [40.18, 54.76]. Qwen G is +55.56 and G_align +13.79. Their difference is +41.77 [34.13, 49.50]. See the `all.nonalignment` fields of the two full-evidence checks above. The residual includes prompting and output changes. It does not isolate a latent cause. |
| D2 | The masked results establish whether a reader knows the missing facts. | unsupported | Menu labels remain visible to the scorer. Each original and swap yields an identical masked prompt but potentially different gold answers. Recorded p₀ differs in 28 of 126 identical Llama pairs and 41 Qwen pairs. Under two choices of donor output, Llama S−JS is −2.02 or −1.00 pp, with both intervals spanning zero. [Audit](analysis/summary.md), [sensitivity results](analysis/masked-duplicate-sensitivity-corrected.json) |

The original measurements use `llama-full-study-da8bb971`, `qwen-full-study-ad15d39b`, `llama-masked-study-8ef7010c` and `qwen-masked-study-e4a25961`. The source IDs, displayed bindings and year pairs were checked for all four sets of 252 records. On the primary arm the two rankings share 84.92% of selected mass. Random allocation yields 47.42% and the realized-G oracle 63.69%. A direct-answer replay yields 56.15% for S and 58.13% for JS. This second comparison has a different baseline and answers a different policy question.

### Comparator audit

The table reports total accuracy at the half budget on all 252 full-evidence development states. Comparisons other than H1 are descriptive. Values are from [corrected.json](analysis/corrected.json), strict entries under `rankings.*.budgets.0.5.truthful_vs_placebo`.

| Reader | Current entropy | Ask score | Branch disagreement | Total variation | V | R score | S | JS | Answer-agreement lookup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama | 42.66 | 46.92 | 51.27 | 51.79 | 51.27 | 46.72 | 50.00 | 52.78 | 50.20 |
| Qwen | 26.59 | 29.76 | 33.10 | 33.33 | 33.10 | 31.60 | 31.85 | 33.13 | 32.54 |

The lookup ranks by whether answers differ. It solves the agreement label, while the generated reader can benefit on same-answer cases or err even after disambiguation. The corrected zero-tie calculation changed the Qwen estimates. Use [the correction record](analysis/summary.md) and `corrected.json` in place of `frozen.json`. An independent [two-action computation](analysis/verify.py) reproduced all four estimates and intervals to numerical precision.

## Why the gap changed in the exploratory restatement

The table restricts temporal data to the **63 source-grounded same-answer states** and catalogue data to the **71 same-answer states**. For each row, AP is accuracy after an unresolved reply, AT after a truthful reply, and G their difference. Arrows go from the original suffix to the restated question. B is original G minus restated G. Percentages and percentage-point differences are rounded separately.

| Evidence | AP (%) | AT (%) | G (pp) | B, paired 95% interval (pp) |
|---|---:|---:|---:|---:|
| [Temporal Llama](analysis/restatement-llama-temporal-v2.json) | 15.87 → 68.25 | 78.57 → 65.08 | 62.70 → −3.17 | 65.87 [53.17, 78.57] |
| [Temporal Qwen](analysis/restatement-qwen-temporal-v2.json) | 7.94 → 65.08 | 63.49 → 76.98 | 55.56 → 11.90 | 43.65 [27.78, 59.52] |
| [Catalogue Llama](analysis/restatement-llama-catalogue.json) | 53.52 → 100.00 | 96.48 → 100.00 | 42.96 → 0.00 | 42.96 [31.75, 54.17] |
| [Catalogue Qwen](analysis/restatement-qwen-catalogue.json) | 81.69 → 98.59 | 99.30 → 99.30 | 17.61 → 0.70 | 16.90 [8.70, 25.76] |

| ID | Claim | Status | Evidence and limits |
|---|---|---|---|
| E1 | Repeating the question reduced the measured clarification gap on these four reused groups. | supported | All four B estimates above are positive. The comparison was proposed after observing errors. For these same-answer cases the alignment measure is identically zero by definition. |
| E2 | Better unresolved answers fully explain the temporal Llama reduction. | contradicted | AP rose by 52.38 pp [39.68, 65.08], while AT fell by 13.49 pp [−22.22, −5.56]. Both changes enlarge B. Qwen's AT rose by 13.49 pp [4.76, 22.22]. See `subgroups.same_natural.metrics` in the temporal files above. |
| E3 | The qualitative reduction also occurs with the direct-answer comparator. | supported | On the same 63 source-grounded questions, AT−AD changed from +50.00 to −1.59 pp for Llama and from +39.68 to +11.90 for Qwen. Reductions were 51.59 [36.51, 65.87] and 27.78 [13.49, 42.86]. These are additional exploratory comparisons. |
| E4 | Returning the year or name became less frequent after restatement. | supported | Across **all** 252 temporal states the unresolved exact-year count fell from 188 to 35 for Llama and 232 to 87 for Qwen. Across **all** 142 catalogue states the exact-name count fell from 58 to zero and 27 to one. [Paired analysis](analysis/restatement-summary.md) uses exact equality. The separate [transfer diagnostic](transfer/analysis_summary.md) counts substrings and should not be mixed with these counts. |
| E5 | Removing echoes is the established cause of the smaller gap. | unsupported | The suffix changes wording, length and recency together. An incorrect year can become another wrong answer. Under the additional unresolved reply naming both dates, same-answer restated G is −4.76 pp on Llama and +7.14 pp on Qwen. The development experiment lacks an original-wording counterpart for that reply. |
| E6 | Repetition uniformly helps readers use a truthful reply. | contradicted | Across all 252 temporal development states, Llama AT fell 12.30 pp [−18.65, −6.75] and alignment fell 3.97 pp [−6.15, −1.98]. Qwen AT rose 10.91 pp [4.76, 17.66] and alignment rose 1.79 pp [0.20, 3.47]. See the temporal files' `subgroups.all.metrics`. |

**Trace and verification.** Temporal repeat runs are `repeat-llama-full-study-e66aad37` and `repeat-qwen-full-study-92c1a56d`. The catalogue pairs are `catalogue-llama-full-study-adbda6da` with `catrepeat-llama-full-study-d8ffb5ac`, and `catalogue-qwen-full-study-36a29588` with `catrepeat-qwen-full-study-74f19d72`. The [paired analysis code](analysis/restatement.py) checks keys, menu probabilities and per-order scores. Forecasts were unchanged across wordings. A separate read-only recomputation from the raw strings, using per-cluster sums and 5,000 paired draws with seed 20261224, matched all four B estimates and interval endpoints within 10⁻¹². It used the saved transcript map and 112 total catalogue clusters, 64 represented in the same-answer group. This is an arithmetic check on the same outputs.

## Exploratory prediction and related work

Each entry below is the gain **over random allocation** of half the responses, in percentage points. The first four columns rank signed G. The last two use separately fitted alignment targets and are evaluated on allocated alignment. These are mean out-of-fold predictions across three grouped splits. The rows come from `tables.mean_prediction` minus `tables.random` in the linked corrected files. They do not include the AP baseline or show total accuracy.

| Reader and wording | Menu | Layer 16 | TF-IDF | Menu + layer 16 | Menu, alignment | Layer 16, alignment |
|---|---:|---:|---:|---:|---:|---:|
| [Llama original](analysis/corrected-probe-llama-full.json) | 5.95 | 11.11 | 4.37 | 10.12 | 9.72 | 5.16 |
| [Llama restated](analysis/corrected-probe-llama-reminder.json) | 7.64 | 3.87 | 3.67 | 6.85 | 7.94 | 5.65 |
| [Qwen original](analysis/corrected-probe-qwen-full.json) | 3.17 | 13.89 | 8.73 | 14.29 | 6.60 | 4.02 |
| [Qwen restated](analysis/corrected-probe-qwen-reminder.json) | 5.75 | 6.35 | 1.98 | 8.13 | 7.39 | 3.62 |

| ID | Claim | Status | Evidence and limits |
|---|---|---|---|
| P1 | On these development cases, hidden-state ranking gains for signed G diminish after restatement. | supported | Layer 16 falls from +11.11 to +3.87 pp on Llama and from +13.89 to +6.35 pp on Qwen. Recomputed allocation from saved row predictions agrees with the tables. The targets, outcome prevalence, oracle headroom and fitted probes all change. This is descriptive evidence about the tested wording. |
| P2 | The probe advantage represents reliable information about which intent is correct. | unsupported | For alignment, the menu-only predictor has larger point gains than the hidden-only predictor in all four rows. TF-IDF is competitive in some cells. Original and revised wording use separate fitted predictors, so their comparison cannot establish the transfer of a single fixed predictor across prompts. No independent confidence bound for the development probe ranking advantage is claimed. |
| P3 | A two-reader SEA comparison is available on the same menu support. | supported | The [finite-support code](analysis/probes.py) evaluates both averaging orders. For full original Llama, log-score specification adds 3.37 or 3.57 pp over random on G, and zero-one specification adds 2.78 or 3.24. For Qwen, the respective pairs are 1.19 or 1.19, and 0.00 or 1.07. Sources are `tables.sea` in the original probe files. The two checkpoints are an equally weighted pair, and the experiment provides two candidate years explicitly. |
| L1 | Clarification utility, the zero-one Bayes value, or repeating a question is a new principle here. | contradicted | [SEA Appendix A, Table 5 and Appendix I](https://arxiv.org/html/2611.02956v1), [REVOIR](https://arxiv.org/html/2609.37588), [CIGAsk](https://aclanthology.org/2026.findings-emnlp.314/) and [question rereading](https://arxiv.org/abs/2309.06275) give direct precedents. The retrieved [SEA text](../../tmp/pdfs/sea_v1.txt) supersedes early access caveats. |
| L2 | The study identifies a prompt-sensitive clarification-benefit label and quantifies consequences for ranking. | supported | H2 confirms a specific prompt contrast and H3 measures ranking sensitivity. The [literature search](literature-review.md) identifies related methods without establishing priority. No generic claim of novelty for uncertainty scoring, reply ablation or repetition follows. |

The [registry](experiments/logs/pre-holdout.jsonl) retains a failed initial snapshot verification and a failed repeat smoke run caused by negating a list. The successful version uses [repeat_question_v2.py](experiments/repeat_question_v2.py). Failed and smoke jobs provide no efficacy estimates.

## H2 on new source questions

The [protocol](holdout/plan.md) and [execution lock](holdout/lock.md) identify **one primary contrast** for H2. On 402 source-grounded Llama states where either intended year has the same answer, compare the truthful-minus-unresolved accuracy gap under the original prompt U and the repeated question R. The Qwen run is a replication. Both [Llama](holdout/H2-llama.json) and [Qwen](holdout/H2-qwen.json) result files use `primary_strict.subgroups.primary_same_natural` for these estimates. Brackets give paired percentile 95% intervals from 5,000 draws of whole questions. Differences are percentage points computed before rounding.

| Measure on 402 same-answer states | Llama U → R | Paired change | Qwen U → R | Paired change |
|---|---:|---:|---:|---:|
| Unresolved AP (%) | 17.16 → 55.97 | +38.81 [33.83, 43.78] | 7.96 → 53.73 | +45.77 [40.80, 50.75] |
| Truthful AT (%) | 75.87 → 63.93 | −11.94 [−15.30, −8.58] | 53.61 → 68.03 | +14.43 [10.95, 18.16] |
| Direct AD (%) | 32.34 → 54.73 | +22.39 [17.66, 27.11] | 23.38 → 49.75 | +26.37 [21.64, 31.09] |
| G (pp), reported as reduction B | 58.71 → 7.96 | **50.75 [45.40, 56.09]** | 45.65 → 14.30 | **31.34 [25.37, 37.44]** |
| AT − AD (pp), reduction | 43.53 → 9.20 | 34.33 [29.35, 39.55] | 30.22 → 18.28 | 11.94 [6.47, 17.29] |
| AT − named unresolved (pp), reduction | 49.75 → 3.98 | 45.77 [40.42, 51.00] | 10.57 → 9.08 | **1.49 [−2.62, 5.72]** |

| ID | Claim | Status | Evidence and limits |
|---|---|---|---|
| H2 | The repeated question reduces G for Llama with the specified unresolved reply P. | supported | B's lower bound is positive. Both improved unresolved accuracy and reduced truthful accuracy contribute. The residual R gap is +7.96 pp [4.48, 11.57]. The original H1 result is unchanged. |
| H2a | The repeated question improves unresolved accuracy beyond a generic reminder. | supported | Generic C raised AP to 45.52% on Llama and 30.10% on Qwen, improvements of 28.36 [23.63, 32.84] and 22.14 [17.91, 26.37]. R added 10.45 [6.72, 14.43] and 23.63 [18.91, 28.61] beyond C. C covers P only. The prompt changes more than length. |
| H2b | Fewer exact year echoes account for most of the net increase in unresolved exact matches. | supported | Llama echoes fell from 77.86% to 28.11%, a reduction of 49.75 pp [44.53, 54.73]. Qwen echoes fell from 87.81% to 35.32%, a reduction of 52.49 [47.51, 57.46]. The table below partitions observed transitions. It cannot identify causal mediation. |
| H2c | Repetition preserved truthful accuracy in both readers. | contradicted | Among Llama's 804 truthful branches, 123 changed from correct to wrong and 27 improved. For Qwen, 22 were lost and 138 gained. The net changes were −96 and +116 correct branches. These paired counts do not increase the number of independent questions. |
| H2d | Qwen shows a clear reduction regardless of how the user leaves the year unresolved. | unsupported | Naming both dates without choosing one raised original Qwen unresolved accuracy from 7.96% to 43.03%. Under R the corresponding figures were 53.73% and 58.96%. Against this alternative baseline the gap reduction interval spans zero. The same sensitivity appears on swapped states, −0.37 pp [−4.98, 4.35]. |
| H2e | The effect is specific to pairs with identical displayed answers. | contradicted | On the 804 different-answer states, B was +34.02 pp [30.66, 37.25] on Llama and +12.56 [9.20, 15.98] on Qwen. Alignment changed by −6.59 [−8.21, −4.94] and +4.17 [2.74, 5.60]. It is zero by construction on the same-answer cases. |

### Transition and sensitivity checks

No candidate-year string equaled a menu answer. All 402 states per reader were eligible. Counts refer to changes from U to R in the unresolved output. Each net rate is the difference between the two counts divided by 402.

| Reader | Echo → correct | Correct → echo | Net echo component (pp) | Other wrong → correct | Correct → other wrong | Net other component (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Llama | 158 | 2 | 38.81 [33.83, 43.53] | 4 | 4 | 0.00 [−1.24, 1.24] |
| Qwen | 179 | 0 | 44.53 [39.55, 49.50] | 7 | 2 | 1.24 [−0.25, 2.74] |

The exploratory difference between B and the named-control reduction was +4.98 pp [1.49, 8.46] for Llama and +29.85 [23.63, 36.07] for Qwen. This paired check subtracts the change in `neutral_named` accuracy from the change in `placebo` accuracy for each question. The truthful terms cancel. We used the same sorted 402 IDs, seed and paired draws as [independent.py](holdout/independent.py). Both types of unresolved reply preserve two possible dates. The choice of wording matters even when the uncertainty about the date is unchanged.

The [402-question cohort](holdout/data/manifest.json) is disjoint from development and the prior exclusions by ID and normalized string. The [lexical audit](holdout/data/near_duplicate_audit.json) flagged 34 close matches. Removing them and resampling the remaining 368 questions as [306 components](holdout/data/sensitivity_clusters.json) gives B of 50.95 pp [44.83, 57.20] and 32.47 [25.92, 39.26] respectively. Qwen's named-control estimate remains inconclusive at 1.49 [−2.79, 5.96]. On the swapped same-answer states B was 46.27 [40.42, 52.11] and 31.72 [26.12, 37.31]. The swaps are repeated measures on the same questions.

The punctuation sensitivity gives B of 49.88 and 31.34 pp. A separate exploratory containment or F1 rule gives 53.61 and 33.08. The [Llama audit](holdout/audit-llama.json) and [Qwen audit](holdout/audit-qwen.json) also show that the indicator G > 0 changed for 226 and 217 of the 402 source-grounded same-answer states. Llama lost 214 positive labels and gained 12. Qwen lost 178 and gained 39. The same input facts can yield different supervision when the answer prompt changes. The alternative matcher approximates one aspect of the earlier pilot.

## H3 exploratory transfer to the new questions

Training used the original 63 questions, pooled over 252 states per model and wording. Evaluation uses 1,608 states from 402 holdout questions, including swaps. Half receive truthful responses in expectation. The numbers below are **total accuracy in percent** on AP + wG. The learned menu, hidden and joint columns use signed G targets. The comparison is conditional on the separately fitted U and R policies. The [Llama](holdout/predictions/predict-llama.json) and [Qwen](holdout/predictions/predict-qwen.json) files include absolute levels, cross-target allocations, comparisons and subgroup estimates. [Paired contrasts](holdout/predictions/contrasts.json) quantify changes in relative performance.

| Reader | Random | S | JS | Next-token entropy | TF-IDF | Menu | Layer 16 | Joint | Lookup | Oracle G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama U | 43.50 | 46.21 | 47.14 | 46.98 | 48.54 | 48.73 | 51.80 | 52.43 | 46.61 | 62.62 |
| Llama R | 53.31 | 59.17 | 59.27 | 57.18 | 56.93 | 59.55 | 59.73 | 60.45 | 60.04 | 67.13 |
| Qwen U | 30.22 | 30.75 | 31.59 | 41.11 | 37.62 | 35.70 | 42.94 | 43.00 | 31.25 | 50.09 |
| Qwen R | 52.97 | 57.65 | 57.93 | 55.72 | 55.47 | 57.46 | 57.00 | 58.80 | 58.74 | 67.23 |

| ID | Claim | Status | Evidence and limits |
|---|---|---|---|
| H3a | Layer 16's advantage over the learned menu for signed G declines after restatement. | supported | Llama's paired advantage changes from +3.08 pp [1.65, 4.76] to +0.19 [−1.12, 1.43], a change of −2.89 [−5.10, −1.06]. Qwen changes from +7.25 [5.44, 8.74] to −0.47 [−1.87, 0.90], a change of −7.71 [−9.61, −5.47]. The paired changes directly compare margins. They do not establish why the fits differ. |
| H3b | Layer 16 also beats the learned menu on the alignment target. | contradicted | When both predictors train on alignment, hidden minus menu is −3.58 pp [−4.18, −3.06] on Llama U, −2.15 [−2.74, −1.71] on Llama R, −2.41 [−3.14, −1.68] on Qwen U and −3.34 [−4.06, −2.30] on Qwen R. This is allocated alignment gain, not total accuracy. |
| H3c | Combining the two feature sets is a general improvement over simpler policies. | partially_supported | Joint minus learned menu on G remains positive under R for Llama, +0.90 [0.28, 1.59], and Qwen, +1.34 [0.40, 2.30]. Joint minus lookup is +0.40 [−0.31, 1.21] and +0.06 [−0.93, 1.15]. Joint minus JS on Qwen R is +0.87 [−0.06, 1.87]. Next-token entropy alone gains 10.88 pp over random on Qwen U. Costs and supervision differ. |
| H3d | Training on G and training on alignment can allocate different cases. | supported | Joint-policy overlap is 59.45% for Llama U and 58.33% for Qwen U, rising to 89.18% and 81.72% under R. On U, using the G-trained joint ranking instead of the alignment-trained one raises AP + wG by 6.28 pp [4.88, 7.77] and 9.55 [8.02, 11.32]. The analogous differences on R are +0.59 [0.03, 1.37] and +0.72 [−0.25, 1.74]. |
| H3e | These comparisons establish a better general uncertainty metric or a superior policy for real users. | unsupported | Fitted readers see selected alternatives. The criterion is a replay with fixed questions and answers. When trained and evaluated for asking versus answering directly, joint minus JS is +0.87 [−0.40, 2.24] on Llama U and +0.59 [−0.37, 1.68] on Qwen R. There is no calibrated uncertainty, human cost, or independent natural-dialogue test. |

On original and swapped archives separately, layer 16 minus menu on signed gain was +3.17 and +3.23 pp for Llama U and +7.52 and +6.53 for Qwen U. The corresponding R differences were +0.62 and 0.00, then −1.55 and +0.62. The archive-specific differences are descriptive. The reduced advantage also coincides with less oracle headroom over random allocation. H3 intervals condition on the fixed training questions and are unadjusted across many related comparisons.

## Verification and claim boundary

The completed runs are [holdout-llama-study-56f2fa64](experiments/results/holdout-llama-study-56f2fa64/config.json) and [holdout-qwen-study-52aca25d](experiments/results/holdout-qwen-study-52aca25d/config.json). Both used the locked input hashes. All four wording files contain every expected state once. The [independent checks](holdout/independent-checks.json) reproduce the key contrasts from saved responses. A separate read-only audit recomputed 11 paired H2 estimates and intervals per reader, including the named control, within 10⁻¹². It also checked that all 30 saved H3 score vectors per wording and reader reproduce the reported pooled allocation levels for all three targets. Directly centering the hidden matrices on the 252 training rows and solving the ridge fit independently reproduced layer-16 predictions within 10⁻¹². These arithmetic checks reuse the same model outputs. They do not measure variability across independent inference runs.

The strongest bounded contribution is a controlled demonstration that the measured value of a clarification depends on how the reader is prompted to answer and how unresolved intent is expressed. Echo transitions, truthful losses and dependence on the ranking target limit the interpretation. The original score did not win its primary comparison. The historical pilot's mechanism, scientific priority of the full design, and suitability for EMNLP Main remain open.

## Post-review update, 24 December 2026

The [Main review](reviews/round-01.md) returned REJECT_RETHINK. These later entries qualify earlier readings of the allocation results.

| Claim | Status | Evidence |
|---|---|---|
| The pooled alignment deficit establishes inferior ranking among eligible cases. | unsupported | Within different-string U states, the joint-minus-JS allocation margin is +0.53 [−0.37, 1.31] on Llama and +2.33 [1.46, 3.33] on Qwen. See [conditional allocation](reviews/allocation-audit.md). |
| In the U replay on Qwen, changing P to N reverses the winner with frozen rankings. | supported | [Fixed-control check](reviews/frozen-controls.json) gives +11.41 to −2.24 pp. Llama stays positive. This is retrospective, conditional on training and limited to the archived wording. |
| The same response control establishes a reversal on both readers. | contradicted | Llama +2.36 [1.00, 3.92] for N. The generic reminder comparison is asymmetric and changes the winner only on Llama. |
| The earlier ClariQ ranking reverses when the direct candidate order changes. | unsupported | [Order sensitivity check](reviews/order-check.json) shows entropy ahead under both orders on both readers. These data do not test repeated requests. |
| Current evidence meets the Main significance requirement. | unsupported | [Five-issue response](reviews/response-matrix.md). Independent evidence remains missing. |
