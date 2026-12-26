# Chapter 5 research plan | When does asking the user actually help?

**E3 follow-up** · 26 December 2026 · Base revision `96b4eea` · [Execution record](chapter-5/status.md) · [Paused checkpoint and restart instructions](../chapter-5-results/README.md)

[Dec 21 report, Section 5, pp. 9–10](../when-should-a-language-model-ask-again-followup-Dec21%20%281%29.pdf#page=9) · [Pilot design, pp. 5–8](../when-should-a-language-model-ask-again-followup-Dec21%20%281%29.pdf#page=5) · [Original ClariQ study, Sections 7–8](../technical-report/when-should-a-language-model-ask-again.pdf#page=9)

**Primary question.** Can a single forward pass through a frozen language model reveal whether learning the user's intended interpretation would improve that model's answer? Compare the hidden-state probe with sampling methods, equally supervised baselines and the model's own decision. Test whether it can direct a limited number of follow-ups to mistakes a reply can fix.

**Training decision.** Implement [SEA](https://arxiv.org/abs/2611.02956) with frozen Llama and Qwen. SEA decomposes uncertainty from model predictions across possible interpretations. It needs no learned SEA weights or labeled training corpus. Use the 40 GB A100 for hidden-state extraction, generation and scoring responses under both models. Train the E3 logistic probe, semantic entropy probe and supervised comparison models separately for each reader. These fits can run on CPU. Sparse autoencoder training is outside Section 5.

## Chapter 5 progress

| PDF item | Status | Evidence and remaining work |
|---|---|---|
| Priority · Improve the dataset | [x] Built and frozen | [1,621 held-out requests](chapter-5/data-audit.md). Some slices are too small to reach the target. |
| 1 · Inspect the Section 4.5 anomaly | [ ] Blocked | [Missing original generations](chapter-5/historical-audit.md). The new experiment cannot explain those 116 cases. |
| 2 · Complete baselines | [ ] Paused | [E3 and five output features](chapter-5/tables/primary.csv) complete for both readers on development. Matched sampling comparisons remain. |
| 3 · Scale to Qwen and several seeds | [ ] Paused | [Both readers completed development](chapter-5/tables/greedy-costs.csv). Both readers sampled seed 20261221. Qwen cross-scoring stopped at 195/391 batches. No held-out run. |
| 4 · Replay ClariQ | [ ] Paused | [450 histories and archived outcomes verified](chapter-5/replay-source.md). Frozen E3 allocation remains. |
| 5 · Check the three readings | [x] Complete | [Paper versions, sections and implementation decisions](chapter-5/decisions.md) |

**Scope.** Omit the lexical / TF-IDF baseline as requested. Keep the same-answer anomaly as a validity check within E3. The settings below are proposed defaults where the PDF leaves a choice. Before the first model run, complete the source inventory and the reading checks in item 5. The historical audit can proceed independently.

## Priority · Build a defensible test set

The closed-book pilot had 800 ambiguous states. Only 22 different-answer states had both years answered correctly. In the 116 same-answer states labeled known, asking still helped 51% of the time. More rows alone cannot solve either issue.

### Assign sources before generating any outcomes

| Role | Data | Rule |
|---|---|---|
| Fit and validate | Open-book [SituatedQA](https://github.com/mikejqzhang/SituatedQA). [63 original questions](../pipeline/pretoken-steering/reclarification/followup_situated/manifest.json) and [402 subsequently examined questions](ask-again-uncertainty/holdout/data/manifest.json) | Treat these 465 IDs as exposed. Use grouped cross-validation for development. The 402 pooled official train, dev and test. None qualifies as a new test. |
| Second controlled set | [MultiWOZ catalogue](../pipeline/pretoken-steering/reclarification/followup_audit/multiwoz-audit.md). [142 existing cases](ask-again-uncertainty/transfer/build_metadata.json) from 114 dialogues, 71 per answer type | Old cases are diagnostic only. Reserve previously unseen dialogue and venue families for a locked test. Keep this source out of fitting. Separate human openings, scripted continuations and genuinely human replies. |
| Transfer after freezing | [AmbigQA](https://huggingface.co/datasets/sewon/ambig_qa), with ASQA linked to its parent ID | Evaluate closed-book on unused questions with verified interpretations and answers. No refitting, prompt tuning or threshold selection. Keep derivatives in the same partition. |
| Conditional supplement | [AmbigDocs](https://huggingface.co/datasets/yoonsanglee/AmbigDocs) or comparable entity documents | Use only if the main sets lack evidence-controlled cases. Reserve separate entity families. Label results by source. |
| Downstream only | [ClariQ](clarification-results.md), with Qulac reserved for possible replay | Hold all topics out of E3 training. Intent choices have a different target from factual QA. Report the familiar ClariQ cohort as a replay. |

**How the separation works.** Train on SituatedQA and validate on different SituatedQA families. Report the out-of-fold result on this source as an internal estimate. Lock the probe, then test it without updates on the catalogue and AmbigQA. Each target model needs its own labeled examples because a clarification can help one reader and hurt the other. For SEA, simulate answers on the evaluation prompt itself without revealing the true intention. This requires no extra training split.

**Feasibility check.** The [earlier data audit](clarification-evidence.md) found 420 candidate AmbigQA training questions with distinct rewrites and equal normalized answer sets, and 4,559 with disjoint sets after removing 45 known overlaps. Categories can overlap. AmbigDocs had 25,268 training rows and zero qualifying equal-string pairs. Its card lists Apache-2.0, AmbigQA's lists CC BY-SA 3.0 and the SituatedQA manifest records CC BY-SA 4.0. Record source revisions, attribution and usage terms before packaging. Each candidate still needs label verification.

- [x] **Inventory first.** For each source, count distinct requests, entities, interpretations, answer sets, evidence availability and human replies. Check whether the Dec 21 pilot overlaps any planned test IDs. Where IDs are missing, flag possible exposure. Exclude ambiguous provenance from claims of fresh testing.
- [x] **Split by family.** Link source IDs, normalized requests, paraphrases, related entities or timelines and duplicated transcripts across sources. Put all rewrites, single-intent prompts, evidence masks and swaps of a family together. Fit preprocessing and tune regularization inside training folds. Freeze the manifest and check zero train/test family overlap. If connected groups exhaust the pool, report the shortfall and collect new families.
- [x] **Build both main sets.** Pair same-answer and different-answer requests while holding wording and evidence layout as constant as possible. In the catalogue, require a private intended hotel or restaurant and a requested property. Flag delegation and keep an exclusion comparison. Require two independently checked gold answers. Log disagreements and exclusions. See the [review and independent record checks](chapter-5/data-audit.md).
- [x] Use two AI screens for temporal and AmbigQA questions before looking at model outputs. Independently verify catalogue values from source records.
- [x] Review the 375 venue triples before predicting held-out outcomes. [Content review](chapter-5/data/catalogue_content.json) and [independent answer checks](chapter-5/data/catalogue_verified.json) cover matching, differences and ambiguous histories. These are AI and programmatic checks.
- [ ] Exclude choices delegated to the assistant in the venue analysis. Compare the 339 original groups, 338 without an explicit contradiction, and 330 without all nine flagged histories.
- [x] **Control evidence.** Cross both records visible, only the first visible, only the second visible and neither visible. Prevent deduction from remaining rows or a fixed answer balance. Randomize ordering. Check the known date shortcut using the archived [binding swaps](ask-again-uncertainty/holdout/data/README.md). Mark artificial records separately. Measure zero, one or two correct single-intent responses for each model. Evidence availability is controlled. Actual model knowledge is observed indirectly.
- [x] **Check scale before expanding.** Use development families to estimate prevalence. Target several hundred independent positives per feasible slice. For planning, 300 at a 20% positive rate requires about 1,500 independent cases. See the [development counts](chapter-5/tables/base-rates.csv).
- [ ] Report held-out group counts, positives, negatives and harms by source, evidence, answer agreement and reader. A slice with zero correct clarified answers cannot contain positive gains. Label such structural zeros and sparse cells explicitly. Never select test items by their observed gains.
- [x] **Review transfer viability.** Inspect a random 100 of the 420 candidate shared-answer questions, reserving those families for audit only. Distinguish two real intentions from paraphrases. If the pool falls short, use the catalogue for the shared-answer test and report AmbigQA coverage as observed. The 100 audited questions and related families are excluded.
- [ ] Collect human replies to privately assigned referents where feasible. Do not infer natural user intent from a scripted response.

**Release criterion.** Freeze the answer key, alias rules, prompts, reader revisions, seeds, partitions and exclusions before generating locked outcomes. Use only the development data until then. If no fresh cohort is large enough, complete the retrospective comparisons and label the remaining confirmation gap. If fresh temporal families are available, reserve them for an additional within-source test.

## 1 · Inspect the original pilot generations

- [ ] Recover `MyDrive/uq_E3_pilot/gen-llama.json`, `states.json`, `e3_pilot.py` and `results-llama/rows.json` if available. The original generations were absent from the workspace, 12 repository ZIPs and connected Drive searches on 26 December. See the [previous search record](ask-again-uncertainty/decisions.md).
- [ ] On CPU, join the ambiguous and single-year outputs by question and year. Recreate the original 800 ambiguous and 1,207 single-year counts. Reproduce the 116-case denominator and rounded 51% result before attributing a cause.
- [ ] Review all 116 cases. Tabulate requests for clarification, year copying, current-year defaults, multiple answers, paraphrase or matcher failures, other factual errors and unresolved cases. Preserve raw strings, original labels and adjudicated labels. Report how many apparent gains survive review.
- [x] If the archive remains unavailable, leave this historical explanation unresolved. A fresh run using the described configuration is a replication with a new run ID. Continue the independent Section 5 tasks.

## 2 · Complete the E3 comparison

### Freeze what “asking helps” means

For each reader and ambiguous history, generate one greedy direct answer and one greedy answer for each resolved interpretation. Give the two interpretations equal weight in the controlled test. Use the single-interpretation substitution from Section 4 for the pilot-compatible comparison. Keep an appended user reply as a separate dialogue check. Do not pool the two protocols.

```text
direct_accuracy    = mean over intents of correct(direct_answer, gold_for_intent)
clarified_accuracy = mean over intents of correct(resolved_answer_for_intent, gold_for_intent)
gain               = clarified_accuracy − direct_accuracy
asking_helps       = 1 if gain > 0, else 0
```

Use the recorded normalized equality, containment or token F1 ≥ 0.6 rule for pilot comparability. Also report exact accepted aliases and blinded adjudication of disputed cases. Single-intent states get label zero under the pilot convention. Restrict the main comparison to ambiguous states. Keep negative gains and ties.

For same-answer cases, compare the truthful reply with a reply naming both alternatives and a reminder that repeats the original question without adding facts. Apply the same final instruction across arms. Report each arm's accuracy. A direct-answer failure can create a positive label even when the reply adds no answer-relevant information.

- [x] Generate the direct answer, two substitutions and four dialogue controls for all 10,528 development rows per reader. [Outcomes](chapter-5/tables/knowledge.csv)
- [x] Compare exact aliases and loose scoring. Review all disagreements on shared-answer development rows with both records visible, with reader and treatment labels hidden. [Adjudication results](chapter-5/tables/dispute-sensitivity.csv)
- [ ] Complete the same outcome comparisons and review of disputed responses on held-out data.

### What gets trained

| Model or method | Fitting target and inputs | Test-time access |
|---|---|---|
| **E3 probe** | Reader-specific L2 logistic regression from the last pre-generation prompt token to `asking_helps` | One forward pass, no reply |
| Gold-difference and ambiguity controls | Separate probes for different gold answers and for ambiguous versus single-intent prompts | Same hidden states, distinct labels |
| Semantic entropy probe (SEP) | Predict high versus low semantic entropy from the same pre-generation token. Use ten sampled direct answers at temperature 1. Fit the entropy split by minimizing within-class squared deviations on training data only. | One forward pass |
| Supervised baselines | Fit Tier 1, 2 and 4 individually and jointly on the same E3 labels. Include the PDF's SE + MI + P(ask) combination. Compare all outputs alone, hidden states alone, and both together. | Count all calls needed to obtain input features |
| SEA and raw sampling baselines | No E3 labels for estimation. Generate and score possible answers from frozen readers. | Pre-reply prompt and explicitly documented assumptions about possible intents |

- [x] Use five outer folds grouped by family, with grouped inner folds for choice of regularization and any layer selection. Use layer 16 as the fixed pilot comparison. Also retain layers 8, 24 and 32 where available, using the final available block for a shallower model. Record exact indices. Fit scaling inside folds and use out-of-fold predictions for stacked models. Refit on development only after choices are fixed.
- [x] Keep labeled outcomes in a separate table. No actual future reply, reference mapping, correct-answer flag, post-reply activation or test-derived threshold may enter a decision. Separate methods given candidate intents from methods generating them.
- [ ] Compare combinations with matching access on the [frozen panels](chapter-5/transfer-protocol.md).

### Baseline checklist

| Tier | Run on the same cases | Implementation check |
|---|---|---|
| 1 | Hou clarification ensembling, single-reader MI, greedy two-branch disagreement, original branch divergence, full SEA | Report the two given alternatives separately from generated clarifications. For equal binary intents under log loss, single-model specification equals Jensen–Shannon divergence over the conditional answers. |
| 1 | INTENT-SIM | Greedily ask one clarifying question, simulate 10 user responses at temperature 0.5, connect pairs entailing in either direction, take entropy of connected-component frequencies. |
| 2 | Semantic entropy, SEP, next-token entropy, greedy confidence | Cluster direct answer samples. Compute confidence from mean generated-token log probability, oriented consistently toward uncertainty. |
| 3 | Linear ambiguity probe and CO-SemEnt | For CO-SemEnt, generate clarifications, group by interpretation using deterministic semantic clustering and take entropy of cluster frequencies. The objects being grouped are interpretations. |
| 4 | Letter-averaged P(ask), unconstrained asking rate, original [Doruk probe](../pipeline/pretoken-steering/reclarification/followup/evaluate.py) | Reverse A/B assignments and realign. Measure spontaneous questions without an answer-only instruction. Keep the old probe's training target distinct from E3. |

- [x] Verify INTENT-SIM and CO-SemEnt separately on fixed examples.
- [ ] Save the simulated responses, interpretations, memberships and cluster counts so their entropies can be checked independently.
- [ ] Validate SEP against held-out semantic entropy labels before evaluating it on the E3 target. Reuse direct samples for the raw entropy comparison.
- [x] Save full development predictions for E3, supervised outputs, their combination, other layers, ambiguity and answer-difference probes. [Paired results](chapter-5/tables/primary.csv) · [Generation costs](chapter-5/tables/greedy-costs.csv)
- [ ] Save row-level predictions and costs for each baseline. Test the incremental value of the E3 representation against equally supervised combinations. A win over an unsupervised method alone is insufficient.

### Full SEA on the A100

- [x] Save both readers’ answer samples for development seed `20261221` and finish Llama cross-scoring (344/344 batches).
- [ ] Finish Qwen cross-scoring for that seed (195/391 complete), then group answers by meaning and estimate the SEA components.

The repository already calculates [the exact two-choice decomposition](ask-again-uncertainty/analysis/probes.py). Use that as a numerical check. Section 5 still needs sampled, free-text SEA with a model ensemble and an explicit epistemic term.

1. **Generate possible interpretations.** First run the two supplied alternatives for a controlled check. Separately draw five clarifications from a pinned generator using only the visible request, retaining repetitions. Use the same five draws for both readers. Document the local generator as an adaptation of the paper.
2. **Sample answers.** Generate ten answers per reader and clarification. The two-reader run yields 100 draws per state and seed. Save exact text, member, clarification, draw ID, multiplicity and termination. Generate the direct-answer samples separately.
3. **Cross-score.** Pool distinct answer strings for that state. Each reader scores every candidate under every clarification by teacher forcing, using its own tokenizer. Sum answer-token log probabilities. Average probabilities in log space, first over intentions and then over readers. Do not assign zero probability simply because a model did not sample a string.
4. **Group answer meanings once.** Follow [SEA v1, Appendices D–F](https://arxiv.org/abs/2611.02956v1). Use one shared set of semantic groups across all readers and clarifications. Test bidirectional entailment against a representative with the paper's DeBERTa-large-MNLI classifier. For each distribution sum candidate probabilities by group, then average negative log group mass over the corresponding draws, counting repeats. No length normalization or renormalization over the finite pool. Audit entity and date mismatches.
5. **Report all terms.** Let `p[m,z]` denote the answer distribution for reader m and interpretation z. Let `q[m]` average over z and `q` average over readers. Use semantic entropy H in nats.

```text
Residual aleatoric = mean over m,z of H(p[m,z])
Specification      = mean over m of H(q[m]) − Residual aleatoric
Epistemic          = H(q) − mean over m of H(q[m])
Total              = H(q)
```

- [x] Verify additivity, zero epistemic uncertainty with one member, zero specification for identical conditional distributions, and agreement with the two-choice implementation on a fixed fixture. [Numerical checks](chapter-5/sea-methods.md)
- [ ] Inspect sampling instability and unexplained negative estimates before publication. Preserve raw estimates.
- [ ] Compare specification with observed clarification benefit, report the other terms separately and include them in the supervised baseline. Two fixed models approximate between-model disagreement. Additional sampling seeds do not create new ensemble members. A fine-tuned checkpoint ensemble is unnecessary for this first Section 5 implementation.

## 3 · Run both readers and multiple seeds

Use the [existing checkpoint revisions](ask-again-uncertainty/plan.md) for Llama 3.1 8B Instruct and Qwen2.5 7B Instruct. Freeze weights. Proposed sampling seeds are 20261221, 20261222 and 20261223. Keep evaluation cases, labels and outer folds fixed across sampling seeds. Record separate seeds for model fitting. Reuse deterministic greedy outputs after checking reproducibility.

- [x] **First GPU batch.** Verify the actual device and free memory. Run 16 development families across answer types and visibility conditions. Load one reader at a time in BF16. Store hidden vectors only at selected positions. Check padding, template, masks, truncation, option reversal, checkpoint identity, memory and restart behavior.
- [x] **Estimate cost before scaling.** At 1,000 states and three seeds, generated-intent SEA alone requires 300,000 answer draws and up to 3 million candidate/context scores before deduplication. Benchmark throughput and storage. Cache by input, model, prompt, decoding settings and seed. [Panel sizes and cost assumptions](chapter-5/transfer-protocol.md)
- [ ] Run sampling for both readers before the cross-scoring pass. Save resumable shards outside ephemeral Colab storage.
- [x] **Report Section 4 metrics on development for both readers.** Compute AUROC on ambiguous states, AUROC among initially wrong answers, flags above the ambiguous-state median by slice, and realized accuracy when asking on half the states. Keep no-ask, random-half, hindsight-best-half and always-ask controls. Split cutoff ties fractionally. [Results](chapter-5/tables/primary.csv) · [Flags](chapter-5/tables/primary-flags.csv)
- [ ] Complete held-out and per-seed comparisons. Report costs per decision, sampled tokens, wall time and peak memory.
- [x] **Quantify uncertainty on the development comparison.** For fixability, compare corrected versus still-wrong intent branches among initially wrong branches, reusing the single pre-reply prediction. If the recovered pilot uses a different filter, reproduce it separately.
- [ ] Report each reader and sampling seed, paired differences and 95% intervals resampling whole source families. Never multiply sample size by the number of seeds, prompts or swaps.

## 4 · Replay the second ClariQ exchange

- [x] Verify [cohort checks](oracle-gap/data/check.py) and [archived reader hashes](reply-value/code/cohort.py). The 450 exchanges span 51 topics. Both readers had 81 initial mistakes. The saved outcomes reproduce the following checks.

| Reader | Fixed | Still wrong | Correct → wrong | Prior goal entropy AUROC among initial mistakes |
|---|---:|---:|---:|---:|
| Llama | 50 | 31 | 13 | 0.537 |
| Qwen | 51 | 30 | 12 | 0.562 |

- [x] Recreate the original option list, ordering and first exchange. [Reconstructed prompts](chapter-5/replay-source.md)
- [ ] Re-extract the same pre-reply hidden layer for each reader. Verify pre/post choices against the saved rows. Use each reader's **frozen E3 probe** across both option orders and average its predictions. Keep the assigned goal and second reply hidden. No ClariQ label fitting.
- [ ] Rank all conversations within each topic before observing correctness. Give half a second exchange per conversation on average, sharing cutoff ties. Use the initial goal prediction if stopped and the prediction after the recorded second exchange if selected. Compare prior goal entropy, P(ask), random and the original probe.
- [ ] Report equal-topic accuracy, fixes, harms and corrected-versus-still-wrong AUROC among the 81 initial errors per reader. Bootstrap topics. Repeat the original diagnostic that randomizes allocation within initially correct and wrong groups while preserving the number of turns each group received. Use that diagnostic only after scoring. A model can find likely errors yet fail to rank the repairable ones.

## 5 · Reading decisions to verify before locking the study

- [x] Record paper versions, relevant sections and implementation deviations in the [run manifest](chapter-5/transfer-lock.json) and [study decisions](chapter-5/decisions.md). Check the full SEA paper, Kamiński's known-unknowns section and Dey's full workshop paper against the planned methods below. Resolve discrepancies before starting the locked run.

### Required readings

**[Specification-Aware Predictive Uncertainty Decomposition](https://arxiv.org/abs/2611.02956v1)** · Roman Vashurin et al., arXiv, 2026. SEA estimates the reduction in predictive risk from revealing intent. Its heterogeneous ensemble reached specification AUROC 0.7873 on CoQAR-U and 0.6017 on AmbigQA for underspecification (Table 1). The paper also fine-tuned separate Gemma checkpoints for an alternative ensemble (Appendix G). **I found no amortized hidden-state SEA probe in v1.** Our two frozen readers implement the decomposition with a smaller ensemble and a different clarification generator. Published ambiguity results do not establish realized gains on E3.

**[Knowing When Not to Answer](https://arxiv.org/abs/2610.08413)** · Jerzy Kamiński et al., arXiv, 2026. Their hidden-state transfer tests cover six models. In the known-unknowns analysis, SelfAware AUROC remained 0.81–0.92 after controlling for lexical information, while a comparable transfer separation held in only four of six models. Source genre can reveal the target. Preserve matched wording and source separation. The omitted lexical control limits any claim that hidden features are independent of wording.

**[Interpretable Uncertainty for Adaptive Retrieval and Reasoning in Question Answering](https://arxiv.org/abs/2607.07380)** · Ritajit Dey, Iadh Ounis and Graham McDonald, SIGIR workshop, 2026. The paper proposes separate regressions for fact frequency and conflicting answers. On Natural Questions with Llama-2-7B-chat, the preliminary retrieval experiment reports +5.9% with semantic entropy and +4.7% with weighted entropy production rate over the model alone. Those results concern retrieval with existing uncertainty measures. The proposed probes and the benefit of asking a user remain unverified there.

### Baseline references

**[Clarify When Necessary](https://aclanthology.org/2025.findings-naacl.306/)** · Michael J. Q. Zhang and Eunsol Choi, Findings of NAACL, 2025. INTENT-SIM clusters simulated responses to a clarifying question. Table 4 reports QA AUROC 0.628 for GPT-3 and 0.501 for Llama-2 7B Chat. Results depend on the simulator and question.

**[From Answers to Interpretations](https://arxiv.org/abs/2609.04543)** · Omer Nahum et al., arXiv, 2026. CO-SemEnt measures diversity of clarified interpretations. Table 1 reports 71.46 AUROC on the paper's 100-point scale for Sonnet on AmbigQA. Distinct meanings can share a correct answer, which makes this a useful ambiguity baseline.

**[Semantic Entropy Probes](https://arxiv.org/abs/2406.15927)** · Jannik Kossen et al., arXiv, 2024. Logistic probes predict high semantic entropy. Adding context to TriviaQA for Llama-2-7B reduced measured semantic entropy from 1.84 to 0.50 in the reported short-answer experiment. That demonstration used a generated-answer position. E3 requires their before-generation variant to avoid seeing the answer.

**[Decomposing Uncertainty for Large Language Models through Input Clarification Ensembling](https://arxiv.org/abs/2311.08718)** · Bairu Hou et al., ICML, 2024. Comparing answers across clarifications gave AmbigQA detection AUROC 71.7 with GPT clarifications and 89.8 with gold disambiguations on a 100-point scale. This difference motivates separate information conditions.

**[Sparse Neurons Carry Strong Signals of Question Ambiguity in LLMs](https://arxiv.org/abs/2509.13664)** · Zhuoxuan Zhang et al., EMNLP, 2025. Linear probes for Llama 3.1 8B achieved macro accuracy 90.65% on AmbigQA and 95.40% on SituatedQA. Their ambiguity label provides a comparison for E3, which additionally requires a gain in answer accuracy.

**Synthesis.** INTENT-SIM and CO-SemEnt measure variation in interpretations. Hou and SEA measure variation in possible answers. SEP estimates uncertainty about the direct answer. E3 can add evidence if the frozen probe improves the ranking of fixable mistakes at comparable label access and a lower inference cost. Report null results, harms and transfer failures alongside improvements.

**Search record.** The review covered arXiv, ACL Anthology, Semantic Scholar and general web results from 26 December 2021 to 26 December 2026. Searches covered SEA estimation and amortization, INTENT-SIM and CO-SemEnt sampling, and semantic entropy probe targets. Eight of 14 shortlisted papers across this and the [development review](clarification-evidence.md) were retained by relevance. Comparable citation counts were unavailable. Three sparse-autoencoder papers, two dataset papers and one candidate-recovery paper were left out of the methods review.

## Handoff for a future session

**Paused on 26 December by request.** Use the [saved checkpoint](../chapter-5-results/README.md) if work resumes. The steps below describe the original plan. No jobs are scheduled.

1. **Start on CPU.** Build the source inventory, duplicate groups and split manifest. Recheck the missing pilot file and finish the reading decisions. Save a table of feasible slice sizes and unfillable gaps.
2. **Use the A100 on development cases.** Verify the greedy labels and pre-reply vectors first, then test the SEA identity and cross-scoring pipeline. Estimate cost from the measured batch. Finish all baselines and fit probes using development folds only.
3. **Freeze and evaluate.** Save hashes and a dated protocol before opening new test results. Run each locked comparison, transfer and the original ClariQ replay. Keep prior outputs intact. Use readable notebook sections with inputs, purpose, results and restart instructions.
4. **Close the checklist.** Deliver the manifest, generation and cost logs, predictions by case, fit records, per-seed tables, paired intervals, error audit and a Section 5 status report. Mark each task complete, partial or blocked with evidence. Distinguish historical reproduction, retrospective analysis and new tests.

**Suggested files for that session.** Keep a separate folder per run. Join rows by stable source family, case, evidence arm, reader and seed. Store the split and input hashes in `manifest.json`, the ordinary prompts in `inputs.jsonl`, and the hidden keys and observed results in `outcomes.jsonl`. Keep sampled continuations and probabilities in separate shards. Save `predictions.parquet`, `costs.csv` and `section-5-status.md` with the run. Check that the pre-reply evaluation can run with the outcome file withheld.
