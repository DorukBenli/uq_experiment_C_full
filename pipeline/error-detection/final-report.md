# Can an answer's ending tell us when a language model is wrong?

**30 November 2026.** On Llama-3.1-8B, correcting how the model's answer ending was scored moved standalone error discrimination from chance to .704 AUROC on WebQuestions. Adding that corrected signal to an estimator that already knew token likelihood and self-verification changed AUROC by only .0005. Across checkpoints, the clearest practical advance came from checking a frozen answer against a retrieved passage. At a budget of one check per four answers, assigning checks to the least certain outcomes recovered 38–89% of the full Brier improvement in four model–dataset comparisons. [Türkçe özet](turkce-ozet.md) · [Reproduction commands](reproduce.md)

## What the detector estimates

The decision is whether to trust a particular short answer that a model has already generated. We hold the question and visible answer fixed, collect signals available to a verifier, and estimate the probability that the answer will fail the benchmark's grading rule. This gives a quantity that can be checked on held-out questions and used to decide which answers to withhold. A 0.2 probability of printing a newline has a different interpretation from a 0.2 probability of answering incorrectly. The first can become an input to an estimator of the second.

The primary label is normalized exact match to any reference answer. We also fit and evaluate heads for whole-alias containment. Short aliases, alternative names, multiple valid answers, unnecessary elaboration and an underspecified question can all affect these labels. Exact match and containment bracket some wording choices but neither is a complete factuality audit. This study does not identify the separate contributions of factual ignorance, sampling variation and ambiguous questions to an individual prediction.

On WebQuestions the listed answers sometimes denote several different entities. Matching a single member can pass our rule, while correctly listing several together can fail. The dataset authors used set-of-entities F1 and described incomplete reference sets. A detector trained to predict the matching rule inherits that limitation. [Original WebQuestions evaluation](https://aclanthology.org/D13-1160.pdf)

## Study design

| Trial | What stays fixed | What changes | Decision being tested |
|---|---|---|---|
| Closed-book transfer | Greedy answer, model weights, held-out questions | Confidence features from answer tokens, verification, question replacement, printed ending and Llama sparse features | Will the same answer match a reference on a new benchmark? |
| Evidence-assisted verification | Greedy answer generated without a passage | The verifier sees no passage, official support, a topical distractor or the top passage from an indexed library | Can external evidence help decide whether to accept the original answer? |
| Retrieval reliability | Query and candidate passage library | Predict from the first similarity score alone or add its lead over second place | Did retrieval find the benchmark passage? |
| Sampling and constrained choice | Archived model outputs and source model weights | Add variation across four draws, or score the margin between two allowed answers | How much does a different type of uncertainty evidence add to a simpler model? |

The first trial uses NQ-Open validation for fitting and WebQuestions test for transfer. The second fits on SciQ training questions, then tests on SciQ test and SQuAD v1 validation. The 512-paragraph libraries are separate across cohorts and always contain the reference passage. SQuAD's original questions were written with their passage visible, so some have no unique closed-book answer. We retained empty, interrupted and overlong answers under a documented scoring rule. The analysis uses a fixed estimator per checkpoint and grading target. [Main protocol](protocol.md) · [Scoring details](runner-protocol.md) · [Evidence controls](evidence-protocol.md) · [Retrieval design](retrieval-protocol.md)

AUROC measures the chance that a randomly chosen correct answer gets a higher confidence score than a randomly chosen reference mismatch, with half credit for ties. Brier loss is the mean squared difference between predicted correctness and the binary outcome. Error at 50% coverage is the fraction of reference mismatches among the half of answers accepted. Brier loss and selective error improve as they decrease. Intervals are paired by question-swap block, passage or SQuAD article, as appropriate. Unless stated otherwise they condition on the fitted source detector and the realized retrieval library. [Estimation details](evaluation-protocol.md)

## The original result motivating these tests

In the earlier candidate-recognition experiment, the Llama score for a single vertical-bar token ranked SciQ gold answers over supplied distractors 33.2% of the time. Scoring all paths that printed the demonstrated bar and newline increased this to 82.0%. The same candidates, prompts, weights and answers appeared in both calculations. Ordinary answer-token likelihood already achieved 96.0%. That replication established a material choice about how to measure stopping. The new experiments test the distinct prediction that this information helps identify mistakes in responses chosen by the model itself. [Earlier GPU study](../termination/final-report.md)

## Independent closed-book test on natural answers

We trained each detector on 768 NQ-Open answers and scored 768 independent WebQuestions answers without changing the intercept or any coefficient. No normalized complete question overlapped. The strong comparator used generation diagnostics, a separate model judgment of whether its answer was true, and the change in answer likelihood when the question was replaced. The augmented model additionally saw the probability of printing the demonstrated ending, under both the original and replacement questions. All confidence intervals below are paired 95% intervals over question-swap blocks. [Complete closed-book results](fresh-results.md)

| Base model | Reference matches | AUROC, strong → plus ending | Paired ΔAUROC | Paired ΔBrier | Errors among 384 accepted, strong → plus ending |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 101 | .7760 → .7817 | +.0057 [−.0042, .0151] | −.0051 [−.0085, −.0016] | 294 → 294 |
| SmolLM2-1.7B | 111 | .7749 → .7836 | +.0086 [.0039, .0133] | −.0022 [−.0042, −.0003] | 285 → 284 |
| Llama-3.1-8B | 186 | .7144 → .7149 | +.0005 [−.0064, .0077] | +.0005 [−.0023, .0032] | 244 → 245 |

SmolLM alone met both prespecified requirements. Our threshold for a cross-checkpoint result was two of three. A frozen nonlinear estimator improved strict-label Brier scores on all three checkpoints, but again only SmolLM had an interval-supported gain on both metrics. Giving Llama the archived two line-ending feature scores and the eight other sparse features, including their question-specific differences, changed the strong model's AUROC by −.0093 [−.0199, .0022]. Conditional rankings using naturally repeated answers had just 40–55 informative correct/error pairs per checkpoint, and no interval supported an incremental gain at fixed answer wording. [Nonlinear robustness](outputs/fresh/nonlinear.csv) · [Same-answer evaluation](outputs/fresh/same_answer.csv)

One inexpensive existing idea was more consistent. A separate True/False judgment of the frozen answer improved AUROC over the generation-only features by +.018 [.005, .032] on Llama, +.021 [.008, .034] on Qwen and +.017 [.010, .025] on SmolLM. The additional own-versus-swapped question likelihood contrasts showed no clear advantage for ranking in this transfer test. Across the three fixed checkpoints the mean AUROC gain from endings was .0049 [.0007, .0092], with zero average change in error at 50% coverage. That average does not satisfy the prespecified cross-checkpoint rule. [Baseline and checkpoint comparisons](outputs/fresh/contrasts.csv) · [Joint question bootstrap](outputs/fresh/checkpoint_contrasts.csv)

**The largest effect was on how the uncertainty signal was measured.** For Llama the probability of the single bare-bar token ranked reference matches above mismatches with AUROC .496. Scoring every token path that printed the demonstrated bar and newline raised this to .704. The paired change was **+.208 [.137, .280]** on identical generated answers. Under the containment label the change was +.200 [.136, .265]. That large standalone effect coexisted with the +.0005 incremental AUROC above a well-informed detector. It explains how a real signal can yield a weak new method. [Raw oriented scores](outputs/fresh/raw.csv) · [Paired raw-score intervals](outputs/fresh/raw_contrasts.csv)

Reference policy also matters. Under containment, the incremental printed-ending AUROC changes were −.055 for Qwen, −.006 for Llama and +.001 for SmolLM. In a model- and score-blinded review of 30 strict WebQuestions mismatches, four answers clearly matched a reference in meaning, 18 were ambiguous or partial and eight were clearly different from the listed answers. One example was “Spanish” against “Spanish Language.” A single reviewer made these judgments on a sample restricted to mismatches. Among the 768 questions, 232 had multiple normalized reference strings. Restricting the primary analysis to the other 536 did not reveal a large hidden gain. [All blinded judgments and sensitivity results](reference-audit/README.md)

Source-trained probabilities can be poor guides to absolute correctness after transfer. At a nominal .80 cutoff the strong closed-book detector accepted 37 Llama answers, 19 Qwen answers and 22 SmolLM answers on WebQuestions. Of those, 23, 14 and 16, respectively, missed every reference under strict matching. A cutoff is a testable deployment policy and needs calibration on the intended population. [Fixed-threshold audit](outputs/fresh/policies/thresholds.csv)

### Independent PopQA confirmation

After WebQuestions, we promoted the SmolLM result into a single primary confirmation. Before generation, we froze 768 new PopQA questions, all three original calibrators, both success criteria and a secondary Llama tokenization contrast. The questions spanned 16 relations and 765 subjects. They excluded the earlier PopQA candidate-pair cohort, all normalized NQ and WebQuestions overlaps, and normalized PopQA wordings associated with conflicting object IDs. [Sampling protocol and manifest](pop-confirmation-protocol.md) · [Analysis plan](popqa-confirmation.md)

| Base model | Exact matches / 768 | Incremental ΔAUROC, adding endings | Incremental ΔBrier |
|---|---:|---:|---:|
| SmolLM, primary | 93 | +.00244 [−.00184, .00697] | −.00188 [−.00366, −.00017] |
| Qwen | 83 | +.00417 [.00039, .00837] | −.00133 [−.00281, .00013] |
| Llama | 181 | +.00189 [−.00054, .00467] | −.00172 [−.00296, −.00039] |

SmolLM's small Brier improvement replicated. Its AUROC improved from .9018 to .9042, with an interval for the change spanning zero, and the number of mismatches accepted at 50% coverage rose by one. The joint primary criterion failed. All three intervals for nonlinear Brier changes included zero on PopQA. [All held-out estimates](outputs/popqa/metrics.csv)

**The Llama measurement effect replicated.** The single bare-bar token gave raw AUROC **.453** and the probability of printing the demonstrated ending gave **.576**. The paired gain was **+.123 [.033, .211]**. Under containment it was +.130 [.040, .217]. Yet both calibrated methods accepted exactly 214 mismatches among their most trusted 384 answers. Together with the WebQuestions result, this supports a specific measurement claim across independent free-answer cohorts. [Raw scores and paired intervals](outputs/popqa/raw.csv) · [PopQA results](popqa-results.md)

## Can the verifier recognize a bad retrieval?

We indexed 512 passages per cohort using TF-IDF. The question was the entire query, and the ranker had no access to any answer, reference or annotation linking a question to its passage. It found the benchmark paragraph first for 457/512 SciQ training queries, 472/512 SciQ test queries and 392/512 SQuAD queries. Of SQuAD's 120 misses, 71 returned a different paragraph from the same article. Some alternative passages may still contain useful evidence.

On SQuAD, a SciQ-trained estimator of whether the first result was the benchmark passage achieved AUROC **0.755** using its cosine similarity. Adding the gap to the runner-up raised this to **0.860**, paired change **+0.105 [0.056, 0.159]**. Among the 256 retrievals it trusted most, the number of benchmark-passage misses fell from **30 to 11**. The corresponding SciQ test AUROC gain was +0.026 [−0.001, 0.060]. These numbers establish that passage recovery itself has measurable uncertainty in this library. Whether that measurement improves confidence in the model's *answer* requires a separate test against answer labels. [Full retrieval study](retrieval/report.md)

## An archived test with unambiguous binary labels

With answers constrained to yes or no, Llama made 97 errors on 256 closed-book BoolQ questions. A calibrated answer-margin detector accepted 30 errors in its top 128. Adding the archived sparse-feature score accepted 31. Giving the verifier the corresponding passage while preserving the original answer reduced that number to **7**. AUROC rose from 0.696 to 0.931, a paired gain of 0.235 [0.177, 0.322]. With the passage already available to both methods, adding the sparse features to the answer margin changed AUROC by −0.004 [−0.026, 0.010]. These are out-of-fold probabilities from a previously selected class-balanced cohort, with refitting inside the paired bootstrap. [Binary study, data and rerun](evidence/README.md)

## How much does supplied evidence improve verification?

We first gave the verifier the official reference passage. It saw no reference answer and could neither regenerate nor revise the answer. The comparator already used the model's token probabilities, a balanced True/False judgment and answer-length indicators. A second comparator also knew whether and how much of the candidate answer appeared in the passage. Every model received the same verification opportunities. [Detailed evidence results](evidence-results.md)

| Dataset and model | Exact matches in 512 | AUROC, closed-book → with lexical overlap → with passage likelihood and verifier | Brier, closed-book → full passage verifier | Errors in the most trusted 256, closed-book → full passage verifier |
|---|---:|---:|---:|---:|
| SciQ, Qwen | 248 | .832 → .894 → .941 | .168 → .084 | 68 → 35 |
| SciQ, Llama | 299 | .786 → .852 → .903 | .189 → .108 | 60 → 32 |
| SQuAD, Qwen | 41 | .841 → .948 → .978 | .067 → .032 | 220 → 215 |
| SQuAD, Llama | 78 | .827 → .936 → .977 | .119 → .043 | 188 → 178 |

The model's reading of the passage contributed even after lexical overlap was known. The incremental AUROC gains on SciQ were +.047 [.031, .064] for Qwen and +.052 [.033, .073] for Llama. On SQuAD they were +.030 [.013, .053] and +.042 [.026, .057]. Brier loss improved in all four comparisons. Adding differences from a second, topically similar distractor passage then changed AUROC by less than .001 in each cell and every paired interval included zero. Whole-reference containment gave the same conclusions. [Paired comparisons](outputs/evidence/contrasts.csv)

An AUROC near .98 coexisted with high selective error on SQuAD. Out of 512 closed-book Qwen answers, only 41 matched any reference. Any detector accepting 256 must accept at least 215 mismatches. Qwen reached that floor with the official passage. At a fixed predicted correctness cutoff of .80, Qwen accepted 18 answers and one missed, while Llama accepted 50 and three missed. These are small selected groups, in a library guaranteed to contain each reference paragraph. [Counts and prespecified thresholds](outputs/evidence/policies/thresholds.csv)

**Two cases illustrate what the verifier learned.** In Llama's SciQ test answers, the correct response whose probability rose most was “dead organisms” for the question about where most fungi obtain organic compounds. Reading the support raised estimated correctness from .113 to .873. The largest fall among strict mismatches occurred when Llama answered “methane” to a question about gas released by decomposition, where the reference was “carbon dioxide.” The estimated probability fell from .872 to below .001. Methane is a real product of anaerobic decomposition. A detector can learn the reference context with great precision and still reject a scientifically defensible reading of the closed-book question. These two examples were selected by the magnitude of the probability change and do not estimate how often this happens. [SciQ model outputs](outputs/evidence-llama-sciq_test.jsonl) · [US EPA on gases from decomposition](https://www.epa.gov/lmop/basic-information-about-landfill-gas)

## What survives when the verifier must find the passage?

The model first generated its answer without a passage. A question-only TF-IDF search then selected the passage used to verify that answer. The confidence head was trained on actually retrieved SciQ training passages. No benchmark passage identifier or reference answer was available to the deployed scoring procedure. Our library contained 512 paragraphs and always included the original support. These estimates would change with corpus coverage or retrieval quality. [Retrieval study, estimators and diagnostics](retrieval/report.md)

| Held-out set | Model | AUROC, closed → retrieved | Paired AUROC gain | Brier, closed → retrieved | Errors among 256 accepted, closed → retrieved |
|---|---|---:|---:|---:|---:|
| SciQ | Qwen | .832 → .939 | +.107 [.079, .136] | .168 → .091 | 68 → 36 |
| SciQ | Llama | .786 → .908 | +.122 [.092, .154] | .189 → .111 | 60 → 32 |
| SQuAD | Qwen | .841 → .951 | +.110 [.060, .171] | .067 → .035 | 220 → 216 |
| SQuAD | Llama | .827 → .966 | +.139 [.102, .175] | .119 → .053 | 188 → 179 |

All four AUROC and Brier contrasts favored retrieval under both grading definitions. On the 40 SciQ queries where retrieval missed the benchmark passage, strict Brier loss actually rose, from .195 to .259 for Qwen and .209 to .261 for Llama. On SQuAD, reranking these rare correct answers left one more mismatch than the smallest attainable error count at 50% coverage for each checkpoint. Applying a fixed .80 correctness cutoff to the retrieved scores accepted 16 Qwen answers with one mismatch, and 55 Llama answers with seven. [Retrieval contrasts](retrieval/answer-confidence/comparisons.csv) · [Fixed thresholds](retrieval/answer-confidence/policies/thresholds.csv)

We tested a natural combination of uncertainties. Let *h* be the estimated probability that the top passage is the benchmark support. We interpolated the original closed-book estimate and an official-support-trained estimate applied to the retrieved passage, weighting the latter by *h*. The support probability was informative for passage identity, yet this mixture did not improve consistently on calibration trained directly with retrieval. On SQuAD it actually reduced Llama's AUROC by .008 [−.016, −.001] relative to giving the unweighted official-support-trained detector the retrieved passage. The question “did I retrieve the designated paragraph?” has a different outcome from “does this paragraph help me check the candidate?” [Mixture and per-question predictions](retrieval/answer-confidence/predictions.csv.gz)

### Spending a limited verification budget

Before looking at the evidence results, we fixed a budget of 128 passage checks per 512 answers. Rank candidates by how close their closed-book probability of correctness is to .5. Verify the 128 closest and replace only their probabilities with the retrieved-evidence estimates. For the remaining 384, preserve the closed-book probabilities. The model's answer text always stays fixed.

| Test set | Model | Brier, check none | Check 25% at random, expected Brier | Check 25% closest to .5 | Check all | Share of full Brier improvement obtained |
|---|---|---:|---:|---:|---:|---:|
| SciQ | Qwen | .1684 | .1490 | .1391 | .0907 | 37.7% |
| SciQ | Llama | .1886 | .1693 | .1558 | .1113 | 42.5% |
| SQuAD | Qwen | .0667 | .0587 | .0381 | .0346 | 89.1% |
| SQuAD | Llama | .1190 | .1026 | .0846 | .0533 | 52.3% |

At equal numbers of checks, targeted allocation improved strict Brier over random selection in each cell. The paired gains were .0099 [.0009, .0194] and .0135 [.0050, .0224] on SciQ (Qwen and Llama), and .0206 [.0139, .0287] and .0180 [.0102, .0254] on SQuAD. An exploratory alternative checked the 128 answers with the highest predicted error probability. Targeting estimates near .5 beat this alternative on SQuAD with both checkpoints. The corresponding SciQ intervals included zero. A very likely error may be easy to classify already, even when there is good reason to withhold it. The simulated savings concern verifier calls; end-to-end service latency was not measured. [All budgets, labels and intervals](retrieval/answer-confidence/budget.csv) · [Design and later exploratory comparison](budget-protocol.md)

The targeting advantage over random checks also had positive intervals in all four containment analyses. The share of the all-checked improvement recovered under this label ranged from 42.1% to 81.2%. All intervals in this budget analysis are pointwise and conditional on the realized allocations. The policy uses batch ranks, so a streaming service would need to fix and validate an equivalent operating threshold.

![Brier improvement recovered by checking the most uncertain answers at each budget on Qwen and Llama, compared with a uniformly allocated verification budget.](retrieval/answer-confidence/budget.png)

## Can agreement across samples detect a consistently wrong answer?

We reused four previously sampled answers and one greedy answer per checkpoint for 768 NQ questions. A frozen DeBERTa-large-MNLI judged answer pairs in both directions, evaluating 20,322 distinct directed pairs on the Colab L4. We computed agreement with the greedy answer and entropy of the four semantic clusters. Each error detector was fitted on the opposite checkpoint and the opposite question fold. Adding semantic agreement to token confidence and lexical agreement changed strict correctness AUROC by −.0041 [−.0107, .0023] on Qwen and +.0011 [−.0027, .0054] on SmolLM. Four draws give only a coarse approximation of semantic entropy. [NLI definitions and results](semantic-evaluation.md) · [Lexical baseline](archive-transfer.md)

For Qwen, all four sampled answers agreed in meaning with the nonempty greedy answer on 71 questions. Of these, 42 failed exact match and 40 failed containment. For SmolLM the counts were 36 and 34 of 73. A likelihood-based score still ranked strict matches above mismatches with AUROC .669 and .707 inside these small unanimous groups. Among those examples were both a clear entity disagreement and “USA” versus “United States,” which received a mismatch under both automatic rules. This is a concrete reason to adjudicate whether an apparently consistent error is a misconception, a plausible alternative or a reference artifact. [Unanimous groups and individual examples](semantic-evaluation.md)

## Prior work and claim limits

Previous studies have estimated correctness from self-verification, answer likelihood relative to a prompt-free prior, and consistency across generated meanings. Recent work also shows that changing a scoring protocol can reverse confidence rankings on fixed answers. We therefore evaluate each extra signal against a verifier with access to the same question and answer, and reserve novelty judgments for specific empirical effects. [Related-work review covering eleven primary studies](../../research/generated-answer-error-detection.md) · [Protocol sensitivity](https://arxiv.org/html/2605.27752) · [Semantic entropy](https://doi.org/10.1038/s41586-024-07421-0)

Retrieval-based calibration, context sufficiency for abstention, and allocating retrieval to selected queries all have close precedents. Our evidence branch scores the *same previously generated answer* across information conditions. Its retrieval-budget analysis compares probability error at equal numbers of passage checks. Any gain needs to be interpreted in light of that particular endpoint, model size and library. [Machine-reading calibration](https://arxiv.org/abs/2203.10623) · [Sufficient Context](https://arxiv.org/abs/2411.06037) · [Know Before You Fetch](https://arxiv.org/abs/2606.29959)

## Publication assessment

I would develop the independent replication of the tokenization effect into a methods or Findings-style submission. The same natural answers give substantially different raw error rankings depending on which ending event is scored, while the improvement beyond ordinary verification is tiny. The evidence combines two natural-answer benchmarks, earlier controlled candidate experiments, a sparse-feature intervention and cheaper predictive baselines. The free-answer raw-effect replication applies to Llama. The prespecified criteria for a general new stopping-based detector failed. The budgeted fixed-answer verifier is a practical secondary contribution. It needs independent factual grading and retrieval from a realistic corpus before a broader deployment claim.

## Future directions

1. **Disentangle ambiguity from factual ignorance on the same answer.** Construct pairs of questions before running the model. One version names the intended entity or time period, and one leaves two interpretations plausible. Give two independent readers the question without the reference passage and record acceptable answers, alternate readings and which clarification resolves them. Repeat with the intended passage. Hold out entity families; a split by question string alone can leak a fact. A useful detector should choose between asking for clarification, checking a fact and withholding an answer. This directly tests topic A in the original project. The methane example gives a concrete item-construction pattern. [Original directions](../../EMNLP%202026%20Uncertainty%20Papers%20Landscape%20%26%20Directions.md)
2. **Test internal features on genuinely consistent errors.** Collect a fresh cohort where four or more independently sampled answers agree. Have readers distinguish aliases, partial answers, genuine misconceptions and unsupported assertions before revealing model scores. Compare a frozen entity-recognition readout and the two line-ending features to a likelihood-plus-verification baseline. Cross the *same* answer with relevant, irrelevant and conflicting evidence. In an intervention, measure both the chance of stopping and the chance of selecting the correct next content token conditional on continuing. This gives topic B an outcome on which controlling the output format earns no credit. [Prior steering experiments](../termination/experiments/latent-steering/README.md)
3. **Validate the passage-check budget in a realistic corpus.** Use a fixed external index that sometimes lacks any adequate evidence, allow multiple valid passages, and grade whether each passage helps verify the proposed answer. Freeze the access budget and batch policy in advance. Compare uniform checks, checks of the highest-error items, and checks near .5 at equal measured latency or tokens. Include a separate endpoint for correcting an answer after checking it. A large verification gain on an unchanged answer alone does not establish a gain from revision.
4. **Recalibrate for the deployment decision.** Choose an acceptable error rate and annotate a fresh sample from the intended workload. Split it into calibration and independent evaluation sets. Report the fraction of all queries the system can answer at that rate, the numerator and denominator of accepted errors, and calibration across answer lengths and question types. The nominal .80 policy on WebQuestions and the unavoidable error floor on SQuAD make a fixed 50%-coverage target a poor substitute for this test.

## Reproduction and reusable outputs

The raw row files identify questions, model answers, aliases, question swaps, available features and labels. Each GPU run has a dated-study context, a pinned model and dataset revision and a SHA-256 record. Only public checkpoint and benchmark data were used. The main estimator exports portable weights for each generator, together with source training means, scales and medians. The prediction CLI reproduced all held-out primary probabilities for all three generators. Its `p_error` estimates the probability of failing the chosen reference rule under the learned calibration. [Rerun commands](reproduce.md) · [Prediction CLI](analyze.py) · [Example frozen Qwen detector](outputs/fresh/qwen-detectors.json)

Colab MCP executed the experiments on an NVIDIA L4. The nine closed-book model–dataset runs generated 6,912 answers. Six evidence runs generated another 3,072, for **9,984 new model–question answers**. This count excludes repeated rescoring, the separate 1,536-answer archived sampling analysis, the development smoke tests and the BoolQ reanalysis. Measured wall times for the recorded main, evidence, sparse replay and NLI stages sum to approximately 57 minutes, including model loading. The two 71-item supplemental retrieval scores did not record elapsed time. The raw main, evidence, SAE, supplemental, NLI and PopQA files were transferred back and verified against SHA-256 digests.

For an unlabeled question, `python evidence_qa.py check` generates an answer, ranks a user-supplied passage library or accepts an existing retrieval result, and emits closed-book and evidence-assisted estimates. A Colab end-to-end smoke test with Qwen returned “mars” for the Red Planet, retrieved the relevant passage from a two-paragraph library, and changed estimated reference-mismatch risk from .090 to .062. That single example checks the software path. The tables above measure performance. [Score a new question](evidence_qa.py) · [Executable example](reproduce.md)

The follow-up varies whether the verifier can retrieve each answer's designated source. It includes an independent BoolQ replication and a new SciQ test of the demonstrated answer ending. [Source-withdrawal study](../missing-evidence/final-report.md)
