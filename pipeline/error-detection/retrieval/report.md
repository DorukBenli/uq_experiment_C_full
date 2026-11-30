# Can retrieved evidence identify errors in a fixed answer?

Fitting on 512 SciQ training questions and checking each previously generated answer against a question-retrieved passage improved error detection on both held-out benchmarks and both GPU checkpoints. Exact-match AUROC improved by **0.107–0.139** across the four model–benchmark settings. A separate predictor raised transferred AUROC for identifying the benchmark passage from **0.755 to 0.860** by adding the lead over the runner-up to the top similarity score. Feeding that retrieval confidence into the answer detector, either as two extra features or through a prespecified mixture, yielded no consistent additional benefit. [Answer results](answer-confidence/comparisons.csv) · [Retrieval results](support-recovery/comparisons.csv)

## Library and ranking

Each benchmark split supplied 512 unique passages. The known benchmark support was always present somewhere in the library. We indexed text with TF-IDF word unigrams and bigrams and ranked every passage by cosine similarity to the original question. The query used neither proposed answers nor benchmark annotations. We joined benchmark passage identities to the finished ranking for evaluation. No top scores were tied. [Protocol](../retrieval-protocol.md) · [Implementation](../retrieval_eval.py)

| 512-question cohort | Reference at rank 1 | Reference in top 5 | Mean reciprocal rank | Distinct first-place passages |
| --- | ---: | ---: | ---: | ---: |
| SciQ train | 457 (89.3%) | 494 (96.5%) | 0.923 | 461 |
| SciQ test | 472 (92.2%) | 494 (96.5%) | 0.941 | 473 |
| SQuAD validation | 392 (76.6%) | 467 (91.2%) | 0.834 | 407 |

On SQuAD, 71 of the 120 misses selected another paragraph from the correct article. An article-level evaluation would therefore count 463 hits. The passage-identity endpoint treats these 71 as misses. The held-out corpus has 48 articles, and its largest article contributes 28 questions. [Retrieval audit](retrieval.csv)

The most confident SQuAD miss illustrates the distinction. Question 9561 asks why the Scottish Parliament sends a final bill to the monarch. The retriever ranked a paragraph describing the final parliamentary vote first, with estimated support probability 95.2%. The benchmark paragraph explaining royal assent ranked second. The selected excerpt describes the right legislative process but stops before the step the question asks about. This example was selected by the highest gate score among known retrieval misses. [Per-question ranks](squad_val.index.jsonl) · [Pinned SQuAD data](https://huggingface.co/datasets/rajpurkar/squad/tree/7b6d24c440a36b6815f21b70d25016731768db1f)

## Cross-benchmark retrieval uncertainty

We fitted standardized logistic regression with fixed regularization on SciQ training labels indicating whether top-1 equaled the official support. The two predictors use either the top cosine alone or that cosine and its margin over second place. All probabilities below come from the original source-fitted classifiers. The reported 95% intervals use 2,000 paired bootstrap draws of whole target articles on SQuAD and distinct target supports on SciQ. These intervals condition on the fitted coefficients and the indexed library. [Frozen coefficients](support-recovery/coefficients.json)

| Held-out set | Detector | AUROC | Brier score | Benchmark misses at 50% coverage |
| --- | --- | ---: | ---: | ---: |
| SciQ test | Top cosine | 0.904 | 0.0528 | 1 / 256 (0.4%) |
| SciQ test | Cosine and margin | 0.930 | 0.0497 | 0 / 256 (0.0%) |
| SQuAD validation | Top cosine | 0.755 | 0.1564 | 30 / 256 (11.7%) |
| SQuAD validation | Cosine and margin | 0.860 | 0.1305 | 11 / 256 (4.3%) |

On SQuAD the paired margin increment was **+0.105 AUROC** [0.056, 0.159], **−0.0259 Brier** [−0.0376, −0.0161], and **−7.4 percentage points in risk at 50% coverage** [−12.2, −3.1]. Its mean estimated support probability was 73.4% and the observed recovery rate was 76.6%. On SciQ test the increment was smaller: +0.026 AUROC [−0.001, 0.060] and −0.0031 Brier [−0.0072, 0.0010]. The SciQ margin detector observed zero top-half misses; its bootstrap interval for top-half risk extended to 0.8%. [Paired comparisons](support-recovery/comparisons.csv) · [Per-question predictions](support-recovery/predictions.csv.gz)

## Error detection on the fixed answer

Qwen2.5-1.5B and Llama-3.1-8B each generated a single greedy short answer with a five-shot closed-book prompt on a Colab NVIDIA L4. The closed-book detector used generation likelihood, entropy, answer length and termination flags, closed-book answer replay likelihoods, and a two-order True/False verifier. The retrieval-trained detector added the same answer's length-normalized and total log likelihood with the top-ranked passage, its evidence-conditioned verifier confidence, and two lexical overlap measures. Its training questions used the identical retrieval procedure. We fitted fresh coefficients for each checkpoint and grading rule using SciQ training examples only. A SHA-256 identity check joined cached context scores to the retrieved passage. For the 71 additional SQuAD passages per checkpoint, we ran fresh GPU scorer forwards on the frozen answers. [Model and scoring protocol](../evidence-protocol.md) · [Fitted detectors](answer-confidence/coefficients.json)

| Exact-match test | Closed → retrieved AUROC (paired change, 95% CI) | Closed → retrieved Brier (paired change, 95% CI) | Errors among most confident 256 |
| --- | --- | --- | ---: |
| Qwen · SciQ | 0.832 → 0.939 (+0.107 [0.079, 0.136]) | 0.168 → 0.091 (−0.078 [−0.096, −0.059]) | 68 → 36 |
| Llama · SciQ | 0.786 → 0.908 (+0.122 [0.092, 0.154]) | 0.189 → 0.111 (−0.077 [−0.096, −0.058]) | 60 → 32 |
| Qwen · SQuAD | 0.841 → 0.951 (+0.110 [0.060, 0.171]) | 0.067 → 0.035 (−0.032 [−0.046, −0.021]) | 220 → 216 |
| Llama · SQuAD | 0.827 → 0.966 (+0.139 [0.102, 0.175]) | 0.119 → 0.053 (−0.066 [−0.083, −0.049]) | 188 → 179 |

The SQuAD answers were generated without the passage that annotators saw. Only 41 Qwen answers and 78 Llama answers matched a reference exactly. At a mandatory coverage of 256 answers even a perfect ranking would accept at least 215 Qwen errors and 178 Llama errors. The retrieved detector accepted one more error than that theoretical minimum for each model. The paired change in the Qwen top-half risk was −1.6 percentage points [−3.3, 0.4]. The Llama change was −3.5 points [−6.4, −0.8]. Alias containment gave the same directional AUROC and Brier improvements in all four settings, with SQuAD AUROC gains of 0.123 and 0.150 for Qwen and Llama. [Full metrics](answer-confidence/metrics.csv) · [Paired intervals](answer-confidence/comparisons.csv)

Retrieval failures were consequential on SciQ. For the 472 hits, strict Brier fell from 0.166 to 0.076 on Qwen and from 0.187 to 0.099 on Llama. For the 40 misses it rose from 0.195 to 0.258 on Qwen and from 0.209 to 0.261 on Llama. On SQuAD the 120 misses had lower answer-match prevalence, and the Brier scores under the two conditions were close on these questions. These are retrospective descriptive subgroups of the same questions and fixed responses, defined by the benchmark passage identity. [Conditional results](answer-confidence/conditional.csv)

## Does confidence in the retrieval improve confidence in the answer?

We evaluated one formula specified after seeing the retrieval endpoint and before seeing the held-out answer outcomes. Let *h* be the SciQ-trained probability of recovering the benchmark support. The mixture outputs *h p₁ + (1 − h) p₀*, where *p₁* comes from an answer detector trained with official support and evaluated with the retrieved passage and *p₀* comes from the closed-book detector. The mixture adds no trainable parameter. A separate retrieval-trained comparator included both cosine and margin as additive features. [Prospective formula and comparisons](../retrieval-protocol.md)

The mixture produced no reproducible gain over either retrieval-trained comparator. Strict SQuAD AUROC changed by **−0.008 [−0.016, −0.001] for Llama** and **−0.005 [−0.019, 0.011] for Qwen** versus retrieval-trained confidence without the retrieval scores. Against the oracle-trained detector deployed naïvely with the retrieved passage, the SQuAD Llama mixture also worsened Brier by **+0.006 [0.002, 0.009]**. Its small SciQ Llama Brier advantage over that same naïve comparator was −0.004 [−0.008, −0.001]. Appending cosine and margin to the retrieval-trained detector yielded exact-match AUROC changes between −0.001 and +0.002 across the four settings. The loss on SQuAD also appeared under Llama containment. All tested mixture and comparator predictions are retained. [Paired comparisons](answer-confidence/comparisons.csv) · [Per-question probabilities](answer-confidence/predictions.csv.gz)

Being uncertain about the identity of the retrieved passage provides one reason to discount it. In this experiment an alternative passage sometimes supplied related content, the answer could be correct from the model's prior knowledge, and the evidence-conditioned verifier already inspected the actual passage. These are possible explanations for the difference between the two endpoints. The experiment itself establishes that identifying top-1 retrieval misses accurately did not guarantee better downstream confidence via either tested combination.

## Interpretation and literature

The margin quantifies competition within this particular library. On SQuAD a paragraph with a large cosine sometimes has a similarly strong competitor, often in the same article. Expanding the corpus, changing the passage boundaries, or omitting the official support can alter both cosine scores and margins. Multiple valid evidence paragraphs would also change the appropriate labels.

Retrieval uncertainty and passage utility already have substantial precedent. Cohen et al. estimated confidence in the relevance scores of neural retrieval models. Perez-Beltrachini and Lapata trained a passage-utility ranker for a target QA system and evaluated answer uncertainty in retrieval-augmented QA. The present TF-IDF study supplies a cheap empirical comparator in a benchmark-enriched corpus. Its evidence does not establish an original retrieval statistic. [Cohen et al., SIGIR 2021](https://arxiv.org/abs/2105.04651) · [Perez-Beltrachini and Lapata, TMLR 2025](https://arxiv.org/abs/2502.18108)

Prior work also combines signals across stages. Dhuliawala et al. studied calibration of retrieval and reading in open-domain QA and claim verification. Joren et al. used a context sufficiency rater and model self-rated answer confidence to train a predictor for selective answering. Dong et al. compared retrieval-budget allocation with equal-budget policies and measured the resulting answer accuracy. Our downstream question is how reliably retrieved evidence helps verify a closed-book answer whose text is already fixed. [Dhuliawala et al., 2022](https://arxiv.org/abs/2203.10623) · [Joren et al., section 5.1](https://arxiv.org/html/2411.06037) · [Dong et al., 2026, v2](https://arxiv.org/abs/2606.29959v2)

The paired empirical result supports post-generation evidence checks in this library and documents a failed transfer from retrieval certainty to answer certainty. The experiment used small benchmark-derived corpora, exact and containment reference matching, two checkpoints, and one transfer benchmark for answer detection. A follow-up would hold the questions and answers fixed while expanding the library with same-topic paragraphs, include questions without their official support, and have human assessors independently judge whether the retrieved passage supports the claim. That permits a direct test of whether evidence sufficiency predicts the benefit of trusting the verifier.

## Reproduction

Run the commands in the parent directory of this report, alongside `retrieval_eval.py`. The index command consumes the pinned upstream parquet files. The audit command reads the supplied manifests, reproduces the retrieval-recovery results and writes the coefficients used by the two-stage detector. [SciQ revision](https://huggingface.co/datasets/allenai/sciq/tree/2c94ad3e1aafab77146f384e23536f97a4849815) · [SQuAD revision](https://huggingface.co/datasets/rajpurkar/squad/tree/7b6d24c440a36b6815f21b70d25016731768db1f)

```bash
python retrieval_eval.py index --sciq-train SCIQ_TRAIN.parquet --sciq-test SCIQ_TEST.parquet --squad-val SQUAD_VALIDATION.parquet --out retrieval
python retrieval_eval.py audit --index retrieval --out retrieval/support-recovery --boot 2000
```

For each checkpoint, the GPU score command consumes its frozen SQuAD answers and the 71 retrieved passages absent from the two existing passage conditions. The analysis command accepts models separately or together. It checks question hashes, passage hashes, and the answer hash attached to each additional score. SciQ inputs reuse the previously measured likelihood and verifier scores for precisely the passage selected by the new search.

```bash
python retrieval_eval.py score --inputs MODEL_SQUAD.jsonl --requests retrieval/squad_val.requests.jsonl --out MODEL_SQUAD_TOP1.jsonl --batch 8
python retrieval_eval.py analyze --inputs MODEL_SCIQ_TRAIN.jsonl MODEL_SCIQ_TEST.jsonl MODEL_SQUAD.jsonl --extras MODEL_SQUAD_TOP1.jsonl --index retrieval --out retrieval/answer-confidence --boot 2000
```
