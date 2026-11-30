# Four-draw semantic agreement and held-out answer risk

**Replacing string equality with a bidirectional entailment model changed the agreement score on 92/768 Qwen questions and 101/768 SmolLM questions. It produced little incremental improvement in predicting exact reference matches.** Conditional on lexical agreement and token-likelihood features, the estimated accuracy-ranking AUROC changed by −0.0041 for Qwen and +0.0011 for SmolLM. Both paired intervals include zero.

## What was tested

Use four archived stochastic answers and the greedy answer on each of 768 shared NQ-Open questions for each generator. Score semantic equivalence with Microsoft DeBERTa-large-MNLI using strict entailment in both directions on question-plus-answer strings. For each greedy answer measure the fraction of four draws that agree, then compute normalized entropy of the four-draw semantic clusters. The greedy answer is excluded from the entropy calculation. Keep uncensored, capped and empty cases using the shared feature conventions. The [frozen protocol](semantic-protocol.md) details the order, identity shortcuts and complete-link clustering. [Discrete semantic entropy precedent](https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750/)

The NLI scorer processed 20,322 unique directed pairs on a Colab NVIDIA L4 in 100.3 s, using FP32, batch 64 and no truncation. Longest encoded pair was 68 tokens. The two sets of 768 rows were SHA-256 verified after transfer. The original generation cost for four draws per question is additional. The classifier can mistake unrelated names for equivalents or miss genuine paraphrases. Its cluster entropy is a four-draw empirical approximation. [GPU run metadata](outputs/semantic/nli.jsonl.meta.json) · [Pair decisions and clusters](outputs/semantic/nli.jsonl.gz)

For each destination checkpoint, train the logistic calibrator on the other checkpoint and a disjoint half of the questions, reversing halves to score all 768 destination questions. The shared baseline uses answer token likelihood, length and censoring indicators. Each agreement extension includes the fraction of draws agreeing with the greedy answer and the empirical entropy over four draws. The column marked “both” adds lexical and semantic features to the likelihood baseline. The primary test holds the lexical features fixed. Intervals resample questions while retaining the held-out prediction from its original fit, conditional on these folds and fitted calibrators. Labels compare with dataset references, using whole-answer normalized match as primary and containment as secondary. [Original checkpoint-transfer design](archive-transfer.md)

| Destination | Base AUROC | + lexical | + semantic | + both | Both minus lexical, 95% interval | Brier change, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | .8602 | .8598 | .8599 | .8557 | −.0041 [−.0107, +.0023] | +.0021 [−.0007, +.0050] |
| SmolLM2-1.7B | .8804 | .8834 | .8859 | .8845 | +.0011 [−.0027, +.0054] | −.0003 [−.0009, +.0002] |

For containment, the AUROC changes were −.0032 [−.0094, +.0036] and +.0026 [−.0035, +.0099], respectively. Lexical and semantic greedy-agreement fractions had Pearson correlation .914 and .920. A future study with more draws, instruction-tuned generators and meaning-based correctness labels could obtain different results. These data do not support an incremental-utility claim for this NLI baseline on this cohort. [Complete scores](outputs/semantic/metrics.csv) · [Paired intervals](outputs/semantic/contrasts.csv)

## What happens when all four draws agree?

The subgroup contains nonempty greedy responses with all four draws agreeing with the greedy answer under the stated rule. The existing baseline was frozen. Subgroup AUROC measures how often it ranks a matching response above a mismatch *within* that group.

| Destination | Agreement rule | Questions | Strict matches | Strict misses | Containment misses | Strict baseline AUROC |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Literal after outer stripping | 44 | 22 | 22 | 22 | .715 |
| Qwen | Normalized string | 49 | 23 | 26 | 26 | .684 |
| Qwen | Bidirectional NLI | 71 | 29 | 42 | 40 | .669 |
| SmolLM | Literal after outer stripping | 41 | 26 | 15 | 15 | .697 |
| SmolLM | Normalized string | 51 | 31 | 20 | 20 | .750 |
| SmolLM | Bidirectional NLI | 73 | 37 | 36 | 34 | .707 |

Two examples show why interpreting all these misses as hallucinations would misstate the endpoint. On NQ item 3046, Qwen's greedy answer and all four draws say “einstein” for the question about the objective correlative theory; the dataset gives “T.S. Eliot”. On item 2430 SmolLM consistently uses a capitalization of “USA”, while the reference gives “United States”. The scores count misses in both cases. Agreement detects stability under this sampling policy. It cannot, on its own, establish the reason for a mismatch. The subgroup statistics have small denominators and summarize two specific checkpoints. [Subgroup output](outputs/semantic/four-agree.csv)

## Reproduce

From the project folder `pipeline/error-detection`, run the GPU and CPU stages below. The input contains only questions, IDs, model identifiers and archived response text. The CPU analysis joins the outcomes after NLI prediction. [Source including the input preparation command](semantic_agreement.py)

```bash
python semantic_agreement.py score outputs/semantic/input.jsonl.gz --out outputs/semantic/nli.jsonl.gz --batch 64
python semantic_agreement.py evaluate ../termination/experiments/generated-errors/outputs/qwen-generated768.json ../termination/experiments/generated-errors/outputs/smol-generated768.json --nli outputs/semantic/nli.jsonl.gz --out outputs/semantic
```

