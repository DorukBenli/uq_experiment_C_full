# Four draws and a stopping score as error detectors

On 768 NQ-Open questions, a detector learned on another checkpoint ranked a model's own exact-match successes above its mistakes with AUROC .860 on Qwen2.5-1.5B and .880 on SmolLM2-1.7B. It used greedy content-token likelihood, answer length and generation flags. Adding agreement across four draws changed AUROC by less than .004 on either checkpoint. Stopping probability contributed no detectable ranking gain beyond that combination. [Full point estimates](outputs/archive/metrics.csv) · [Paired confidence intervals](outputs/archive/contrasts.csv)

## Design

For each checkpoint, each saved question has one greedy response and four previously sampled responses. Grade the greedy response against all benchmark aliases, using normalized whole-answer match as primary and whole-alias containment as a sensitivity analysis. Estimate its probability of satisfying that reference rule. Use a hash of normalized questions to partition the 768 questions into two balanced folds. To predict either half on one checkpoint, train solely on the opposite half and opposite checkpoint. Concatenate the two sets of held-out predictions. Each fitted calibrator therefore sees 384 training questions. This reuses an existing NQ cohort, and related entities or facts can occur on both sides of the split.

The base fit uses emitted token count, mean and minimum token log probability, and empty, capped and unclean-boundary flags. The archived records lack emitted vocabulary entropy. The agreement extension adds the share of four normalized draws equal to the nonempty greedy answer and the empirical entropy of the normalized draw strings divided by log(4). The stopping extension adds clipped log odds of an output boundary on the saved greedy path. Four draws sample lexical variation coarsely. Distinct strings may express equivalent answers. Every fit uses source-only medians and scaling and fixed L2 logistic regression. Intervals resample target questions 2,000 times with shared multiplicities and condition on the trained source fits. [Evaluation details](evaluation-protocol.md) · [Held-out probabilities](outputs/archive/predictions.csv.gz)

## Exact-match results

| Held-out checkpoint | Detector | AUROC ↑ | Brier ↓ | Error at 50% coverage ↓ | AURC ↓ |
|---|---|---:|---:|---:|---:|
| Qwen | Greedy-token baseline | .8602 | .0699 | .8203 | .7624 |
| Qwen | Baseline + four-draw agreement | .8598 | .0704 | .8203 | .7609 |
| Qwen | Agreement + stopping | .8586 | .0710 | .8177 | .7572 |
| SmolLM | Greedy-token baseline | .8804 | .0766 | .7812 | .7265 |
| SmolLM | Baseline + four-draw agreement | .8834 | .0739 | .7865 | .7203 |
| SmolLM | Agreement + stopping | .8809 | .0736 | .7865 | .7173 |

Agreement versus the baseline changed AUROC by −.0004 [−.0084, +.0078] on Qwen and +.0030 [−.0066, +.0129] on SmolLM. It improved SmolLM Brier by .0028 [.0005, .0050], while Qwen Brier rose .0005 [−.0026, +.0037]. Adding stopping to the agreement model changed AUROC by −.0012 [−.0159, +.0113] on Qwen and −.0025 [−.0163, +.0104] on SmolLM. The containment sensitivity produced the same qualitative pattern, including SmolLM's Brier improvement.

The greedy responses produced only 76/768 exact matches on Qwen and 88/768 on SmolLM. Of the 384 responses selected by the baseline, 69 and 84 matched. Even an oracle retaining 384 answers would make at least 308 or 296 reference-label errors, respectively. Ranking, absolute predicted correctness and the error rate at a requested coverage answer different deployment questions. Each depends on the target reference policy and response population.

## Reproduction

From the repository root, run the following as one command.

```console
python uq_experiment_C_full/pipeline/error-detection/analyze.py archive uq_experiment_C_full/pipeline/termination/experiments/generated-errors/outputs/qwen-generated768.json uq_experiment_C_full/pipeline/termination/experiments/generated-errors/outputs/smol-generated768.json --out uq_experiment_C_full/pipeline/error-detection/outputs/archive
```
