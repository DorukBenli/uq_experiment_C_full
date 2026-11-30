# Can the archived features detect a wrong BoolQ decision?

**The answer margin already detected most errors that this score could identify.** In the passage condition, the calibrated margin and answer polarity ranked correct choices above errors with AUROC 0.855. Adding the frozen ten-feature score gave 0.851. The paired change was −0.004, with a 95% interval from −0.026 to +0.010. The comparison gives little support for pursuing this feature set as a better binary error detector on this model.

## Endpoint and data

This is a retrospective reanalysis of saved Llama-3.1-8B base GPU measurements. The original experiment evaluated a supplied correct assignment against a supplied wrong assignment. Here each individual question contributes one actual model decision per context. The answer is the higher-probability of the two allowed one-token continuations, ` yes` and ` no`. An error means that the chosen token disagrees with the BoolQ label. A free-text generator could output another string, abstain, or elaborate. Its behavior requires separate measurement. [Archive design and provenance](../../termination/experiments/binary-transfer/README.md) · [Analysis protocol recorded before computing these endpoints](protocol.md)

The archive contains 1,024 measurements on 256 distinct questions: two candidate answers and two versions of each prompt. The original sampling pairs one yes-labeled question with one no-labeled question, excludes repeated passages and questions, and fixes the references and demonstrations. The ten SAE features, their signs and their original training normalization were fixed before loading BoolQ. They were selected on a different QA dataset, TriviaQA, against AlignScore. Use of this particular archive and subset was informed by the positive earlier assignment experiment.

## Detector

For each context let *m* be the saved log probability of yes minus that of no. The baseline predicts correctness from the absolute value of *m* and the model's chosen answer. In a tie the model decision rule chooses no. One extension adds the chosen answer's signed, standardized ten-feature sum minus the competitor's sum. This requires encoding both continuations. The other extension adds the competing context's yes/no margin oriented toward the current answer. Positive values then indicate support from the alternative prompt. In the question-only condition the verifier has access to additional reference evidence.

Each specification uses an L2 logistic regression, C = 1, and training-only feature standardization. Four shuffled folds split on original pair ID, so the held-out set for each fit contains 64 questions. Each question contributes exactly one out-of-fold estimate per model and context. Estimates and differences use 1,000 paired nonparametric bootstrap draws of whole pairs within their fixed folds, refitting the complete set of scalers and models in each draw. These are pointwise percentile intervals conditional on this sample design and fold partition. Risk@50% is the incorrect fraction among the 128 most confident predictions. [All out-of-fold predictions](outputs/oof.csv) · [Intervals and pairwise differences](outputs/metrics.csv)

| Context and available evidence | Inputs | AUROC ↑ | Brier ↓ | Error risk at 50% coverage ↓ |
|---|---|---:|---:|---:|
| Passage | Margin and chosen polarity | .855 | .103 | 2/128 (1.6%) |
| Passage | Baseline + frozen SAE score | .851 | .104 | 2/128 (1.6%) |
| Passage | Baseline + question-only answer support | .859 | .101 | 2/128 (1.6%) |
| Question only | Margin and chosen polarity | .696 | .209 | 30/128 (23.4%) |
| Question only | Baseline + frozen SAE score | .690 | .210 | 31/128 (24.2%) |
| Question only, then verified with passage | Baseline + passage answer support | .931 | .103 | 7/128 (5.5%) |

The primary passage baseline had AUROC interval [.783, .896], Brier interval [.082, .128] and risk@50% interval [0, .063]. Adding the SAE score changed Brier by +.0013 [−.0029, +.0070] and risk@50% by 0 percentage points [−1.6, +2.3]. Adding the question-only margin to the passage detector changed AUROC by +.0032 [−.0188, +.0259]. Conversely, giving the verifier access to the passage while grading the earlier closed-book choice improved AUROC by +.235 [+.177, +.322], reduced Brier by .106 [.081, .134], and reduced risk@50% by 18.0 percentage points [10.2, 24.2]. Access to evidence is responsible for much of the latter comparison's practical value. Its interpretation assumes that an appropriate passage is available at verification time.

## What a changed answer tells us

| Effect of adding the passage | Questions | Share |
|---|---:|---:|
| Both answers correct | 150 | 58.6% |
| Both answers wrong | 32 | 12.5% |
| Wrong without the passage, correct with it | 65 | 25.4% |
| Correct without the passage, wrong with it | 9 | 3.5% |

The model disagreed across contexts on 74 questions. A changed answer is a useful warning for the earlier closed-book response in this cohort, 65/74 wrong (87.8%). For the later passage-supported response the same warning flags 9/74 wrong (12.2%), below the 32/182 (17.6%) error rate among stable responses. A verifier should record *which answer* it is scoring and *which evidence* each score used. Agreement still leaves 32 shared errors. [Subgroup counts](outputs/agreement.csv)

## Limits and next test

The balanced-reference cohort had 41 passage errors and 97 closed-book errors, and came from one English dataset and one checkpoint. A true/false-balanced sampler changes the prevalence of answers and potentially their difficulty, which matters for absolute calibrated probabilities. Four passage and eleven question-only probabilities tied in the archived precision. Assigning all ties to yes would change the overall error counts from 41 to 39 and from 97 to 94. The primary analysis followed its initial tie rule. The intervals do not address changes in model, prompt, retriever, precision or SAE selection. This is an observational readout comparison. No intervention establishes that a feature causes uncertainty.

A direct follow-up would first freeze a closed-book generation, then score that identical answer under independently obtained supporting evidence, irrelevant passages matched for length and topic, and genuinely conflicting passages labeled by a reader. Measure the incremental discrimination and Brier score above a same-budget likelihood verifier. Ground-truth passages in this archive make retrieval quality essentially ideal. Testing retrieved evidence on unseen questions and comparing against direct answer revision would establish whether to verify, revise, abstain, or return the original answer.

## Reproduction

From the repository root, run the command below. The archived input SHA-256 is `8f2fee870eb827d0a5b8d80fa91bd8af498a6fa4f92b63e01d9bb1a99c160824`. This downstream analysis used NumPy 1.26.4, pandas 3.0.0, SciPy 1.17.0 and scikit-learn 1.8.0. It reads saved GPU outputs and runs the statistical fits on CPU.

```console
python uq_experiment_C_full/pipeline/error-detection/evidence_analyze.py boolq
```

