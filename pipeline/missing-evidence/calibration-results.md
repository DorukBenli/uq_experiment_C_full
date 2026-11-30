# Answer confidence after withdrawing the source paragraph

Removing a question's designated source paragraph from retrieval made correct and incorrect answers harder to distinguish in all four checkpoint–dataset pairs. The frozen intact-trained verifier reduced its probability on answers matching the reference and increased it on mismatches. The average predicted correctness of all answers could stay nearly constant through this change. Training a detector on an equal mix of intact and incomplete evidence improved its exact-label Brier score on SciQ after withdrawal. The improvement did not replicate on SQuAD. [Frozen calibration protocol](calibration-protocol.md) · [Paired predictions](calibration/predictions.csv.gz)

## What was held fixed

Qwen2.5-1.5B and Llama-3.1-8B each answered the same 512 SciQ test and 512 SQuAD v1 validation questions closed-book. Each of these 2,048 model answers was verified twice. The library size was 512 paragraphs per dataset, with one unique designated paragraph per question. The intact state allowed all paragraphs. In the alternative state the index skipped the designated paragraph for that query and returned the highest-ranked remaining paragraph. TF-IDF weights and text generation stayed fixed. This models per-query availability. The same library supplied the other 511 candidate paragraphs for that question. [Corpus audit](corpus/audit.csv)

Removing the source changed the returned paragraph on 472/512 SciQ rows and 392/512 SQuAD rows. If the top result already missed the source, the runner-up and the top-to-runner-up retrieval margin could still change. An exact reference alias appeared in 440 intact SciQ results and 67 removed results, and in 395 intact SQuAD results and 21 removed results. An alias can appear without answering the question. SQuAD retained a paragraph from the same article on 270/512 removed rows. The new corpus assembly reused hash-matched archived forwards, including 71 previous extra SQuAD scores per model, and added 199 newly scored question–answer–passage triples per checkpoint. [Corpus audit](corpus/audit.csv) · [New Qwen scores](scores/qwen.jsonl) · [New Llama scores](scores/llama.jsonl)

The models estimate the probability of normalized benchmark correctness for the fixed answer. Closed uses closed-book features. Intact + strength adds evidence-conditioned answer likelihood, true/false judgments under both label orders, lexical overlap, top retrieval cosine, and the margin to the runner-up. Mixed + strength uses the same features, with paired intact and removed evidence during training. Each of the 512 SciQ training questions contributes total weight one. No removal flag or reference coverage enters the prediction. All destination rows are held out of fitting. SciQ has 512 independent source paragraph IDs for resampling. SQuAD has 48 article clusters. Intervals below are paired 95% percentile intervals over 2,000 draws, conditional on the trained heads and the selected collection. [Implementation](confidence.py) · [Fitted weights](calibration/heads.json)

## Discrimination can collapse while average confidence holds steady

In the table, “match” means an exact normalized reference match, and each pair reads from intact to removed. AUROC measures how often a correct answer receives a higher score than a mismatched answer. The final column is the change in the gap between the two class means, with its paired interval.

| Checkpoint and sample | Exact matches | Mean across all | Mean on matches | Mean on mismatches | AUROC | Change in class gap [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Qwen, SciQ | 248/512 | .496 → .400 | .834 → .564 | .178 → .245 | .941 → .810 | −.338 [−.382, −.298] |
| Llama, SciQ | 299/512 | .611 → .613 | .859 → .734 | .263 → .443 | .907 → .784 | −.306 [−.353, −.257] |
| Qwen, SQuAD | 41/512 | .080 → .082 | .574 → .289 | .037 → .064 | .950 → .802 | −.312 [−.395, −.231] |
| Llama, SQuAD | 78/512 | .187 → .226 | .753 → .531 | .086 → .171 | .965 → .839 | −.308 [−.367, −.259] |

![Correctness probability by presence of the source, separating reference matches, mismatches and the overall mean.](calibration/class-confidence.png)

All eight exact-label class-conditional shifts have intervals excluding zero in the directions shown. Applying the previous, looser containment definition and the corresponding source-trained weights gives the same directions, again with all eight intervals excluding zero. The small overall shifts in Llama/SciQ and Qwen/SQuAD have paired intervals [−.022, +.028] and [−.013, +.018], respectively. This is consistent with the weighted cancellation of the two class-specific shifts. Losing the source also raised exact Brier by .0316 to .0978 across the four settings. All four paired Brier intervals exclude zero. This is a comparison of confidence on identical generated answers, whose correctness labels stay fixed under the intervention. [Conditional changes](calibration/availability.csv) · [Paired changes in AUROC, Brier and separation](calibration/state_effects.csv)

An exploratory follow-up asked whether a fixed unlabeled question panel could reveal such a change. The standard deviation of the exact-label head's predictions fell in all four experiments, by .110 [.098, .121] on Qwen/SciQ, .103 [.089, .118] on Llama/SciQ, .040 [.016, .062] on Qwen/SQuAD, and .042 [.024, .058] on Llama/SQuAD. The interquartile range shrank on SciQ and grew on SQuAD. Even where the overall mean moved by less than .003, the mean absolute within-answer drift was .192 [.175, .211] for Llama/SciQ and .068 [.053, .085] for Qwen/SQuAD. Dispersion and paired drift thus detect a confidence distribution change on this panel. Its cause and the direction of its effect on real correctness still require evaluation. The choice to examine spread followed inspection of the labeled class-specific results. [Diagnostic protocol](monitor-protocol.md) · [Unlabeled analysis](confidence.py) · [Results](calibration/unlabeled-monitor.csv)

## Training with missing sources helps selectively

Lower Brier is better. The first three columns show each model's Brier after all sources are withdrawn. “Mixed minus intact” uses the same method features, checkpoint and target question, changing only the source training policy.

| Checkpoint and sample | Closed | Intact-trained | Mixed-trained | Mixed minus intact when removed [95% CI] | Mixed minus intact when available [95% CI] |
|---|---:|---:|---:|---:|---:|
| Qwen, SciQ | .1684 | .1890 | .1722 | −.0167 [−.0246, −.0090] | +.0063 [+.0010, +.0116] |
| Llama, SciQ | .1886 | .1891 | .1858 | −.0033 [−.0064, −.0005] | +.0004 [−.0031, +.0035] |
| Qwen, SQuAD | .0667 | .0665 | .0677 | +.0012 [−.0025, +.0045] | +.0029 [+.0001, +.0055] |
| Llama, SQuAD | .1190 | .1146 | .1131 | −.0015 [−.0039, +.0006] | +.0048 [+.0014, +.0086] |

The primary all-four improvement criterion failed. Qwen/SciQ also exceeded the prespecified +.01 intact noninferiority margin at its upper confidence bound. The ordinary intact-trained Qwen/SciQ verifier scored worse than Closed when all sources were withdrawn, by +.0206 [+.0065, +.0354]. All three other intact-versus-Closed full-removal intervals crossed zero. This matters in interpreting improvement over a miscalibrated verifier. The gain from mixed training for Qwen/SciQ brings it back near the strength of Closed. At 100% removal, all four Mixed versus Closed comparisons include zero. [Paired contrasts](calibration/contrasts.csv)

With containment labels, Mixed minus Intact after removal was −.0202 [−.0284, −.0125] on Qwen/SciQ, −.0010 [−.0037, +.0017] on Llama/SciQ, +.0022 [−.0015, +.0055] on Qwen/SQuAD, and +.0015 [−.0009, +.0038] on Llama/SQuAD. A fixed half-average of the Closed and intact-trained probabilities also competes effectively at full removal. In Qwen/SQuAD it improved Brier over Mixed by .0039 [.0011, .0071]. Mixed beat that fixed average with intact sources in all four settings. The prespecified cosine interaction terms did not yield a consistent further gain. All tested feature variants, labels, rates and comparisons are in the output. [Metrics](calibration/metrics.csv) · [Contrasts](calibration/contrasts.csv)

## Which queries lose their sources matters

For independent deletion with probability d, every question contributes a weighted average of its two observed losses. For AUROC, the roles of the correct and incorrect answer each have two possible retrieval states. The code evaluates all four pairings, with ties receiving half credit, giving the exact expected measure over possible masks. Break-even rates for Mixed + strength against Intact + strength differ by dataset. The estimated curves cross at 27% deletion on Qwen/SciQ, 11% on Llama/SciQ and 76% on Llama/SQuAD. Qwen/SQuAD favors the intact-trained head at both endpoints. These are dataset-specific point estimates. [All crossings](calibration/crossings.csv)

A supplementary sensitivity analysis allows source gaps to depend on the question. Each answer has an observed Brier change from switching source states. Summing the largest or smallest k changes yields sharp finite-cohort extrema for exactly k missing sources. The shaded region below covers all such assignments. Its extrema require correctness labels and only describe this benchmark. The two margin curves use an observable quantity to order deletions. [Sensitivity protocol](availability-sensitivity-protocol.md) · [Calculation](confidence.py)

![Four plots comparing intact-trained verification Brier against closed-book Brier as missing sources rise. The shaded range spans the possible assignments.](sensitivity/availability.png)

At fixed 50% deletion, point Brier favored verification under uniformly chosen missing sources in every setting. The sharp extrema admit the opposite sign in all four. On Qwen/SciQ the uniform difference was −.0283, compared with −.0403 when low-margin paragraphs disappeared first and −.0164 when high-margin paragraphs disappeared first. Across all selections the range was [−.1058, +.0491]. On Qwen/SQuAD the uniform difference was −.0160 and the range was [−.0374, +.0053]. A label-informed choice of 40/512 SQuAD paragraphs sufficed to reach parity with Closed on Qwen. The expected uniform curve stayed below parity even at full withdrawal, where its advantage was just .0003. The shaded region does not estimate how likely an extreme assignment is in a real collection. [Numerical summary](sensitivity/summary.csv) · [Exact finite-cohort crossings](sensitivity/crossings.csv)

## Interpretation and next test

These results support reporting discrimination alongside average confidence when corpus coverage changes. They also identify a cost to calibrating every verifier on a fixed 50% synthetic withdrawal distribution. A follow-up can estimate a corruption rate from a held-out, operational retrieval collection and freeze it before evaluating on a separately collected test set. It should include larger, dense-retrieved libraries and blind human judgments of alternative support and answer equivalence. Real missingness may correlate with topic updates, ambiguity and article coverage. A missing designated paragraph can leave other legitimate evidence behind. The selective curves quantify how much the assignment itself can matter for these data.

## Reproduce

With the sibling error-detection outputs, corpus manifests and extra GPU scores present, run these commands from this directory. The three archived intact heads for both models, datasets and labels reproduce the previously saved probabilities to a maximum absolute difference of 1.12 × 10⁻¹⁶. [Integrity checks](calibration/integrity.csv)

```bash
python confidence.py calibrate
python confidence.py spread
python confidence.py selective-removal
```
