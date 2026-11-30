# Can an answer's ending improve uncertainty measurement?

The probability that the model would emit the *whole demonstrated ending* after replaying a fixed answer carried information about reference correctness beyond token likelihood and passage verification on three of the four development-panel comparisons. Qwen improved on both SciQ and SQuAD. Llama improved on SciQ and lost that benefit after transfer to SQuAD. The primary rule required lower Brier with paired intervals below zero in all four conditions, so this study does not establish a generally superior detector. [Prospective boundary protocol](boundary-protocol.md) · [All contrasts](boundary/contrasts.csv)

## The probability measured

The same Qwen and Llama base checkpoints that generated each original closed-book answer saw five demonstrations ending with a vertical bar and a newline. We supplied the retrieved paragraph, the original question, and the exact original answer. At that boundary the model can emit a token already starting with both characters, or emit the single bare-bar token and then a token starting with a newline. These paths are disjoint. Adding their probabilities gives the chance that the next two printed characters start the demonstrated ending. Scoring the bare-bar token alone measures a different event. Every one of the 2,857 unique question–passage pairs per checkpoint was replayable. A single right-padded causal forward per pair scored the two boundary positions and the supplied answer-token likelihood. The score requires model logits and a pinned tokenizer. [Scorer](evidence_scoring.py) · [Coverage](boundary/coverage.csv)

The control already uses closed-book generation statistics, ordinary passage and no-passage answer likelihoods and verification, lexical overlap, retrieval strength, and mean answer-token log likelihood under the same bar demonstrations. The experimental head adds one scalar, the complete-delimiter log probability. Both heads are separately fitted per checkpoint and outcome on the same 512 source SciQ questions, half-weighting each of the two retrieval states. At 50% source withdrawal, Brier integrates the two recorded losses for every fixed answer. AUROC integrates four correct–incorrect state pairings. The 2,000 paired draws use SciQ question/paragraph or SQuAD article clusters. All 512 items per held-out panel enter every model comparison. [Analysis](endings.py) · [Fitted heads](boundary/heads.json) · [Row predictions](boundary/predictions.csv.gz)

## Primary model comparison

| Checkpoint and dataset | Exact Brier, control → complete ending | Brier difference [95% CI] | AUROC difference [95% CI] |
|---|---:|---:|---:|
| Qwen, SciQ | .13486 → .13072 | −.00414 [−.00808, −.00058] | +.00767 [+.00164, +.01501] |
| Qwen, SQuAD | .05274 → .05040 | −.00234 [−.00428, −.00081] | +.00816 [+.00429, +.01313] |
| Llama, SciQ | .14872 → .13844 | −.01027 [−.01714, −.00401] | +.02480 [+.01222, +.03799] |
| Llama, SQuAD | .08641 → .08889 | +.00248 [−.00043, +.00578] | −.00572 [−.01300, +.00156] |

The Qwen improvements persisted on the original two panels under containment scoring. With question-only passage sufficiency and two answer-aware evidence-status contrasts also given to both heads, exact Brier differences were −.00379 [−.00756, −.00028] on Qwen/SciQ, −.00240 [−.00433, −.00085] on Qwen/SQuAD, −.01034 [−.01727, −.00409] on Llama/SciQ, and +.00162 [−.00136, +.00487] on Llama/SQuAD. The Llama/SQuAD containment effect for the main comparison went in the adverse direction, +.00379 [+.00018, +.00766]. This last case matters for any claim that better delimiter measurement leads directly to better error detection. [Calibrated metrics and intervals](boundary/metrics.csv) · [Paired differences](boundary/contrasts.csv)

Withdrawal severity mattered. On SciQ, the intact-source exact Brier improvements were .00518 on Qwen and .01473 on Llama. When every source was withdrawn these fell to .00311 and .00582, with both intervals crossing zero. On Qwen/SQuAD improvements were .00287 with the source available and .00180 with it removed, both with intervals excluding zero. Llama/SQuAD suffered a .00336 [.00055, .00619] increase in Brier with every source withdrawn. These are endpoint sensitivities on the same fixed answers. [Paired differences](boundary/contrasts.csv)

## What scoring the complete printed event changes

| Checkpoint and dataset, 50% removal | Standalone bare-bar AUROC | Full ending AUROC | Mean answer log-likelihood AUROC | Full minus bare [95% CI] |
|---|---:|---:|---:|---:|
| Qwen, SciQ | .578 | .666 | .856 | +.088 [+.024, +.152] |
| Qwen, SQuAD | .624 | .738 | .819 | +.114 [+.016, +.227] |
| Llama, SciQ | .495 | .706 | .845 | +.211 [+.151, +.270] |
| Llama, SQuAD | .459 | .682 | .890 | +.222 [+.135, +.299] |

The full delimiter ranks correct above mismatched answers better than the bare token on all four panels at 50% removal. On Llama/SQuAD, the raw gain of .222 coexisted with an increase in the Brier of the trained combined model. Answer-token likelihood alone had higher standalone AUROC than either ending in all four cases. This is why a likelihood-matched comparison is necessary to estimate incremental value. [Raw scores](boundary/raw.csv) · [Paired raw AUROC differences](boundary/raw_contrasts.csv)

We can bound the role of tokenization without guessing which path each text took. Let F be the full ending probability and B the single bare-bar probability. The split path contributes at most B, so joined tokens account for at least max(0, 1 − B/F) of F. On 95.7%–100% of held-out rows, depending on checkpoint, dataset and source state, this conservative bound showed that a majority of full-ending probability came from joined tokens. Median lower bounds ranged from 83.4% to 90.7%. [Token-path summaries](boundary/token_paths.csv)

## How much is already present without the passage?

After seeing the two favorable original Qwen comparisons, we replayed each of the 1,536 fixed answers per checkpoint once more with its original question and the same bar demonstrations, omitting the passage altogether. Now the stricter control also knows the complete-ending probability and the bar-format mean answer-token log likelihood for that exact answer with no outside evidence. Adding the passage-conditioned ending on top of this measures the remaining increment. All 3,072 closed-book bar replays succeeded. We specified this test before scoring the new controls. It is an exploratory follow-up to the original four-panel experiment. [Follow-up protocol](closed-boundary-protocol.md) · [GPU scorer](evidence_scoring.py) · [Source-only heads](boundary-identity/heads.json)

| Checkpoint and dataset | Change in exact Brier at 50% withdrawal after the new controls [95% CI] | Change in AUROC [95% CI] |
|---|---:|---:|
| Qwen, SciQ | −.000470 [−.000985, −.000048] | +.001180 [+.000038, +.003015] |
| Qwen, SQuAD | −.000268 [−.000481, −.000092] | +.000583 [+.000089, +.001196] |
| Llama, SciQ | −.002294 [−.004871, +.000050] | +.005814 [+.001650, +.010635] |
| Llama, SQuAD | +.000387 [−.001655, +.002467] | −.001684 [−.006322, +.002697] |

The remaining Qwen improvements are small. Adding just the no-passage answer likelihood left the contextual-ending Brier improvements essentially intact at .004126 on SciQ and .002250 on SQuAD. Adding the no-passage ending as well reduced those gains to .000470 and .000268. The differences between these increments were +.003656 [+.000425, +.007255] and +.001982 [+.000509, +.003817]. In these fitted predictors, about 88%–89% of the incremental Brier improvement thus overlapped with an uncertainty measurement available without seeing the document. That fraction describes changes in held-out predictor performance. It is sensitive to the chosen features and calibration model. [Paired probabilistic comparisons](boundary-identity/contrasts.csv) · [Control ablations](boundary-identity/ablation.csv)

A smaller penalty for duplicated information might have generated a residual in regularized logistic regression. We checked this by adding a literal duplicate of the no-passage ending to the control, giving it the same number of coefficients. The document-conditioned ending still gave lower Brier than this version on the original Qwen panels, by .000519 [.000082, .001045] on SciQ and .000313 [.000121, .000539] on SQuAD. The corresponding Llama intervals included zero. This explanatory control used the same source data and was chosen after inspecting the small residual. [Ablation code](endings.py) · [Numerical results](boundary-identity/ablation.csv)

## Independent confirmation and reproduction

We reserved a separate 256-question SciQ test cohort, excluding all earlier SciQ evaluation questions and designated excerpts, and froze the fitted calibration coefficients before inspecting its GPU outputs. Its primary Qwen endpoint and the stricter evidence-specific comparison are documented separately. The confirmation uses the two checkpoints on the same questions and supplies an independent within-SciQ target. [Confirmation protocol](confirmation/protocol.md) · [Confirmation report](confirmation/README.md)

Qwen's fresh primary Brier difference was −.002363 [−.006868, +.001499], missing the prespecified replication criterion. The stricter secondary was −.000439 [−.000966, −.000009] with the prespecified 2,000 draws. Its upper confidence limit moved just above zero with a different seed and 100,000 paired draws, giving [−.000963, +.000017], and a paired t interval also crossed zero. The more permissive containment label retained a negative stricter interval under both checks. For fresh Llama, exact Brier changed by −.003647 [−.012707, +.003774] against the content control and −.002079 [−.006658, +.001491] with the no-passage ending control. Taken together, the fresh exact-label results support a direction worth testing on a larger independent sample, with insufficient precision to establish an improvement in document-specific error detection. [Confirmation contrasts](confirmation/results/contrasts.csv) · [Interval sensitivity](confirmation/results/interval-sensitivity.csv)

![Raw standalone discrimination and calibrated Brier improvements against each control across original and fresh panels.](boundary/ending-confidence.png)

The figure uses paired 95% intervals at 50% withdrawal for exact reference matches. In an exploratory fresh raw comparison after primary evaluation, full minus bare-bar AUROC was +.026 [−.066, +.115] for Qwen and +.140 [+.046, +.230] for Llama. This again shows that checkpoint, population and comparison head affect the conclusion. [Exploratory raw computation](confirmation/holdout.py) · [Raw fresh results](confirmation/results/exploratory-raw.csv)

For a preregistered follow-up with one primary contrast, the fresh Qwen standard deviation of the per-question Brier difference was .03496 against the content control and .00401 against the no-passage ending control. A two-sided paired normal approximation at 5% significance and 80% power needs approximately 2,399 independent questions to detect a .002 primary improvement, or 505 to detect a .0005 improvement against the stricter control. These numbers use the variance of the observed fixed heads and assume similar test questions without clustering. Multiple questions per source, different datasets, model retraining or a joint replication requirement can change the effective sample size. [Per-question probabilities for planning](confirmation/results/predictions.csv.gz)

To analyze the deposited GPU records, run `python endings.py evaluate --out rerun/boundary` and `python endings.py control --frozen-identity confirmation/frozen-identity-qwen.json --out rerun/boundary-identity` from this directory. The latter reads the original frozen content-matched heads in `boundary/heads.json`. Run `python endings.py ablate --out rerun/ablation.csv` for the two explanatory controls. The confirmation script checks the SHA-256 and source parameter identities before reading held-out scores. Its [reproduction instructions](confirmation/README.md) use the exact deposited heads. [Source fitting and evaluation](endings.py) · [Immutable confirmation evaluation](confirmation/holdout.py)
