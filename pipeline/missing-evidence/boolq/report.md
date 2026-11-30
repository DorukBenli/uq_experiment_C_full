# What happens to a fixed yes/no answer when its source disappears?

On BoolQ, removing the designated source made it harder to tell correct answers from errors for both Qwen2.5-1.5B and Llama-3.1-8B. The two models illustrate different ways this can happen. With Qwen, the verifier assigned **more** confidence to correct answers and even more to wrong ones. With Llama, confidence fell on correct answers and rose on wrong ones. Training on missing sources reduced the resulting Brier loss for both checkpoints. Only Qwen provided clear evidence that the intact-trained verifier became worse than the closed-book baseline. The stricter primary replication criterion therefore failed. [Protocol](protocol.md) · [Paired contrasts](results/contrasts.csv)

## What was measured

We selected 512 unique BoolQ training questions and 512 validation questions by a label-independent hash. Training excludes any normalized question or source passage appearing anywhere in the original validation split. The task is to predict agreement with the dataset's original human yes/no label, which refers to the question and its designated Wikipedia passage. The two choice strings avoid alias matching and provide a check on the short-answer grading used for SciQ and SQuAD. BoolQ annotations do not establish that a replacement paragraph is accurate, sufficient or contradictory. [Cohort and scoring code](choices.py) · [BoolQ paper](https://aclanthology.org/N19-1300/)

Each model saw one Yes and one No example, in that order. It chose the higher-logit continuation from the two single-token answers without seeing the target passage. Each split had a separate TF-IDF collection of 512 full passages. Normal retrieval returned the designated passage for 357 training and 375 validation questions. We then removed the question's own passage from its candidate list and selected the highest surviving paragraph under the same TF-IDF weights. The answer text and its benchmark correctness were kept fixed. For 137 validation questions, the top document stayed the same. Its lead over the runner-up could still change. [Cohort counts](results/cohorts.csv)

The closed-book logistic predictor uses the margin of the chosen answer over its alternative and the answer direction. The intact-trained predictor adds the same margin with the retrieved paragraph, its cosine with the question and its lead over the second document. The mixed predictor uses the same features and gives the two retrieval states half a training weight each. Each model receives its own weights, fit on the training split. Binary labels and source identity are used only for training targets and evaluation. We analyzed all 512 validation questions with 2,000 paired question bootstrap samples, conditional on the fitted predictor and index. Both models saw the same questions. [Analysis](choices.py) · [Fitted heads](results/heads.json)

## Loss and ranking under withdrawal

Lower Brier loss means the reported probability was closer, in squared error, to the human binary correctness label. AUROC estimates how often the verifier gives more confidence to a correct answer than to a wrong one.

| Checkpoint | Predictor | Brier, intact | Brier, removed | AUROC, intact | AUROC, removed |
|---|---|---:|---:|---:|---:|
| Qwen | Closed | .2274 | .2274 | .664 | .664 |
| Qwen | Intact training | .2000 | .2469 | .763 | .622 |
| Qwen | Mixed training | .2103 | .2284 | .748 | .659 |
| Llama | Closed | .2147 | .2147 | .651 | .651 |
| Llama | Intact training | .1373 | .2267 | .875 | .643 |
| Llama | Mixed training | .1422 | .2107 | .864 | .682 |

For the primary full-removal tests, positive differences below favor the comparator.

| Checkpoint | Intact-trained minus Closed, Brier [95% interval] | Intact-trained minus Mixed, Brier [95% interval] |
|---|---:|---:|
| Qwen | +.0195 [+.0048, +.0331] | +.0185 [+.0083, +.0281] |
| Llama | +.0120 [−.0045, +.0285] | +.0159 [+.0093, +.0224] |

Mixed training also improved AUROC after removal by .0367 [.0163, .0563] for Qwen and .0385 [.0162, .0600] for Llama. Its Brier difference relative to Closed still spanned zero on both. With the original corpus, mixed training cost .0104 Brier on Qwen [.0046, .0163] and .0049 on Llama [−.0002, .0101]. In the 50% missing-source scenario, the expected Brier scores for intact versus mixed training were .2234 versus .2194 for Qwen and .1820 versus .1765 for Llama. This scenario averages the two observed losses on each question. [Metrics including selective risk](results/metrics.csv) · [Paired intervals](results/contrasts.csv)

## Which answers moved?

For the intact-trained predictor, each row shows the change after removing the source. The gap is the average confidence on correct answers minus the average on incorrect ones, also termed the discrimination slope or Tjur's coefficient of discrimination. [Tjur](https://doi.org/10.1198/tast.2009.08210)

| Quantity | Qwen, intact → removed | Qwen change [95% interval] | Llama, intact → removed | Llama change [95% interval] |
|---|---:|---:|---:|---:|
| Mean, correct answers | .586 → .630 | +.043 [.024, .063] | .753 → .642 | −.111 [−.136, −.086] |
| Mean, incorrect answers | .387 → .572 | +.185 [.164, .207] | .345 → .536 | +.191 [.152, .228] |
| Correct–incorrect gap | .199 → .058 | −.142 [−.170, −.113] | .407 → .106 | −.302 [−.345, −.255] |
| Overall mean | .489 → .602 | +.113 [.098, .128] | .610 → .605 | −.005 [−.030, .019] |
| Overall standard deviation | .222 → .133 | −.089 [−.100, −.077] | .306 → .213 | −.093 [−.108, −.078] |

The loss of separation replicated on both models. The more specific expectation of opposite movements for correct and incorrect answers failed on Qwen. Its large marginal increase illustrates how much the mean can move even though exactly **262/512** answers matched the human labels in both states. Llama matched **333/512** in both. For the top 256 answers selected by the intact-trained predictor, the number of errors rose from 76 to 101 on Qwen and from 26 to 67 on Llama. These are changes to which fixed answers the verifier would accept. [Class shifts](results/shifts.csv) · [Row-level probabilities](results/predictions.csv.gz)

Answer direction helps explain the pooled pattern descriptively. The gold label was Yes for 301/512 questions. Llama answered Yes on 270 and Qwen on only 77. Qwen confidence on its 435 No answers rose from .427 to .579, while confidence on its 77 Yes answers fell from .841 to .732. In an exploratory breakdown after seeing the Qwen result, confidence rose on both correct and incorrect No responses, by .096 and .199 respectively. It fell on both correct and incorrect Yes responses, by .120 and .059. Only 13 Yes predictions were wrong, making that cell especially sensitive to individual questions. Every calibration head includes the predicted word as a feature. [Direction breakdown](results/shifts.csv)

## Reversing the verifier's examples

The surprising Qwen result motivated one additional experiment. After recording its protocol, we switched the verifier's two demonstrations from Yes-then-No to No-then-Yes. Both model checkpoints replayed every original answer, including cases where the new prompt would now choose the opposite answer. Each calibration head was refit on the same 512 training IDs with the same original correctness targets. This measures sensitivity of the calibrated verifier to example order. It uses no new validation questions. [Follow-up protocol](order-protocol.md) · [GPU replay](choices.py)

Intervals below are paired across prompt orders and source states. The last two columns compare the *change under source removal* in the reversed prompt with the same change in the original prompt. A positive value means a more positive shift under reversed order. The table uses the intact-trained head.

| Quantity | Qwen removal shift, reversed [95% interval] | Llama removal shift, reversed [95% interval] | Qwen reversed minus original shift | Llama reversed minus original shift |
|---|---:|---:|---:|---:|
| Confidence on correct answers | +.038 [.018, .059] | −.108 [−.133, −.083] | −.006 [−.009, −.003] | +.003 [−.005, .011] |
| Confidence on incorrect answers | +.191 [.169, .213] | +.190 [.152, .228] | +.006 [.003, .009] | −.001 [−.012, .011] |
| Correct–incorrect gap | −.153 [−.183, −.123] | −.298 [−.340, −.251] | −.011 [−.015, −.007] | +.004 [−.011, .018] |
| Overall mean confidence | +.113 [.097, .129] | −.004 [−.028, .020] | −.0001 [−.0022, .0021] | +.002 [−.005, .008] |
| Overall standard deviation | −.095 [−.107, −.083] | −.092 [−.107, −.076] | −.006 [−.008, −.004] | +.002 [−.003, .007] |
| Brier loss | +.050 [.033, .066] | +.087 [.068, .104] | +.003 [.001, .005] | −.003 [−.009, .003] |
| AUROC | −.151 [−.194, −.107] | −.219 [−.263, −.176] | −.010 [−.019, −.002] | +.012 [−.006, .030] |

The loss of separation persisted for both checkpoints, as did Qwen's increase on correct answers. Under the reversed order, Qwen's calibrated AUROC fell from .770 to .619 and Llama's from .878 to .659. A fresh closed-book argmax would have flipped on 59/512 Qwen and 141/512 Llama validation questions. Every such flip was from Yes to No, although the affirmative demonstration was now the most recent. Actual correctness remained 262/512 and 333/512 because the target of verification was the original answer. These observations are specific to this pair of demonstrations. [All method and order metrics](order-results/metrics.csv) · [Paired shifts](order-results/shifts.csv) · [Differences of shifts](order-results/interaction.csv) · [Argmax checks](order-results/argmax.csv)

## Scope and next experiment

The finding that transfers from the previous short-answer experiments is loss of separation when source passages are withdrawn. Narrower claims about mean confidence or the direction of every class's shift depend on the checkpoint. The difference matters if a service monitors only its average confidence. Llama's mean barely moved while it admitted 41 additional wrong answers into its most trusted half. Qwen's mean rose while its ranking deteriorated. The six settings across the three datasets cover two model families, and the two checkpoints within each dataset share their benchmark inputs. [Earlier SciQ and SQuAD results](../calibration-results.md)

The exercise uses a forced binary answer, two base checkpoints, one pair of demonstrations and 512 paragraphs per library. It assesses scores for benchmark responses at a hypothetical missing-source rate. Current real-world truth and the prevalence of source loss in deployment require independent assessment. A next experiment could choose questions and demonstration variants prospectively, generate a separate answer cohort under each prompt, then compare the resulting risk estimates to those for the original fixed answers. An independently labeled open corpus with multiple legitimate witnesses would also allow measuring the effect of losing the last sufficient passage. [Prior work and close comparisons](../../../research/missing-evidence-verification.md)

## Reproduction

Run the commands below from this folder in a new output directory. The GPU scorer ran in Colab on an NVIDIA L4 with BF16, processing 2,780 distinct prompts per checkpoint across the two splits. Qwen took 36.3 seconds and Llama 138.0 seconds, including model and dataset loading within each process. Stored metadata identify the dataset and checkpoint revisions, token IDs, software versions and hashes. [Qwen metadata](boolq-qwen.jsonl.gz.meta.json) · [Llama metadata](boolq-llama.jsonl.gz.meta.json)

```bash
mkdir -p rerun
python choices.py score --model qwen --batch 24 --out rerun/boolq-qwen.jsonl.gz
python choices.py score --model llama --batch 12 --out rerun/boolq-llama.jsonl.gz
python choices.py analyze --inputs rerun --out rerun/results
python choices.py score-order --model qwen --batch 24 --reference rerun/boolq-qwen.jsonl.gz --out rerun/boolq-qwen-reversed.jsonl.gz
python choices.py score-order --model llama --batch 12 --reference rerun/boolq-llama.jsonl.gz --out rerun/boolq-llama-reversed.jsonl.gz
python choices.py analyze-order --inputs rerun --out rerun/order-results
```

To rerun only the analysis, use the included [Qwen rows](boolq-qwen.jsonl.gz) and [Llama rows](boolq-llama.jsonl.gz) with `python choices.py analyze --inputs . --out rerun/results`. The analyzer checks both GPU file digests, held-out split identities and unchanged answer margins whenever both retrieval states returned identical text.

The reversed-order verification took another 36.1 seconds on Qwen and 137.7 seconds on Llama. Run `python choices.py analyze-order --inputs . --out rerun/order-results` to reproduce its tables. An unchanged-order placebo supplied original margins to both sides of this analysis and produced identically zero differences and interval widths on all 42 model, method and metric interactions. [Qwen replay metadata](boolq-qwen-reversed.jsonl.gz.meta.json) · [Llama replay metadata](boolq-llama-reversed.jsonl.gz.meta.json) · [Paired analysis](choices.py)
