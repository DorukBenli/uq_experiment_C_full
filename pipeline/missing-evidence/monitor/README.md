# Estimating source loss before answer labels are available

A monitor calibrated on SciQ estimated the missing-source fraction on held-out SciQ to within **0.95 percentage points** on average across the five simulated rates. On SQuAD it reported **75.6% missing when every designated source was available**. Its mean absolute error on SQuAD was 39.7 points. Reporting a constant 50% had an average error of 30 points on the same five rates. Group-disjoint calibration anchors from SQuAD reduced the monitor's average error to 5.93 points. [Protocol](protocol.md) · [Metrics by true rate](by-rate.csv)

![Estimated source withdrawal against the actual fraction in simulated batches on SciQ and SQuAD](monitor.png)

## The measurement

For each incoming query, retain the cosine difference between the top two retrieved passages. Let $a$ and $b$ be the mean margins in a calibration collection under full availability and removal of each query's designated source respectively. If the corresponding endpoint means transfer to a target and sources disappear independently of those margins, the observed batch mean $m$ has expectation $(1-d)a+db$ for missing fraction $d$. Report $(m-a)/(b-a)$ and its clipped value. The estimator reads one margin per target question. Reference answers and verifier outputs never enter. Paired calibration views require knowing the source IDs and deliberately withholding each one.

This is an application of the established ratio estimator for class prevalence. Definition 4 in Vaz, Izbicki and Stern gives the same raw and clipped estimators for any real-valued measurement. The present test uses source availability as the class and the retrieval margin as the measurement. [Vaz, Izbicki and Stern, JMLR 2019, §2.2](https://jmlr.org/papers/volume20/18-456/18-456.pdf)

| Anchors | Target | Raw estimate MAE (percentage points) | Clipped MAE | Fixed 50% MAE |
|---|---|---:|---:|---:|
| SciQ training | SciQ test | 1.70 | 0.95 | 30.00 |
| SciQ training | SQuAD validation | 40.97 | 39.70 | 30.00 |
| SciQ test, disjoint source paragraphs | Other SciQ test questions | 3.38 | 2.59 | 30.00 |
| SQuAD validation, disjoint source articles | Other SQuAD validation questions | 8.07 | 5.93 | 30.03 |

Each row averages errors with equal weight at withdrawal rates of 0%, 25%, 50%, 75% and 100%. For rates between the endpoints, 500 seeded masks select the required count without replacement. For within-domain anchors, there are 20 prespecified splits with calibration and target questions separated by source group. The SciQ target contains 256 questions in those splits, and the SQuAD target ranges from 214 to 293. Both cross-split targets contain 512. Averages can conceal a larger error for individual simulated batches. For example, within SQuAD the 25% rate has a mean clipped estimate of 23.2%, but mean absolute error across splits and masks is 10.1 points. [Overall errors](overall.csv) · [Split-specific outputs](by-split.csv)

The intact/removed anchor means were 0.2648/0.0409 for SciQ training, against 0.2684/0.0360 on SciQ test and 0.0955/0.0267 on SQuAD validation. Even with no withdrawal the mean SQuAD margin is far closer to the SciQ removed endpoint. With half the SQuAD sources removed, the SciQ monitor reported 90.9%. Both retrieval settings use the same ranking algorithm. The margin distribution still depends on the question and passage population. [Endpoint measurements](endpoint-means.csv)

## Independent BoolQ check

I fixed the BoolQ comparison after the SQuAD false alarm and before viewing BoolQ retrieval margins. A SciQ-trained margin monitor reported **57.2% missing on a fully intact BoolQ validation library**. At 50% withdrawal its mean estimate was 79.4%. Across all five rates its clipped MAE was 29.09 points, slightly better than the constant 50% baseline's 30.00. Calibrating on a separate set of 512 BoolQ training questions reduced the average error to 3.26 points on exactly the same validation batches. It still underestimated withdrawal at the 25% condition, reporting a mean 17.55%. Both calibrations and the target contained 512 queries. [Per-rate results](boolq-by-rate.csv) · [Raw and clipped errors](boolq-overall.csv)

The mean intact/removed margins on BoolQ were 0.12777/0.03672 in training and 0.13678/0.03684 in validation. These numbers explain why independent BoolQ anchors reproduced the target's removal endpoint more closely. Only model-independent IDs and retrieval gaps from a single checksum-verified BoolQ checkpoint artifact were used. [Endpoint means](boolq-endpoints.csv) · [Transfer code](source_loss.py)

## Does the sufficiency prompt transfer better?

After seeing that a question-only prompt discriminated well between retrieved source and alternative passages, I repeated the monitor using each checkpoint's Yes-minus-No sufficiency logit. The protocol was fixed before inspecting batch estimates for this signal. Each checkpoint and the margin baseline saw exactly the same randomly masked questions. The earlier margin results reproduced within numerical tolerance.

| Anchors | Target | Margin clipped MAE (points) | Qwen sufficiency MAE | Llama sufficiency MAE |
|---|---|---:|---:|---:|
| SciQ training | SciQ test | 0.95 | 1.65 | 1.66 |
| SciQ training | SQuAD validation | 39.70 | 41.08 | 38.27 |
| Same domain, disjoint paragraphs | SciQ test | 2.59 | 2.64 | 4.07 |
| Same domain, disjoint articles | SQuAD validation | 5.93 | 4.16 | 7.12 |

With every SQuAD source available, Qwen's logits implied 66.7% missing and Llama's implied 60.8%. At true 50% withdrawal their mean clipped estimates were 100.0% and 99.7%. The discrepancy has a concrete source. Qwen's intact mean logit was +0.54 on SciQ training and −0.78 on SQuAD, and its removed mean was −1.44 on SciQ training and −2.53 on SQuAD. The ordering can hold while the scale shifts. On cross-domain SQuAD, the raw mean absolute errors for margin, Qwen and Llama reached 41.0, 60.7 and 50.9 points respectively, showing how much clipping limited the worst estimates. [Paired errors by rate](semantic-by-rate.csv) · [Overall comparisons](semantic-overall.csv) · [Logit and margin endpoints](semantic-endpoints.csv)

## Interpretation

The available data support a within-domain simulation with privileged paired anchors. Each batch uses the same original index statistics in both retrieval states. A thick cluster of near-tied passages, changes in query types, an index rebuild or selective failure of particular sources can shift observed margins. From a single target mean the estimator cannot separate such changes from true source disappearance without additional assumptions. It does not identify which individual requests lost a source, and an available source is distinct from a correct answer. The design reused two existing cohorts whose retrieval behavior was already known. The prespecified transfer to a third dataset is documented in the [extension protocol](protocol.md).

Run `python source_loss.py margin` from this folder to recreate the SciQ/SQuAD margin tables and figure, then `python source_loss.py sufficiency` to reproduce the matched-batch semantic test. For independent BoolQ transport run `python source_loss.py boolq ../boolq/boolq-qwen.jsonl.gz`. The lexical procedure uses one set of retrieval features for all answer models. [Margin implementation](source_loss.py) · [Semantic comparison](source_loss.py)
