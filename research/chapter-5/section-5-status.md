# Section 5 status

**Paused on December 26, 2026.** [Results, verified archive and restart instructions](../../chapter-5-results/README.md). No jobs remain scheduled.

[Chapter 5 checklist](../chapter-5-research-plan.md) · [Source counts](status.md) · [Live Colab](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=Swk0BQ3nk73O) · [Local copy](chapter-5-colab.ipynb)

| Item | Completed | Remaining |
|---|---|---|
| Dataset | [1,621 held-out requests](data-audit.md) comprising 339 venue contexts, 966 place names and 316 natural AmbigQA questions. The 329 temporal development questions stay separate. The content review found one contradictory venue opening. | Report exclusion sensitivity. Some groups cannot reach 300 positives. No new human replies were collected. |
| 1. Original anomaly | [Recorded missing inputs](historical-audit.md). The project owner asked to proceed. | The historical 116 cases are unresolved. |
| 2. Full comparison | [E3, layer, output and dialogue controls](evaluation.md) on both readers. [Blinded grading sensitivity](tables/dispute-sensitivity.csv) on visible shared-answer cases. | Full SEA, matched comparisons and transfer. |
| 3. Both readers and repetitions | [78,302 greedy chats](tables/greedy-costs.csv) across both readers. Frozen standard fits and intervals. [Transfer lock](transfer-lock.json). | Seed 20261221 sampled for both readers. Llama finished scoring. Qwen paused after batch 195 of 391. Semantic grouping, two more seeds and held-out evaluation remain. |
| 4. ClariQ | [Verified historical records and prompt reconstruction](replay-source.md) for 450 conversations and 51 topics. | Apply the frozen probes and evaluate the half-budget allocation. |
| 5. Readings | [Papers, design choices and deviations](decisions.md) | Complete |

## Findings available so far

These are grouped, out-of-fold estimates within the development source. Complete numerical results and the role of each comparison are in the [development analysis](evaluation.md).

| Benefit AUROC | Llama | Qwen |
|---|---:|---:|
| Layer 16, all evidence conditions | .731 | .839 |
| Supervised output features, all conditions | .590 | .569 |
| Layer 16, both records visible | .686 | .526 |
| Layer 24, both records visible | .635 | .804 |
| Supervised output features, both records visible | .561 | .607 |

Qwen's result is particularly sensitive to the layer and to the evidence layout. Llama's apparent benefit on cases with one shared answer is particularly sensitive to final punctuation. The development results do not establish performance outside the source. Counterfactual rows, reruns and sampling seeds never increase the independent source count.
