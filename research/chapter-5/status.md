# Chapter 5 progress

December 26, 2026 · [Plan](../chapter-5-research-plan.md) · [Results](section-5-status.md) · [Live notebook](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=Swk0BQ3nk73O)

**Paused at the user's request on December 26.** [Saved results and restart instructions](../../chapter-5-results/README.md). Both readers finished development generation, probe fitting and the first seed's answer sampling. Llama finished 344/344 scoring batches and Qwen finished 195/391. No complete SEA decomposition or held-out evaluation is available. The original December 21 generations remain unavailable.

| Purpose | Source requests | Split groups | Evaluation rows | Distinct pre-reply prompts |
|---|---:|---:|---:|---:|
| E3 development | 329 | 184 | 10,528 | 5,922 |
| Held-out evaluation | 1,621 | 1,621 | 27,116 | 22,656 |
| Matched SEA development subset | 184 | 184 | 2,944 | 1,656 |
| Matched SEA transfer subset | 1,621 | 1,621 | 5,700 | 4,946 |
| Diagnostic temporal questions | 136 | 93 | 4,352 | 2,448 |
| Diagnostic MultiWOZ searches | 36 | 36 | 576 | 504 |

A related set of questions or all versions of one search stays in a single split. The first two rows cover 1,950 requests in 1,805 groups. With diagnostics, there are 2,122 requests in 1,911 distinct groups. Some flagged temporal questions share a group with screened development questions. The two SEA rows are subsets. ClariQ is separate, with 450 human conversations on 51 topics.

**Training.** There are no sparse autoencoder training examples. SEA estimates uncertainty from sampled answers of two frozen readers. The supervised fits use E3 clarification labels or the relevant comparison target. Development predictions use five folds with related rows held together. The transfer fits use all eligible development rows after choosing the training settings. Sampling repetitions never increase the number of independent groups.

[Data audit](data-audit.md) · [Source manifest](data/manifest.json) · [Reading decisions](decisions.md) · [Historical gap](historical-audit.md) · [Experiment registry](experiments/registry.jsonl)
