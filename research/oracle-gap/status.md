# Oracle gap study · 24 December 2026

**The experiments are complete. The internal EMNLP Main assessment is REJECT_RETHINK after two project review rounds.** The work remains exploratory. There is no approved technical report or submission.

[Live notebook section](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=5qOgm0xofI2o) · [Results at the bottom](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=o235Ai9kn-m5) · [Interactive budget explorer](study/figures/explorer.html) · [Reproduction](README.md) · [Technical evidence](research-packet.md)

## Whose oracle is it?

The [original code](../ask-again-uncertainty/analysis/analyze.py) and this project's [one-turn](analysis/allocation.py) and [two-turn](analysis/frontier.py) implementations calculate their own scores. We did not import a performance number from another paper. Ranking by incremental value and allocating resources under costs have established precedents, including [Sverdrup and colleagues on multi-arm allocation](https://arxiv.org/abs/2306.11979). The [literature review](literature-review.md) and [depth review](workers/depth-literature.md) separate those ideas from this measurement.

The episode oracle sees which recorded replies repair an error, leave correctness unchanged, or spoil a correct answer. With the actions, budget and recorded outcomes fixed it is already optimal. It cannot be used to decide whether to ask a real user. Requiring identical visible histories to receive equal probabilities gives a stricter hindsight comparison. Changing the reader or allowing another action can raise the ceiling. Improving prediction with the same actions can close the gap.

## What worked

We used the same A100 notebook. All additions are in [cells 63–90](notebook/cells.json), with earlier work left in place. The new six-reader study uses 450 ClariQ dialogues on 51 familiar topics. One lacks a complete third exchange, so the depth comparison uses the same 449 complete cases for both alternatives. The endpoint is topic-averaged accuracy on the assigned intent among supplied options. Each policy may spend up to half a follow-up per episode on average in each topic. It chooses zero, one or two extra exchanges before reading either reply.

![Paired changes and intervals under the common turn cap](study/figures/depth.png)

| Reader | Hindsight, one → two allowed | Learned, one → two allowed | Learned change in points, 95% interval |
|---|---:|---:|---:|
| Qwen3 0.6B | 88.18 → 92.75% | 82.90 → 84.24% | +1.34 [−0.10, 2.85] |
| Qwen3 1.7B | 92.52 → 96.81% | 88.00 → 89.63% | +1.63 [−0.29, 3.73] |
| **Qwen3 4B** | **94.30 → 97.56%** | **91.02 → 92.42%** | **+1.40 [−0.24, 3.34]** |
| Qwen3 8B | 94.05 → 97.72% | 91.76 → 92.98% | +1.22 [0.17, 2.41] |
| Qwen2.5 7B | 93.62 → 97.31% | 91.07 → 93.42% | +2.35 [0.99, 3.86] |
| Llama 3.1 8B | 92.78 → 96.43% | 90.68 → 91.66% | +0.98 [−0.23, 2.32] |

[Full estimates](study/turns/turns.json) use unrounded inputs. Intervals resample topics 10,000 times with the fits held fixed. The six follow-up comparisons are exploratory, correlated and unadjusted. The cap can leave unused turns. At **exactly equal spending** the primary 4B predictor improved by 1.29 points [−0.35, 3.24].

The 4B oracle improved by 3.27 points [1.90, 4.82]. Its history-constrained counterpart went from 93.75% to 96.47%. The gap between the predictor and the episode oracle increased from 3.27 to 5.14 points. Nineteen cases were wrong at first and after the first follow-up but correct after the second. None of those 19 were correct with only the final question added. Reoptimizing on that question-only endpoint yielded 94.49%. [Attribution, alternative endings and repeat checks](reviews/round-02-response.md).

## What failed and where to invest next

The locked comparison failed on Qwen3-4B and no other reader reversed the ordering of estimated Bayes gain and entropy. On 450 cases the simple entropy policy scores 90.66%, Bayes 89.18%, Bayes with entropy to break ties 90.59%, joint prediction 91.09% and a hidden-state-only predictor 91.39%. On the 449-case two-turn replay, hidden features alone reach **93.13%** versus 92.42% for the costlier joint model. Their difference is +0.71 points [−0.62, 2.15]. This suggests a low-cost candidate to freeze for a new test. It does not establish a winner.

The [first review](../ask-again-uncertainty/reviews/round-01.md) prompted a new decision test. The [second review](reviews/round-02.md) found the numeric conclusions supportable within the replay but rejected the Main contribution. The [closing checks](reviews/round-02-response.md) followed that decision. They document a 0.06-point auxiliary helper discrepancy between environments and 11 changes in repeated correctness across three readers. No earlier results were replaced. The [source terms](data/source-terms.md) remain unresolved for public redistribution.

A new test needs disjoint topics and independently checked goals. Freeze one reader and a low-cost hidden-state predictor before evaluating them. Compare fixed-depth and adaptive stopping policies at matched user effort and document compute. Specify a material effect or equivalence range in advance. All 51 eligible topics in this archive have already been used. Collecting additional model scores on them cannot supply the missing independent evidence.
