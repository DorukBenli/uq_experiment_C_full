# EMNLP 2026 Uncertainty Papers: Landscape & Directions

Nov 29, 2026 · @Salih Numan Büyükbaş

## Overview

Of the 13 EMNLP 2026 uncertainty papers in our Zotero collection, about half bear directly on our aleatoric/epistemic decomposition work, and none uses mechanistic interpretability. That gap is the opening for us.

Each paper was read at the level of abstract, introduction, method setup and conclusion/limitations, not every experiment table. Papers are grouped into six themes, ordered from most to least relevant to our line of work.

## Papers by theme

Themes run from most to least relevant to us; within a theme, the closest paper comes first.

| # | Theme | Paper | Venue | How it links to our work |
| --- | --- | --- | --- | --- |
| 1 | Separating uncertainty by source | From Answers to Interpretations (Nahum et al.) | Findings | Measures aleatoric uncertainty from the space of interpretations, not answers, because answers leak the model's knowledge gaps. Closest conceptual match: AU and EU need separate channels. |
| 1 | Separating uncertainty by source | When Response Variation Does Not Indicate Uncertainty (Dai et al.) | Main | Predicts whether a question has one or several valid answers before reading diversity as uncertainty. Same idea from the aleatoric side. |
| 1 | Separating uncertainty by source | Structural Uncertainty from Self-Preference (Chaudhury et al.) | Main | Model ranks its own samples; uncertainty splits into ranking instability and candidate ambiguity. Signal works in some regimes and collapses in others. |
| 2 | Consistently wrong answers | CASE (Zhang et al.) | Main | Contradiction graph plus adaptive sampling; adds token entropy to patch repeated wrong answers. |
| 2 | Consistently wrong answers | BiG-SURE (Bhattacharya et al.) | Main | Compares low-temperature anchors with high-temperature probes. Like CASE, admits it fails when the model is confidently and consistently wrong, which is exactly where internal signals could help. |
| 3 | Internal-state probes and robustness | A Robust Evaluation of Probe Robustness / ProbeDrift (Stacey et al.) | Main | 2,000+ probes: they hold only under small shifts; middle layers and answer-averaged features generalise best; SAPLMA is the most robust. Our experiment C is built on its benchmark. |
| 3 | Internal-state probes and robustness | Reverse Probing (Xiao et al.) | Findings | Token-level probe for clinical summaries, reading uncertainty from activations with and without the source record. Says openly it cannot tell which type of uncertainty it detects. |
| 4 | Training stated confidence | Confidence Before Answering / CoCA (Li et al.) | Main | RL so the model states confidence before answering: the behavioural version of what KEEN and Ferrando et al. read internally. |
| 4 | Training stated confidence | SAGE (Shi et al.) | Findings | Trains stated uncertainty to match disagreement among the model's own samples, using an answer-aware entropy target. |
| 4 | Training stated confidence | Bayesian Sparse LoRA / DALorRA (Zhang et al.) | Main | Bayesian masking over LoRA ranks to reduce overconfidence after fine-tuning. Parameter-level, further from our angle. |
| 5 | Uncertainty as a control signal | Trust Your Guide Only When Certain / TUSA (Zhu et al.) | Findings | A small guide model steers a large one only where the guide is confident. |
| 6 | Reasoning about probability (least relevant) | Rethinking Prospect Theory for LLMs (Wang et al.) | Main | How LLMs make decisions under stated risk, not the model's own uncertainty. |
| 6 | Reasoning about probability (least relevant) | Reasoning Under Uncertainty (Pournemat et al.) | Main | Whether LLMs can reason about joint and conditional distributions. Not about model uncertainty. |

## Where the field is heading

The question is shifting from "how much uncertainty?" to "what kind, and from where?" CASE and Reverse Probing list source identification as future work; Nahum et al. and Dai et al. are early attempts at it.

Two more trends run through the set:

- **Consistent wrong answers are the shared weak point of sampling methods.** When samples agree on a wrong answer, dispersion reads as certainty.
- **Supervised probes are under scrutiny for robustness.** ProbeDrift shows most break beyond small distribution shifts.

**The gap:** none of the 13 papers uses mechanistic interpretability. A text search found no sparse autoencoders, steering directions or causal interventions. Every method is either black-box behaviour or a correlational probe, so the Ferrando-style approach is still largely unused at this venue.

## Promising topics

The recommended order was C first (fast, and its outcome decides how hard to push on mechanistic signals), then A as the main contribution with B folded in as one of its experiments.

| Topic | Question | Builds on | Role |
| --- | --- | --- | --- |
| A. Ambiguous vs. unknown, inside the model | Does the model represent "this question has several readings" separately from "I don't know this"? Find directions on AmbigQA vs. PopQA-style unknown entities, then steer each and check whether ambiguity behaviour (clarifying) and knowledge behaviour (refusing) change differently. | Nahum et al., Dai et al., Ferrando et al. | Main-paper candidate |
| B. Catching consistent errors with internal signals | On cases where sampling-based uncertainty is near zero but the answer is wrong, do Ferrando's entity-recognition and uncertainty directions catch them? Natural home for our earlier dual-signal proposal. | CASE, BiG-SURE (as baselines that fail there by design) | Experiment inside A |
| C. Mechanistic directions vs. trained probes | Are SAE-selected directions more robust than supervised probes under ProbeDrift's five shift settings? Cheap and well scoped, and informative either way. | ProbeDrift | First project (started) |
| D. What calibration training changes inside | Do CoCA- or SAGE-style training runs change the internal "do I know this?" directions, or only the wording? A before/after mechanistic analysis. | CoCA, SAGE | Smaller follow-up paper |

## Update: experiment C so far

The broad claim "SAE features are more robust than probes" did not hold up, but a narrower one did: at layer 24, ten SAE latents carry error signal beyond answer length and format, and this replicated on three new datasets. Setup: Llama-3.1-8B (base) on ProbeDrift, 16,504 prompts, LlamaScope SAEs at layers 8, 16 and 24, AlignScore and exact-match labels, scored with PRR and 95% bootstrap intervals.

- **Pipeline checks out.** Our SAPLMA reaches PRR 0.68 in-distribution at layer 16, close to ProbeDrift's 0.63, and degrades under shift as they report.
- **First-run advantage was mostly noise.** Averaged over three SAPLMA seeds, the top-10 SAE latents only tie it in leave-one-out at layer 16 (0.43 vs. 0.42). A single SAPLMA run varies by about 0.07 PRR between seeds.
- **A narrow edge remains.** At layer 24, leave-one-out, the top-10 latents beat seed-averaged SAPLMA with intervals excluding zero: SciQ +0.18, TriviaQA +0.11. They also beat a ridge probe on the same hidden states by 0.10 to 0.34 in most leave-one-out cases. The SciQ part later turned out to be answer length (see below).
- **Overall, SAPLMA is ahead.** Across 45 splits, the top-10 latents are significantly better in 11 and worse in 18 (AlignScore labels). Nothing is robust under the larger shifts.
- **The same few latents keep being picked.** Layer 16: latent 3210 in 11 of 15 splits, 6986 in 10. Layer 24: 10624 in 12. On Neuronpedia most of them fire on sentence-final full stops and line endings, or on nearly every token: format features rather than knowledge features.

### Format baseline (follow-up 2)

Answer length explains the SciQ edge but not the TriviaQA one. We added a length-only score and a ridge on 10 answer-format features (length, final full stop, sentence count, hit the token limit, and so on), and tested whether the SAE score adds anything on top.

- **SciQ was length.** With AlignScore labels, length alone reaches PRR 0.78 and format features 0.81 in leave-one-out, beating every probe. AlignScore itself scores long answers lower.
- **TriviaQA is real.** At layer 24, leave-one-out, the top-10 latents reach 0.31 against 0.18 for format.
- **The SAE score adds to format.** Format plus top-10 beats format alone in 7 to 10 of 15 splits per cell, and is never worse with exact-match labels. At layer 24 it adds more on top of format than SAPLMA does in 11 of 15 splits.

### Pre-registered replication on new datasets

The layer-24 result replicates on 2 of 3 new datasets, which meets the bar we fixed before looking. Setup: 1,000 questions each from NQ-Open, PopQA and WebQuestions (none in ProbeDrift), latents selected on ProbeDrift's TriviaQA leave-one-out training pool, AlignScore labels. Replicated meant "format + top-10 beats format alone" on at least 2 of 3 datasets.

| Dataset | Length alone | Format | SAPLMA | SAE top-10 | Format + top-10 | Gain over format (95% CI) |
| --- | --- | --- | --- | --- | --- | --- |
| NQ-Open | 0.21 | 0.18 | 0.10 | 0.29 | 0.25 | +0.08 (0.04 to 0.11) |
| WebQuestions | 0.15 | 0.18 | 0.09 | 0.33 | 0.28 | +0.09 (0.05 to 0.14) |
| PopQA | 0.20 | 0.27 | 0.16 | 0.29 | 0.29 | +0.01 (-0.03 to 0.06) |

Values are PRR at layer 24.

- **Robust to the label.** With exact-match labels the gain over format again holds on 2 of 3 (NQ-Open, PopQA).
- **Specific to layer 24.** At layer 16 SAPLMA transfers well (0.29 to 0.30) and the SAE score no longer beats it; part of the layer-24 gap is SAPLMA failing there.
- **Sensitive to the training pool.** Latents chosen on the SciQ leave-one-out pool mostly lose the effect.
- **The same latents again.** 22805 and 310, the line-ending features, are in the top 3 in all four layer-24 configurations.

The honest claim is modest: PRR about 0.3, of which length alone gets about 0.2. Next step: steer latents 22805 and 310 to test whether they track the model's readiness to end its answer, a possible confidence signal that surface format cannot explain.
