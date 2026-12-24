# What does the measured benefit of a second clarification capture?

Internal evidence packet, 24 December 2026. The user set **EMNLP Main** as the target after inference. The original [protocol](plan.md) names Findings. This change does not affect the protocols or results. [Decisions and deviations](decisions.md) track the sequence. This packet is for assessment of a possible empirical contribution.

## Claim to assess

Giving the intended year can help a reader even when either year requires the same answer string. In scripted two-year lookup dialogues, the *measured advantage* of a truthful reply over an unresolved one depends on an instruction that supplies no new evidence. This sensitivity also affects what a predictor trained on that advantage rewards. Identify the evidence that would warrant a stronger interpretation, if any.

[Related work and primary sources](literature-review.md) cover value-of-information policies, clarification-based ambiguity, specification uncertainty, prompt repetition, uncertainty probes and lexical confounds. A zero-one Bayes-risk reduction is already in [SEA, Appendix A](https://arxiv.org/html/2611.02956v1#A1.T5), question repetition has been tested [by Xu et al.](https://aclanthology.org/2024.emnlp-main.871.pdf), and [CLEAT](https://arxiv.org/html/2610.12655v1) uses paired help-versus-act outcomes. The proposed empirical distinction is within-question sensitivity of a *reply contrast and the rankings learned from it*, on cases with constant versus changing reference strings. No claim of a new mathematical decomposition, probe architecture or causal mechanism. The original closed-book E3 generations were unavailable. The new results cannot establish why that study behaved as it did.

## Design and evidence

See [methods](methodology.md), [claim ledger](evidence-ledger.md), [fixed holdout protocol](holdout/plan.md), [input audit](holdout/data/README.md) and [execution lock](holdout/lock.md). Each example has four visible records, two strings appearing twice, two candidate years and a forced answer. Each question supplies one same-answer and one different-answer example and their artificial binding swaps. Source-grounded means matching records in the selected public data. Greedy decoding, two fixed checkpoints, explicit system prompt, exact normalized match, no output menu. Score menus are separate, order-balanced forecasts.

D is the direct answer. P follows another turn that leaves the year unresolved. T averages separate truthful replies for each year. G = accuracy(T) − accuracy(P). Allocation uses accuracy(P) + wG averaged over states, with half selected in expectation and fractional ties. Its denominator includes a second turn even for unselected states. Use accuracy(D) instead for a no-turn comparator. Alignment subtracts accuracy from independently reassigning the two truthful outputs across intentions from their correctly paired accuracy. It is zero by construction when the references coincide. Use percentage points for differences. Intervals use 5,000 paired source-question bootstrap draws with reranking for allocation. They do not cover training set variation or model choice.

1. **Original superiority hypothesis H1.** On 63 development questions (252 states), decision-based S gave 50.00% vs JS 52.78% for Llama, −2.78 [−5.16, 0.00]. The upper endpoint meets the original contrary-evidence rule and includes zero. Qwen gave −1.29 [−3.73, 0.63]. Masking evidence and the [142-state hybrid catalogue](transfer/protocol.md) supplied no clear advantage. [Corrected analysis, numerical ties and independent checks](analysis/summary.md).
2. **Exploration.** Year and place-name echoes motivated repeating the already visible question immediately before answering. [Reused development and catalogue cases](analysis/restatement-summary.md) showed reductions in G. These are constructed transfers, not additional independent confirmations.
3. **H2.** Before inspecting new responses, fixed a new test on 402 further questions from the same source after relaxing the year-gap filter. The test uses one source-grounded same-answer example per question. The single primary contrast is Llama B = G(original) − G(repeated). The model sees the same archived facts. Repeating the question also changes prompt length, content and recency. [Llama](holdout/H2-llama.json) and [Qwen](holdout/H2-qwen.json) give the full results. [Paired independent check](holdout/independent-checks.json).

| Reader | Unresolved accuracy, % | Truthful accuracy, % | G, pp | B [95% interval] | B when unresolved reply names both years |
|---|---:|---:|---:|---:|---:|
| Llama 3.1 8B | 17.16 → 55.97 | 75.87 → 63.93 | 58.71 → 7.96 | 50.75 [45.40, 56.09] | 45.77 [40.42, 51.00] |
| Qwen 2.5 7B | 7.96 → 53.73 | 53.61 → 68.03 | 45.65 → 14.30 | 31.34 [25.37, 37.44] | 1.49 [−2.62, 5.72] |

Llama improved by 38.81 pp on P but lost 11.94 on T. Qwen gained 45.77 and 14.43 respectively. Relative to a generic reminder on P, the repeated question added 10.45 [6.72, 14.43] and 23.63 [18.91, 28.61]. Among 402 eligible P pairs per reader, 158 candidate-year echoes became correct and two reversed on Llama. Qwen had 179 and zero. This is a decomposition of observed strings. Neither mediation nor a unique interpretation of uncertainty follows. Replacing P with D gives 34.33 [29.35, 39.55] and 11.94 [6.47, 17.29]. Excluding 34 lexical neighbors and clustering the rest into 306 groups gives B of 50.95 and 32.47. See also [matching and sign diagnostics](holdout/audit.py). Different-answer pairs and swaps are secondary checks.

4. **Exploratory H3.** Fit ridge on each reader and wording's 252 development states, evaluate 1,608 new states without refitting. Combine pre-reply layer 16 and menu scores. Outcomes are used only for training and evaluation. Compare [Llama](holdout/predictions/predict-llama.json) and [Qwen](holdout/predictions/predict-qwen.json) with [paired contrasts](holdout/predictions/contrasts.json) and [independent point estimates](analysis/transfer_table.py). The additional between-ranking intervals are retrospective.

| Reader and wording | Random | JS | Menu ridge | Layer 16 | Combined | Binding rule | Next-token entropy | Outcome oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama original | 43.50 | 47.14 | 48.73 | 51.80 | 52.43 | 46.61 | 46.98 | 62.62 |
| Llama repeated | 53.31 | 59.27 | 59.55 | 59.73 | 60.45 | 60.04 | 57.18 | 67.13 |
| Qwen original | 30.22 | 31.59 | 35.70 | 42.94 | 43.00 | 31.25 | 41.11 | 50.09 |
| Qwen repeated | 52.97 | 57.93 | 57.46 | 57.00 | 58.80 | 58.74 | 55.72 | 67.23 |

Original combined minus JS yields +5.29 [3.92, 6.69] and +11.41 [9.67, 13.09] pp accuracy while allocating −4.71 and −2.04 pp less alignment. Its accuracy advantage changes by −4.10 [−5.72, −2.55] and −10.54 [−12.31, −8.71] with restatement. The entire training and evaluation regime changes. The comparison cannot isolate a learned mechanism. The binding rule selects different-answer pairs and still uses generated answers. An actual table reader can solve the binding problem exactly. Apparent gains are conditional on the reader, target, scripts and budget. No superiority over all baselines, calibrated uncertainty, natural dialogue or downstream policy benefit is established.

## Evidence access

[Reproduction steps](README.md), [run records including two failures](experiments/registry.jsonl), [source verification](reproduce.py), [runner](holdout/runner.py), [measurements](holdout/measure.py), [predictions](holdout/predict.py) and [contrasts](holdout/contrasts.py). Run folders under `experiments/results/` contain raw responses, configs, hidden arrays and logs, including `holdout-llama-study-56f2fa64` and `holdout-qwen-study-52aca25d`. Read the underlying [input manifest](holdout/data/manifest.json) and [transfer analysis](transfer/analysis_summary.md) for selection constraints. The December 21 PDF is in the project root with extracted text in `../../tmp/pdfs/dec21-followup-extracted.txt`. This is internal review of the evidence, with no external submission.
