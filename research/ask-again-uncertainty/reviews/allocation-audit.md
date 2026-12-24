# Retrospective allocation audit for R1-003

This audit uses only the saved holdout outcomes and the already fitted, frozen 63-question training-set predictions. It does not fit a model or call an inference service. For each reader, 1,608 paired states cover 402 source questions; each question contributes two original and two swapped archive states. All U and R outcome and score keys match, and the saved JS scores are identical across wordings. The allocated diagnostic is `mean(AP + w*(AT−AP))`, not a real ask/no-ask policy: unselected states still have the scripted unresolved second turn. Alignment is `mean(w*G_align)`. All reported percentages below are percentage points unless labeled as selection shares or conditional means.

Within each population and bootstrap sample, the fixed scores are ranked anew at a 50% budget, with exact cutoff ties split fractionally. The 95% paired percentile intervals use 5,000 whole-question multinomial bootstrap draws, seed 20261224. All versions, outcomes and rankings of a sampled question travel together. Intervals condition on the original fixed training set and fitted predictions; they do not include training or model uncertainty. Random uses a fractional half allocation; each oracle ranks by the realized outcome for the particular target, wording and population, so it is unattainable headroom, not a deployable comparator. Detailed levels, paired differences, intervals, exact selection mass, selected stratum shares, conditional alignment and oracle headroom for both joint rankings versus JS and random are in `allocation-audit.json`.

## Frozen cross-scoring

Accuracy values use the wording shown in the row. `joint_U` and `joint_R` are respectively the frozen U- and R-trained joint-gain scores; neither is refitted to the scored outcome. Parentheses show paired difference versus JS and its interval.

| Reader / outcome | joint_U | joint_R | JS |
|---|---:|---:|---:|
| Llama U | 52.43 (+5.29 [3.92, 6.69]) | 48.51 (+1.37 [0.31, 2.27]) | 47.14 |
| Llama R | 57.99 (−1.27 [−2.55, −0.06]) | 60.45 (+1.18 [0.40, 1.96]) | 59.27 |
| Qwen U | 43.00 (+11.41 [9.67, 13.09]) | 34.92 (+3.33 [2.08, 4.51]) | 31.59 |
| Qwen R | 56.22 (−1.71 [−3.26, 0.00]) | 58.80 (+0.87 [−0.06, 1.87]) | 57.93 |

The separately trained R ranking differs in labels, features, fit, and outcome distribution from the U ranking; cross-scoring is descriptive and does not isolate any one of these changes.

## Pooled alignment: exact selection decomposition

Each selection contains exactly 804 states of 1,608 (50%). Because same-answer alignment is identically zero, the point estimate and each bootstrap draw satisfy, to numerical precision:

`allocated alignment = 0.5 × selected different-answer share × mean alignment among selected different-answer states`.

| Reader / outcome | ranking | selected different share | conditional alignment | allocated alignment |
|---|---|---:|---:|---:|
| Llama U | joint_U | 57.59% | 41.95% | 12.08 |
| Llama U | joint_R | 80.60% | 39.62% | 15.97 |
| Llama U | JS | 87.44% | 38.41% | 16.79 |
| Llama R | joint_U | 57.59% | 39.36% | 11.33 |
| Llama R | joint_R | 80.60% | 34.76% | 14.01 |
| Llama R | JS | 87.44% | 32.40% | 14.16 |
| Qwen U | joint_U | 50.50% | 39.53% | 9.98 |
| Qwen U | joint_R | 72.76% | 31.32% | 11.40 |
| Qwen U | JS | 85.45% | 28.13% | 12.02 |
| Qwen R | joint_U | 50.50% | 43.97% | 11.10 |
| Qwen R | joint_R | 72.76% | 36.28% | 13.20 |
| Qwen R | JS | 85.45% | 32.72% | 13.98 |

On U, joint_U minus JS allocated alignment is −4.71 [−5.27, −4.12] for Llama and −2.04 [−2.77, −1.35] for Qwen; nevertheless, its selected different-answer conditional mean is higher by 3.55 [2.20, 4.94] and 11.40 [9.86, 13.04]. That conditional comparison evaluates different sets chosen by each method; it is not an individual-level matched treatment effect. The decomposition shows that pooled alignment cannot alone establish a within-eligible ranking failure.

## Equal-budget reallocation within agreement strata

The budget is reset separately inside the 804 different-answer states and separately inside the 804 same-answer states, selecting exactly 402 state-equivalents each time. These are different allocations from filtering the pooled selection. For different-answer states, joint_U minus JS allocated alignment is:

| Reader | U outcomes | R outcomes |
|---|---:|---:|
| Llama | +0.53 [−0.37, 1.31] | +0.96 [0.06, 1.80] |
| Qwen | +2.33 [1.46, 3.33] | +1.71 [0.75, 2.74] |

For joint_R minus JS the corresponding results are Llama U +0.40 [−0.16, 0.81], R +0.68 [0.06, 1.18]; Qwen U −0.34 [−1.24, 0.62], R +0.06 [−0.81, 1.06]. The within-different conditional alignment difference is twice the allocated-alignment difference because all selected cases are eligible and the budget is 50%. These retrospective intervals were not a prospective selection rule.

All same-answer alignment levels and differences are exactly zero. On U outcomes, the same-answer joint_U versus JS gain-allocation difference is +9.95 [7.40, 12.50] for Llama and +18.78 [16.29, 21.95] for Qwen; on R outcomes it is +1.43 [−0.68, 3.36] and +0.56 [−1.68, 3.30]. Thus the gain ranking can allocate differently on cases where the alignment diagnostic cannot distinguish the reference strings; this does not identify an internal repair mechanism.

## Random and matched oracle references

Each cell gives random → oracle within that exact outcome wording and population. The gain oracle maximizes `AP+wG`; the alignment oracle maximizes `w*G_align`. Values are accuracy or allocated alignment percentages, not differences from random. Complete paired headroom intervals for both frozen joint scores are in the JSON.

| Reader / outcome | population | gain random → oracle | alignment random → oracle |
|---|---|---:|---:|
| Llama U | pooled | 43.50 → 62.62 | 9.09 → 18.19 |
| Llama R | pooled | 53.31 → 67.13 | 7.44 → 15.05 |
| Qwen U | pooled | 30.22 → 50.09 | 6.50 → 13.15 |
| Qwen R | pooled | 52.97 → 67.23 | 7.54 → 15.28 |
| Llama U | different | 41.32 → 57.34 | 18.17 → 25.00 |
| Llama R | different | 47.64 → 59.89 | 14.88 → 25.00 |
| Qwen U | different | 29.04 → 47.64 | 13.00 → 22.95 |
| Qwen R | different | 47.01 → 57.77 | 15.08 → 25.00 |
| Llama U | same | 45.68 → 66.85 | 0.00 → 0.00 |
| Llama R | same | 58.99 → 68.22 | 0.00 → 0.00 |
| Qwen U | same | 31.41 → 52.55 | 0.00 → 0.00 |
| Qwen R | same | 58.92 → 68.66 | 0.00 → 0.00 |

For example, pooled U gain headroom above joint_U is 10.20 for Llama and 7.09 for Qwen; pooled R gain headroom above joint_R is 6.69 and 8.43. These headrooms and the baseline outcome distribution change with wording.

## Named-neutral point check

As an additional point-only sensitivity, replace U's unresolved P with the recorded N reply that explicitly names both years, retaining the U truthful outputs and frozen U ranking. Llama joint_U is 53.82% versus JS 51.46% (+2.36 pp); Qwen joint_U is 45.37% versus JS 47.61% (−2.24 pp). Random/oracle levels are 46.86/65.55% and 42.99/56.34%, respectively. No interval was calculated for this spot check. It changes the unresolved wording and must not be read as a causal mechanism or a natural-dialogue policy.

## Checks and limitations

The code verifies unique complete outcome/score keys, paired metadata, four states per source, finite scores, exact shared JS forecasts, 50% selected mass in every bootstrap draw, zero alignment for same-answer references, and the allocation decomposition. It independently recalculates strict exact matching from raw outputs. Sixty point estimates across both readers, U/R, joint, JS, random and the appropriate saved oracles reproduce `holdout/predictions/predict-{llama,qwen}.json` within 1e−12. Separate analytic tie and multiplicity checks passed. The reviewer’s specified pooled shares, selected conditional means and within-different U point estimates are reproduced. Input file SHA-256 digests are in the JSON. `allocation-audit.py` SHA-256: `80c79648fd93f56167674daf5ba4b64193a8974570cbde01d9689436b26ab650`; `allocation-audit.json` SHA-256: `1a46a1b699c21a3a3da8c83c0d2b2a65d473149269dcf2b1432f1ef49bda526a`.

All cases, references and follow-ups are constructed under the existing four-row archive protocol; exact-string matching is not semantic verification. These findings describe allocation on this selected holdout and these two readers. They do not establish a learned response-repair signal, the causal role of echo, generalization to an established independent clarification benchmark, or policy utility. No U/R label-feature cross-fit or new independent outcomes were produced, so the Main-review acceptance criterion for a learned-signal or mechanism claim remains unmet.
