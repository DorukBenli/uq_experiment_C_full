# Joint arm audit: bounded archive-string measurement

**Finding.** In the locked source-grounded same-string slice, the measured truthful-versus-unresolved gap depends on both the unresolved reply and the final answer instruction. Llama's primary gap difference is 50.75 percentage points (pp), but includes a 38.81 pp rise in unresolved accuracy and an 11.94 pp fall in truthful accuracy. Qwen's analogous 31.34 pp difference becomes 1.49 pp with the named-unresolved reply; its pooled named result is −0.06 pp. These are comparisons of scripted outputs, not user-turn utility, causal repair, semantic equivalence, or an identified effect of intent information. R1-002/004/005 can be addressed by this narrowed description; the independent Main-level issue R1-001 remains open.

## Arms, actions and available information

All conditions use full four-row archives, explicit candidate years, the same model and forced single-answer instruction. The final answer is free text, not constrained to a menu. U is the original instruction; R prefixes the exact original question. C prefixes a generic reminder **only to P**. Each source pair has both candidate years weighted equally in scoring. R changes suffix content, length and recency together; C is not an exact length match.

| Arm | State supplied before final answer | Available action / access |
|---|---|---|
| D | Already-present partial reply naming two possible years; no second assistant/user turn | No-turn answer, U or R. Same visible records and year candidates. |
| P | Assistant asks the scripted question; user says “I only know it was one of those two years.” | An unresolved second user turn, U or R; also C on this reply only. |
| N | Same question; user says “I mean either YEAR1 or YEAR2.” | Unresolved second turn explicitly repeating both candidate years, U or R; not interchangeable with P. |
| T | Same question; user says “I mean YEAR.” for each candidate in turn | Two counterfactual truthful replies; evaluate each against its corresponding record and average, U or R. |
| C | P plus “Original question: Please answer the user's original question using the supplied historical records.” | Generic cue after an unresolved turn; no C version of T, D or N exists. |

The shared menu forecasts p0/p1/p2 and ask use explicit answer options in separate prompts, in both letter orders; generation arms above do not. The deterministic parser can read the four displayed year–value bindings. Swapping bindings changes the displayed archive and reference answers, so swaps are controlled synthetic conditions, not additional source questions. D_R is an available no-turn restatement alternative to T_U; their saved same-string accuracy difference T_U − D_R is 21.14 pp Llama and 3.86 pp Qwen (point estimates only in `audit-*.json`). These are not cost-adjusted interactive policy comparisons. No observed response distribution, user burden, latency valuation or ask/no-ask policy is specified.

## Paired results

Accuracy percentages below use NFKC, casefold, whitespace collapse and exact equality with the displayed archive reference. T averages the two corresponding truthful outcomes. Primary sample: 402 source-grounded same-string states, one per unique source ID. Brackets are 95% paired percentile intervals, 5,000 bootstrap draws by source question, seed 20261224; the second model shares these sources and is not an independent dataset. Full results and intervals: [H2 Llama](../holdout/H2-llama.json), [H2 Qwen](../holdout/H2-qwen.json); scripts [measure.py](../holdout/measure.py), [runner.py](../holdout/runner.py).

| Reader | D U → R | P U → R | N U → R | T U → R | C on P |
|---|---:|---:|---:|---:|---:|
| Llama | 32.34 → 54.73 | 17.16 → 55.97 | 26.12 → 59.95 | 75.87 → 63.93 | 45.52 |
| Qwen | 23.38 → 49.75 | 7.96 → 53.73 | 43.03 → 58.96 | 53.61 → 68.03 | 30.10 |

| Reader | D: R−U | P: R−U | T: R−U | C−P_U | P_R−C |
|---|---:|---:|---:|---:|---:|
| Llama | 22.39 [17.66, 27.11] | 38.81 [33.83, 43.78] | −11.94 [−15.30, −8.58] | 28.36 [23.63, 32.84] | 10.45 [6.72, 14.43] |
| Qwen | 26.37 [21.64, 31.09] | 45.77 [40.80, 50.75] | 14.43 [10.95, 18.16] | 22.14 [17.91, 26.37] | 23.63 [18.91, 28.61] |

For P and N, define `B_X = (T_U − X_U) − (T_R − X_R)`. This is a paired gap change, not the effect of the suffix on T or X alone. The no-turn direct contrast replaces X with D.

| Reader, sample | T−P U / R; B_P | T−N U / R; B_N | Direct B_D |
|---|---:|---:|---:|
| Llama, same source | 58.71 / 7.96; **50.75 [45.40, 56.09]** | 49.75 / 3.98; 45.77 [40.42, 51.00] | 34.33 [29.35, 39.55] |
| Qwen, same source | 45.65 / 14.30; **31.34 [25.37, 37.44]** | 10.57 / 9.08; 1.49 [−2.62, 5.72] | 11.94 [6.47, 17.29] |
| Qwen, pooled 1,608 states | 47.70 / 25.65; 22.05 [18.07, 26.06] | 22.17 / 22.23; **−0.06 [−2.36, 2.30]** | 7.74 [4.29, 11.13] |

The pooled sample comprises four states for each of the same 402 IDs: two source-grounded and two swapped. The 804 different-string states yield B_P 34.02 [30.66, 37.25] pp for Llama and 12.56 [9.20, 15.98] pp for Qwen; corresponding B_N values are 30.78 [27.49, 34.08] and −0.68 [−3.05, 1.68] pp. These are secondary, not independent replications. The R versus C contrast concerns P only and cannot show that question-specific content changes the T−P interaction.

## Labels, alias and adverse checks

The [manifest](../holdout/data/manifest.json) pins SituatedQA revision `1ef854512fe0f692ca55f92ff2feedf3d7612eda`, source hashes and CC BY-SA 4.0 attribution to Zhang and Choi. Selection retained 76 test, 104 dev and 222 train questions, each producing two source and two binding-swapped states. Construction requires two distinct normalized answer strings with at least two years each, displays two occurrences of each string, excludes prior IDs/texts and records additional exclusions. Gold labels describe displayed archive strings, not independently checked historical facts; swaps are artificial. Source dates predict original labels in this selected set and reverse on swaps. Training/holdout separation does not establish separation from the unavailable E3 pilot or pretraining.

Exact matching treats punctuation, spelling and aliases as distinct; no blinded semantic equivalence annotation was performed. Direct check of `situated.json` source ID `-7757189852370426684`, “what is the most populous city in the us,” shows vocabulary `Ney York Cirty` and `Ney York City`; years 2020 and 2011 receive different strings despite an obvious possible alias/typo. Neither spelling establishes historical correctness. This case is retained and its semantic status is unadjudicated. The matcher sensitivities in [audit-llama.json](../holdout/audit-llama.json) and [audit-qwen.json](../holdout/audit-qwen.json) use alternative automatic matching, not human validation: same-source B is 53.61 pp and 33.08 pp respectively under loose matching, versus 50.75 and 31.34 strict.

Adverse results are material: Llama T falls under R; Qwen's named comparison is inconclusive on same-source and pooled states. The Llama P echo transition counts are 158 echo→correct and 2 correct→echo, with four other-wrong→correct and four correct→other-wrong; zero states were excluded by the year-as-answer rule in that slice. These are observed paired output transitions, not evidence of mediation or internal knowledge. The December 21 closed-book outputs are unavailable; these open-book outcomes do not establish their mechanism. Additional semantic claims require blinded label/output adjudication and reporting of disagreement; broader clarification claims require an independent natural-dialogue evaluation.
