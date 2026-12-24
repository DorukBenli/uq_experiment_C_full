# Exploratory paired restatement analysis

`restatement.py` compares matched original and revised rows and is importable as `analyze_pairs(original, revised, cluster_of=None, draws=5000, seed=20261224)`. It validates state keys and metadata, uses exact NFKC/casefold/whitespace equality, checks each forecast and raw A/B value, compares D/P/T accuracies, G, G_direct, G_align, exact candidate echoes and fixed-original-score 50% allocations, and reports paired percentile intervals from whole clusters with reranking within each draw. Temporal clusters are source IDs; catalogue callers supply a dialogue-to-identical-normalized-transcript mapping, prepared for this dataset in `restatement-transcript-clusters.json` (114 dialogue IDs, 112 merged transcript clusters). No resulting comparisons are fresh confirmations. Four synthetic integrity, clustering and analytic tests pass with `python research/ask-again-uncertainty/analysis/restatement_test.py -v`.

## Temporal results

Full raw pairs: 252 states and 63 source clusters in each model. All p0/p1/p2/ask order-averaged values and raw A/B entries are exactly identical between the original and revised files. The revised output retains both the original unresolved reply and an additional reply naming both candidate years. All candidate years are outside the answer vocabulary in all 252 states. Echo requires normalized exact equality to either candidate year.

The primary exploratory subgroup is the 63 same-answer natural-archive states. In percentage points, the paired decrease in G = AT−AP from original to restated is 65.87 [53.17, 78.57] for Llama and 43.65 [27.78, 59.52] for Qwen. Llama G changes +62.70 to −3.17; Qwen +55.56 to +11.90. G_align is exactly zero for this subgroup under both wordings. Echo reductions and gain reductions co-occur; this comparison of entire suffix changes does not establish causal mediation.

| Model | AP original → revised | AT original → revised | AT paired change, 95% interval | Placebo exact-year echo, all states |
|---|---:|---:|---:|---:|
| Llama | 15.87 → 68.25% | 78.57 → 65.08% | −13.49 pp [−22.22, −5.56] | 188 → 35 / 252 |
| Qwen | 7.94 → 65.08% | 63.49 → 76.98% | +13.49 pp [+4.76, +22.22] | 232 → 87 / 252 |

The Llama AT decline is a material warning: its lower gain is not explained solely by improved unresolved accuracy. On all 252 states Llama AT falls 81.15%→68.85% (−12.30 pp [−18.65, −6.75]); Qwen rises 60.12%→71.03% (+10.91 pp [4.76, 17.66]). Placebo echo transition counts (old echo/new echo, old echo/new non-echo, old non-echo/new echo, neither) are (35,153,0,64) for Llama and (87,145,0,20) for Qwen. These are state counts, not independent sample sizes.

On same-answer natural states, the revised named-neutral G is −4.76 pp for Llama and +7.14 pp for Qwen; named-neutral AP minus standard revised AP is +1.59 pp [−4.76,+7.94] and +4.76 pp [−1.59,+11.11], respectively. All intervals are descriptive paired cluster percentile intervals; no multiple-comparison correction is claimed. Full results, score allocations and other subgroup breakdowns are in `restatement-llama-temporal-v2.json` and `restatement-qwen-temporal-v2.json`.

The code reports fraction of original G removed only as a descriptive ratio; a negative revised gain can yield over 100%, and a zero original gain yields null. The reference model forecasts remain from the prior question wording; the whole revised answer suffix adds words and changes recency. Neither method nor subgroup was selected on fresh independent data. Pending independently recomputed analysis and review, avoid statements about general user behavior.

## Catalogue results

Original and restated runs have 142 matched states, with 112 clusters after merging identical normalized transcripts across 114 dialogue IDs. Original/revised raw A/B probabilities and derived p0/p1/p2/ask are identical for every state. Exact-name echo means a normalized output equal to either candidate entity, not a substring. No candidate name equals an answer vocabulary value in these cases.

Among 71 same-answer states, Llama G changes 42.96→0.00 pp, a paired reduction of 42.96 pp [31.75,54.17], with AP 53.52→100.00% and AT 96.48→100.00%. Qwen G changes 17.61→0.70 pp, reduction 16.90 pp [8.70,25.76], with AP 81.69→98.59% and AT unchanged at 99.30%. Alignment is zero throughout same-answer cases. Across all 142 states, placebo exact-name echoes fall Llama 58→0 and Qwen 27→1, all outside the menu. Transition coalitions (old echo/new echo, old echo/new non-echo, old non-echo/new echo, neither) are (0,58,0,84) for Llama and (1,26,0,115) for Qwen. Models and cases are reused, so these are exploratory prompt-sensitivity measurements rather than independent confirmation. `restatement-llama-catalogue.json` and `restatement-qwen-catalogue.json` contain all contrasts and intervals.

## Holdout measurement implementation

`../holdout/measure.py` implements the separate H2 protocol; it requires complete actual U/R results and archived reference files, uses generic C from U and lengths recorded for U/R/C, and does not use these development results in actual holdout estimates. Primary clusters are source IDs; a separate sensitivity excludes prior near-duplicates and resamples connected lexical components using `../holdout/data/sensitivity_clusters.json`. Strict echo transitions exclude cases where either date is an answer. The decomposition partitions each eligible same-answer AP change into net echo-to-correct and net other-wrong-to-correct changes and verifies that the pieces sum exactly. It also reports C contrasts, named-neutral U/R where present, truthful harms, off-menu rates, prompt lengths, formatting sensitivity, and inputs' hashes. Four tests pass.

Bootstrap sampling uses the same Python `random.Random(seed)` choices, represented as cluster multiplicities and aggregated with NumPy. A development-only 73-draw fixture compared every point estimate and interval against the original loop implementation with maximum absolute difference 5.6e−17. A separate 1,764-state synthetic replication completed 5,000 draws in 1.3 seconds on this local runtime. These fixtures provide implementation checks only, not holdout results. The holdout outputs are not yet available at this writing.
