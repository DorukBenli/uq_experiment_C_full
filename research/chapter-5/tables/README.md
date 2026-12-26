# Result tables

Rebuild after restoring the run files with `python -B research/chapter-5/analysis/export_results.py` and `python -B research/chapter-5/analysis/export_costs.py` from the repository root.

## Reading the files

One estimate uses one reader, one source, one visibility filter and one seed when sampling is involved. For a method row, the value belongs to the named method. For a paired row subtract the method from the named reference. A positive value therefore favors the reference for AUROC or accuracy. The suffixes `_lo` and `_hi` are the 95% percentile interval. The number of usable resamples appears under `_draws`. Blank estimates have inadequate support or do not apply. The table never substitutes chance for an undefined AUROC.

* [Primary](primary.csv) contains the initial question, ambiguity, answer-difference and output comparisons with 1,000 whole-family draws. `E3` uses layer 16. `outputs` uses entropy, negative gap between the top two logits, greedy surprisal, a balanced ask probability and an unforced asking indicator. `combined` stacks these two models. [Above-median flags](primary-flags.csv) use a strict comparison to the median. [Support](primary-support.csv) reports positive and negative rows, harms, and initially wrong and fixed branches.
* [Base rates](base-rates.csv), [correct single-intent counts](knowledge.csv) and [binding controls](bindings.csv) report rows rather than fit results. The positive family and negative family totals can overlap. `same` means both target answers are equivalent. `known` counts how many single-intent questions the model actually answered correctly. A zero makes a positive gain impossible.
* [Dialogue controls](temporal-arms.csv) compare paired arms with equal family weight. [Judgment sensitivity](dispute-sensitivity.csv) covers the visible shared-answer subset. [Frozen predictions under alternative scoring](sensitivity.csv) and [affected outcome counts](sensitivity-rates.csv) hold the learned model fixed.
* [Layer slices](layer-slices.csv) compare existing predictions across layers. The auxiliary outcome `different_answers` indicates whether the target answers differ. It is excluded from the model inputs. [Within-pair contrasts](binding-deltas.csv) hold the question, years and evidence layout fixed and subtract the AA/BB mean from the AB/BA mean. Layer effects are exploratory.
* [Total greedy costs](greedy-costs.csv) include the labeled outcomes and controls. [Timing by role](primary-timing.csv) separates direct questions, resolved questions, appended turns and policy calls. The hidden-state decision itself uses one prefill. Its worker time includes the greedy response used to define outcomes. Peak allocation is the worker high-water mark. Generation throughput excludes checkpoint load and local downloads.

The analysis is conditional on the chosen readers and prompts. See the [protocol](../transfer-protocol.md) and [dataset audit](../data-audit.md) for the scope.
