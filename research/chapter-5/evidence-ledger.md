# Evidence at the December 26 pause

All paths in code formatting below are relative to the archived `research/chapter-5/` directory. The [checkpoint](../../chapter-5-results/README.md) explains how to recover them.

| Claim | Evidence |
|---|---|
| Split counts and split integrity | [Manifest](data/manifest.json), [data audit](data-audit.md), [venue exclusions](data/catalogue_content.json) |
| Development generations, timing and memory | [Costs](tables/greedy-costs.csv), [role timings](tables/primary-timing.csv), `runs/development/{llama,qwen}/` |
| Within-source performance | [Grouped estimates and intervals](tables/primary.csv), [support](tables/primary-support.csv), `runs/fits/{llama,qwen}/predictions.parquet` and `fit_manifest.json` |
| Exploratory layers and grading choices | [Layer estimates](tables/layer-slices.csv), [label sensitivity](tables/sensitivity.csv), [review](tables/dispute-sensitivity.csv) |
| First seed sampling | [Timing and counts](tables/answer-draw-timing.csv), `runs/methods/main/20261221/{llama,qwen}/costs.json` |
| Incomplete scoring | [Worker exit and export](../../chapter-5-results/stop.log.txt), `runs/sea-main-21.log`, `runs/methods/main/20261221/{llama,qwen}/likelihood/part-*.json`. The log prints periodic progress. The batch counts use the saved files. |
| Deferred claims | No test performance, completed SEA estimates, cross-seed agreement or new replay outcome. See the [status table](section-5-status.md). |
