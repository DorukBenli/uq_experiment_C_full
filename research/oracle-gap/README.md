# How much of the hindsight advantage can we predict?

[Status and results](status.md) · [Strict review](reviews/round-02.md) · [Post-review checks](reviews/round-02-response.md) · [Depth figure](study/figures/depth.png)

[Live notebook, new section](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=5qOgm0xofI2o) · [Portable notebook](notebook/section.ipynb) · [Oracle explorer](study/figures/explorer.html) · [Protocol](plan.md) · [Literature](literature-review.md)

This is a new empirical study following the [earlier rejection and proposed test](../ask-again-uncertainty/reviews/next-test.md). The [original uncertainty experiments](../ask-again-uncertainty/README.md) remain separate. The replay asks models to choose an assigned intent from a supplied list, using logged human-written replies. The data have been studied before. The locked comparison concerns new outputs of Qwen3-4B. The other readers provide size and family comparisons on the same topics.

## Interpret the results

Take one row where the reader chooses the wrong intent after the first reply. If seeing the next logged exchange makes it correct, the benefit is +1. Changing a correct answer to a mistake costs one point. Other rows have zero benefit. Under an equal-turn cost and fixed number of questions, selecting higher realized benefits first maximizes accuracy. Exchanging a lower selected benefit for a higher unselected one can only improve the result. The **episode oracle** performs that ranking after seeing both outcomes. A real ranking has access only to information available before the second reply.

The **history oracle** first averages the realized benefits of records with identical visible histories, then ranks by these group averages, respecting their sizes. All episodes in a group must have the same selection probability. The bound still uses outcomes. Compare it with the episode oracle to measure how much the extra knowledge of individual outcomes matters on these data.

* The main [analysis](analysis/evaluate.py) compares exact half budgets within topics. The [score guide](analysis/README.md) explains the candidate signals. For any fixed pair of actions, a one-point gain in accuracy closes one point of the gap to the oracle.
* The [peer and ensemble tests](analysis/extension-plan.md) allow more computation on the same visible text. They distinguish changing the ranking from changing the answer. Computing more alternative answers has a cost.
* The [extra-turn experiment](analysis/frontier-plan.md) uses 449 complete histories with an upper limit on average turns. It permits spending less than the limit. Compare the same cap with a maximum of one or two additional questions per conversation. A second follow-up costs two turns in total. The selector commits before either new reply arrives.
* Each table in [study/figures](study/figures/) is a summary of the complete [per-reader estimates](study/main/). Open the [offline explorer](study/figures/explorer.html) in a browser to compare budgets. It contains aggregate numbers only.

## Reproduce

Run from this directory. No earlier notebook variables or results are required. The Colab source snapshot contains the new section alone. Its [cell index](notebook/cells.json) identifies source versions. Outputs live in the live notebook and the verified local exports.

1. Run the new section on a GPU with sufficient memory and disk space. The original A100 used bfloat16 with a non-thinking chat template and batch size 112 for the studies. It reads logits for option letters and does not sample free-form completions. The six model commit digests and protocol are in [lock.md](lock.md). Exact source digests are in [initial-lock.json](analysis/initial-lock.json). The runtime creates a new random folder each time. Downloads contain score arrays and hidden vectors, never model weights.
2. Preserve every downloaded archive together with the printed SHA-256. Seven core exports and one [path audit](experiments/audit-export.json) were recorded. The study's [export inventory](experiments/exports.json) refers to this particular run. For a separate run, keep an independent inventory with its own file names and digests and use a fresh project copy. Avoid combining multiple runs in one raw directory.
3. With the existing verified raw files, run `python -B experiments/replay.py --check study`. To reconstruct all estimates in a new directory, run `python -B experiments/replay.py --out new-study`. To import the seven exports at the same time, add `--archives PATH_TO_DOWNLOADS`. A bare checkout omits large arrays. The raw files are under `experiments/results` in the working copy.
4. Local analysis uses Python, NumPy, pandas, SciPy, scikit-learn, threadpoolctl and Matplotlib. See [runtime metadata](study/main/summary.json). The independent verifier uses the original pinned `../reply-value/local-data/records.jsonl`. If that original replay file is absent, [restore.py](data/restore.py) decodes the hash-checked records into this project's data folder. Put a copy in the stated original replay location for the independent checker. Never replace a different file.
5. The [registry](study/registry.jsonl) records runtime, seeds, pinning, probes, negative controls and intervals. Results in `study/main` use percentages and percentage points. In `study/turns/turns.json` estimates are proportions. The two-turn table converts to percentages and keeps expected turns in natural units. The [independent script](analysis/independent.py) separately reconstructs the original nine combinations of actions. [turns.py](analysis/turns.py) checks the expanded oracle by counting all remaining repairable cases after one-turn repairs.

### Full offline reconstruction

The verified working copy has the raw files. Use a **new** output folder each time. The following commands run from `research/oracle-gap`. Local versions used here were Python 3.12.1, NumPy 1.26.4, pandas 3.0.0, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8 and threadpoolctl 3.6.0.

```powershell
python -B data/check_inputs.py
python -B experiments/replay.py --out new-study
python -B experiments/diagnostics.py new-study --recompute
python -B analysis/check_turns.py new-study/turns
python -B analysis/depth_figure.py new-study/turns new-study/figures/depth.png
```

If the seven original ZIPs need importing, add `--archives PATH_TO_DOWNLOADS` to the replay command. Import the eighth ZIP before the first input check using `python -B experiments/import_run.py PATH_TO_PATHS_ZIP c7b7006609b1054b7ae2a87835c701718023ba6eb3ce0f20b2fc7fd74327a228 --dest experiments/audit-results`. Use the [source inventory](data/source-terms.md) and original [cohort builder](../reply-value/code/prepare.py) for provenance. The additional audit requires the pinned human TSV alongside the original records. The input checker derives every alternate continuation from it and checks its digest. The notebook itself embeds its own source records for this workspace.

For checking the supplied outputs without recreating them, use `python -B experiments/replay.py --check study` and `python -B experiments/diagnostics.py study`. The latter verifies all 87 files and checks the path analysis with a second optimization implementation. See [supplemental run index](study/diagnostics.jsonl), [execution notes](study/operational-log.jsonl) and [replay discrepancies](reviews/round-02-response.md#cross-environment-verification). The 102 supplemental rows count six audit runs and 96 model, method or split combinations. They are dependent analyses.

## Origin and use of the data

The dialogue texts and labeled intents come from [Aliannejadi and colleagues’ ClariQ release](https://github.com/aliannejadi/ClariQ/tree/46885a544581a0af8aff0681d29e4971807e2912/data). The [cohort builder](../reply-value/code/prepare.py) selects second exchanges, removes duplicates and forms candidate menus. See [input checks](data/audit.md) and the source repository for data terms. The original public rows are embedded for reproducibility within this workspace. Check redistribution terms before publishing the notebook. This work does not redistribute model weights, collect new user replies or claim an official ClariQ retrieval result.
