# When does learning the year improve an answer?

This directory contains a follow-up to the 21 December report in the repository root. All new experiments live below [the new heading in Colab](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=qcC8nCKePSf-). The [portable notebook](notebook/section.ipynb) preserves new cells 37–60 through the paired estimates and plot, without cached outputs. The live notebook also includes an explanatory note and [the final transfer table cell](notebook/transfer_cell.py) at index 62, ID YXDIis20W8H3. Run that source after cell 60 to display the extra table. [Cell IDs and source digests](notebook/cells.json) link the two copies. The study uses scripts, data and model revisions selected before the relevant evaluation.

## What to read

The [EMNLP Main status](status.md) records a first-round internal rejection, the [independent review](reviews/round-01.md) and [subsequent checks](reviews/decision-checks.md).

* [The first design](plan.md) compares two rankings of when to ask. [Corrected estimates](analysis/corrected.json) and an [audit](analysis/summary.md) document the numerical tie correction.
* [The transfer design](transfer/protocol.md) uses 142 constructed cases from 114 MultiWOZ dialogues. [Wording checks](analysis/restatement-summary.md) compare earlier and revised prompts on both tasks.
* [The confirmation design](holdout/plan.md) fixes the primary contrast on 402 additional temporal questions. [The input audit](holdout/data/README.md) describes how paraphrases and label swaps were handled. [The execution lock](holdout/lock.md) records hashes and the batch size.
* [Literature](literature-review.md), [methodology](methodology.md), [decisions](decisions.md), [claim ledger](evidence-ledger.md) and [run registry](experiments/registry.jsonl) trace the analysis.

## Reproduce from the notebook

Run the new section from its heading in a fresh Colab GPU runtime. There is no dependency on an earlier notebook variable or on the closed-book E3 output directory. The setup creates a different folder for each run. The inputs are embedded and hash checked. The model downloads use the same pinned public checkpoints as the earlier notebook. Each experimental stage exports a ZIP to the browser and prints its SHA-256 digest. Preserve that digest with the download. The final summary reads the individual files in the new runtime directory. The active runtime is temporary.

The original environment had an A100-SXM4-80GB, Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1 and huggingface_hub 1.33.0. The files inside each run folder contain the exact revision, templates, letter token IDs and runtime settings. Decoding is greedy in bfloat16. Bitwise equality is not guaranteed, especially across batch shapes. A smaller batch may alter outputs. The layer files store one last-token vector per input and preserve the source, archive and variant order.

## Reproduce from the local files

Run commands from this directory. The current workspace already contains verified, unpacked outputs in `experiments/results`. A new checkout can reconstruct them from the notebook exports. Use a separate copy or a fresh output path for reruns. Many scripts open outputs in exclusive mode to prevent accidental replacement.

1. Import each ZIP with `python experiments/import_run.py PATH_TO_ZIP EXPECTED_DIGEST`. Use a fresh destination for a new set of run identifiers. The importer checks every member, rejects paths outside the selected directory and refuses to change an existing file.
2. The original temporal inputs and MultiWOZ source cases are in `../../pipeline/pretoken-steering/reclarification`. The new input builders and attribution are in [holdout/data](holdout/data/README.md) and [transfer](transfer/protocol.md). The portable notebook also carries the exact evaluation arrays. For a checkout that omits raw arrays, run `python notebook/restore_data.py`. This only decodes validated data literals. It executes no notebook code.
3. For CPU analysis use Python 3.12, NumPy, SciPy, pandas, scikit-learn, threadpoolctl and Matplotlib. The local environment used NumPy 1.26.4, SciPy 1.17.0 and scikit-learn 1.8.0. Run `python reproduce.py --check` for a read-only check of completed results or `python reproduce.py --out NEW_DIRECTORY` for a fresh analysis from the row files. The latter can take several minutes. It requires one complete set of result folders.
4. The earlier `frozen.json` records a superseded analysis with numerical ties broken by roundoff. `corrected.json` uses the same outcomes and protocol with exact zero handling. The paired result is independently reconstructed in `analysis/verify.py`. For the later intervention, `holdout/measure.py` computes the primary effects and `holdout/independent.py` reconstructs the main comparisons. `holdout/predict.py` fits only on the first 63 questions. Its interval estimates condition on that training set. `python holdout/contrasts.py` compares all 88 transfer table entries to the independent implementation and computes paired differences between rankings. It expects saved score files and a fresh destination for `contrasts.json`.

## Data and scope

Michael J. Q. Zhang and Eunsol Choi released [SituatedQA](https://github.com/mikejqzhang/SituatedQA/tree/1ef854512fe0f692ca55f92ff2feedf3d7612eda) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The derived temporal archives retain that license. Changes include selecting four dated rows, constructing dialogue turns and explicitly swapping bindings in a separate counterfactual condition. The catalogue inputs adapt the [MultiWOZ repository](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b) and its [license](https://github.com/budzianowski/multiwoz/blob/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/LICENSE). The human role-play turns, synthetic property requests and scripted clarifications are distinguished in the transfer design. Historical accuracy outside the displayed records was not adjudicated. The project does not redistribute model weights.
