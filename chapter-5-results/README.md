# Chapter 5 results and handoff

**Paused at the user's request on 26 December 2026 at 18:41 Istanbul time (15:41 UTC).** All study workers stopped. The last [Colab status](stop.log.txt) showed 0% GPU use. No restart is scheduled.

[Recovery](#contents-and-recovery) · [Development findings](../research/chapter-5/evaluation.md) · [Tables](../research/chapter-5/tables/README.md) · [Study checklist](../research/chapter-5-research-plan.md) · [Evidence ledger](../research/chapter-5/evidence-ledger.md) · [Notebook snapshot](../research/chapter-5/chapter-5-colab.ipynb)

## What finished

- The development data contain **329 original temporal questions** in 184 related groups, expanded to 10,528 labeled rows per reader. Both readers completed all 39,151 greedy generations apiece, including controls. The grouped probe fits, hidden states, individual predictions, timing, uncertainty intervals and grading sensitivity are saved.
- The **1,621 held-out requests** include 339 venue contexts, 966 place names and 316 AmbigQA questions. This split is frozen. Neither model has been evaluated on it.
- We recovered 450 ClariQ histories and checked their archived outcomes. The new replay remains pending. The original Dec 21 pilot generations are missing, so the reported 116 cases remain unresolved.

| Development AUROC for whether a reply helps | Llama | Qwen |
|---|---:|---:|
| Layer 16, all evidence layouts | .731 | .839 |
| Five supervised output features, all layouts | .590 | .569 |
| Layer 16, both records visible | .686 | .526 |
| Five supervised output features, both visible | .561 | .607 |

The layer 16 advantage over the output features reverses for Qwen when both records are visible. Its exploratory layer 24 result in that condition is .804. These comparisons use development questions only. See the [estimates and intervals](../research/chapter-5/tables/primary.csv) and [layer analysis](../research/chapter-5/tables/layer-slices.csv).

## Exact stopping point

The first SEA run used the `main` development panel and seed `20261221`. Each reader generated 115,920 conditional answer draws and 16,560 direct draws. SEA uses frozen readers. No sparse autoencoder was trained.

| Reader | Saved likelihood batches | Candidate evaluations saved | Last file |
|---|---:|---:|---|
| Llama | 344 / 344 | 71,221 | `part-00343.json` |
| Qwen | 195 / 391 | 39,037 | `part-00194.json` |

**Resume at Qwen batch 196** (`part-00195.json`). There are 196 batches left. The stored batch numbers are contiguous and start at zero. The stop signal (exit −15) was intentional. The periodic log ends earlier than the saved batches. Qwen's final score table and semantic grouping are pending. **0 of 3 SEA seeds have a complete decomposition.** No conclusion about SEA performance is available.

## Contents and recovery

The 615 MB checkpoint lives outside the checkout. On the study machine its path is

```text
%USERPROFILE%\uq-experiment-archives\uq_experiment_C_full\2026-12-26\chapter-5-2026-12-26.zip
```

The [restore script](restore.py) uses Python 3.9+ and the standard library. Run only the command you need from the repository root. Each command verifies the [archive checksum](SHA256SUMS.txt) and preserves existing files. No experiment starts.

| Command | Local output |
|---|---|
| `python chapter-5-results/restore.py test` | `chapter-5-results/test.jsonl` (6.8 MB). All 7,016 test variants, grouped by `family` into 1,621 requests. |
| `python chapter-5-results/restore.py build` | `research/chapter-5/build/` (449 MB). Full frozen data and evaluation queues. |
| `python chapter-5-results/restore.py runs` | `research/chapter-5/runs/` (744 MB). All saved model outputs and partial scoring batches. |

`test.jsonl` contains the unmodified rows with `split == "test"` from `build/provenance.jsonl`. It includes reference answers for inspection. Use the separate input queues for inference. See the [split manifest](../research/chapter-5/data/manifest.json) and [dataset audit](../research/chapter-5/data-audit.md).

On another machine, append `--archive "path/to/chapter-5-2026-12-26.zip"` to the command. The ZIP and restored data are excluded from new checkouts. The previous LFS pointer is in commit `c9bfade` at `chapter-5-results/chapter-5-2026-12-26.zip`. Recovery through that commit requires the original LFS object.

The ZIP combines the [eight Colab downloads](source-exports.json) and local results. It preserves repository-relative paths. To inspect the complete historical snapshot, including old code, unpack into a separate directory.

- `research/chapter-5/runs/` holds 3,388 files including logs, generations, hidden vectors, fits, predictions, sensitivity checks, sample draws and cross-scoring batches. Look under `methods/main/20261221/` for the partial run.
- `research/chapter-5/build/` holds 40 frozen input, provenance, answer-key and queue files. Keep the answer keys separate from pre-reply inputs. The archive includes individual outputs and source-derived data. Review source terms before sharing it.
- `research/chapter-5/` includes the notebook section, implementation, tests, protocol, reports and audits. Model weights and third-party download caches are excluded.
- `chapter-5-results/original-versions/` preserves the eight earlier pilot files that differed from the local versions. The original inventories and a merged SHA-256 inventory are included.

On the study machine, `local-only/` beside the ZIP preserves download caches and temporary PDF tools in their original relative paths. They are optional for reading the saved results.

## Only if work resumes

1. Use the [existing Colab section](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=Swk0BQ3nk73O). Avoid **Run all**. The last two cells stop workers and export a checkpoint. On a fresh runtime, restore the archived `research/chapter-5/` contents under `/content/uq_chapter5/`, then load the notebook environment, pinned model snapshots and helper definitions. Preserve the saved `runs/` and `build/` paths.
2. Use the following two commands in the study launcher. The scorer checks signatures and skips completed batches. If a signature differs, check the pinned models, inputs and sample pool before proceeding.

```python
start_study("sea-main-21-resume", [
    ["experiments/cross.py", "qwen", "main", "--seeds", "20261221"],
    ["experiments/semantic.py", "main", "--seeds", "20261221"],
])
```

3. After scoring and grouping, finish the ClariQ replay for both readers. The matched comparison needs the replay's `original_mid.json`. Then run `panel_analysis("main", 20261221)` and inspect the first complete decomposition.
4. Seeds `20261222` and `20261223`, held-out transfer, the venue exclusions and remaining diagnostics are still open. Follow the [frozen protocol](../research/chapter-5/transfer-protocol.md).
