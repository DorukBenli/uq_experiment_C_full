# Experiment C: are SAE latents more robust error detectors than supervised probes?

Status as of 29 Nov 2026. Model: Llama-3.1-8B (base). SAEs: LlamaScope `llama_scope_lxr_8x` (32k latents) via
`sae_lens`. Benchmark: ProbeDrift (Stacey et al., EMNLP 2026). Metric: PRR (prediction-rejection ratio),
95% paired bootstrap intervals. Features: residual stream averaged over the answer tokens.

## Findings in one paragraph
The broad claim "SAE features are more robust than probes" did not hold. A narrower one did: at layer 24, a
signed sum of the 10 SAE latents most correlated with correctness carries error signal beyond answer
length/format, and this replicated (pre-registered) on NQ-Open and WebQuestions but not PopQA. On SciQ the earlier
"SAE edge" was answer length. Absolute PRR is modest (~0.3; length alone ~0.2). The most-selected layer-24 latents
(22805, 310) fire on line endings; next step is steering them to test whether they track "readiness to end the
answer". Full write-up: the shared doc "EMNLP 2026 Uncertainty Papers: Landscape & Directions".

## Data (not in this zip, ~1.6 GB)
Google Drive folder `uq_experiment_C` (ask Salih for access):
- `llama_run/shard_*/` - 33 shards: `rows.jsonl` (id, source, pred, gold, correct, f1) and `L{8,12,16,20,24,28}_{mean,last}.npy`
  (fp16 activations, 16,504 ProbeDrift prompts)
- `llama_run/membership.json` - which prompt ids belong to each (dataset, OOD setting, train/eval) split
- `llama_run/align.jsonl` - AlignScore per prompt;  `llama_run/analysis/` - first-run results (results.csv, summary.csv)
Download headless with `gdown --folder <link>` (gdown sometimes skips one file; re-fetch it by id).
The replication answers/activations (3,000 prompts) were not kept: regenerate with `python scripts/generation.py replicate --out /content/rep` (~5 min on an A100/L4,
greedy, so deterministic up to GPU numerics).

## Scripts (run in this order)

Run the commands from this directory. Use `--help` on each command for its inputs and options.

| Step | Command | What it does | Needs |
|---|---|---|---|
| 1 | `python scripts/generation.py cache --model unsloth/Meta-Llama-3.1-8B --out llama_run` | greedy answers + activations for all ProbeDrift splits | GPU 24 GB, ~2-3 h |
| 2 | `python scripts/generation.py align-cache --run llama_run` | AlignScore correctness labels | GPU, AlignScore ckpt |
| 3 | `python scripts/probes.py initial --run llama_run` | first pass: ridge, SAPLMA, SAE top-1/top-10/ridge, layers x mean/last | GPU (SAE encode) |
| 4 | `python scripts/probes.py bootstrap --run llama_run --out res2` | follow-up 1: 3 SAPLMA seeds, AlignScore + archive overlap labels, bootstrap, latent ids | GPU or CPU |
| 5 | `python scripts/probes.py format --run llama_run --out res3` | follow-up 2: length/format baseline, "format + SAE" stacking | GPU or CPU, ~1 h |
| 6 | `python scripts/generation.py replicate --out /content/rep` | answers + activations on NQ-Open, PopQA, WebQuestions | GPU |
| 7 | `python scripts/generation.py align-replication --run /content/rep` | AlignScore for the replication answers | GPU |
| 8 | `python scripts/probes.py replication --train_run llama_run --rep /content/rep --pools triviaLOO,sciqLOO` | pre-registered replication analysis (plan in its docstring) | GPU or CPU |

To include all original shift settings in step 1, run

```bash
python scripts/generation.py cache --model unsloth/Meta-Llama-3.1-8B --datasets sciq,trivia_qa,qa \
  --settings ID,OOD_LEAVE_ONE_OUT,OOD_ONE_DATASET_SAME_TASK,OOD_DIFF_TASK,OOD_ONE_DATASET_DIFF_TASK --out llama_run
```

## Environment notes (things that broke)
- ProbeDrift: `git clone https://github.com/joestacey/ProbeDrift && pip install -e ProbeDrift`.
- Model: `unsloth/Meta-Llama-3.1-8B` is an ungated copy of the base weights (no HF token needed).
- AlignScore with transformers 5: `pip install --no-deps git+https://github.com/yuh-zha/AlignScore.git`, then patch
  `model.py` (import AdamW from `torch.optim`) and `inference.py` (`BERTAlignModel.load_from_checkpoint(..., model=model,
  weights_only=False)`). Checkpoint: `yzha/AlignScore/AlignScore-large.ckpt`.
  Empty/symbol-only answers crash its sentence splitter: replaced by "none" in the scorers.
- Generation: strip the trailing space after "Answer:", stop at newline (`stop_strings`), cut answers by decoded text.
- Colab: runtimes are reclaimed when idle even if a background job runs - run long jobs in the foreground.
  sklearn MLPRegressor needs `hidden_layer_sizes=` as a keyword.

## Results files
- `results/followup1/` - results2.csv (PRR per layer/label/dataset/setting/method), boot2.csv (CIs, paired diffs),
  latents2.json (top-10 latent ids per split)
- `results/followup2_format_baseline/` - results3.csv, boot3_diffs.csv (paired differences, 95% CI)
- `results/replication/` - rep_results.csv, rep_boot.csv (H1-H3 per cell, `holds` column), rep_latents.json,
  rep_analysis_summary.txt (run log)
The original plan included an additional training pool using all ProbeDrift rows. The reported replication omitted it for computational cost. Step 8 selects the two reported source pools explicitly. Omitting `--pools` runs all three originally planned pools.

## Open next steps
1. Steering: amplify/suppress L24 latents 22805 and 310 during generation; does the answer length/termination or
   accuracy change, and does the uncertainty score follow?
2. Check whether the gain survives when format features are given to SAPLMA too (fmt_saplma exists in follow-up 2,
   not in the replication script).
3. Directions A/B from the doc (aleatoric/epistemic decomposition with mechanistic features).
