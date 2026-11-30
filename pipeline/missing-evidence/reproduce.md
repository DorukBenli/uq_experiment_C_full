# Reproduce the source-withdrawal experiment

Colab MCP executed **14 GPU scoring runs on one NVIDIA L4**, seven per checkpoint. These cover uncached replacement verification, prompted evidence status, contextual ending replay, no-passage ending replay, the new BoolQ binary answers, reversal of its verifier examples, and the new SciQ holdout. The 12 runs recording elapsed time total 28.34 minutes including model loading. The two 199-item supplemental verifications did not record duration. This iteration generated 2,560 new model–question answers (2,048 BoolQ training/validation choices and 512 fresh SciQ answers), and reused earlier frozen answers for the remaining experiments. Across all four held-out panels, each checkpoint saw 1,792 distinct questions. All 14 GPU archives passed the local checksum and identity checks.

Use Bash from the directory containing this file. The six existing SciQ/SQuAD JSONL files contain the checkpoint-specific closed-book answers and original scorer forwards. They can be regenerated from the pinned models and data using the [parent instructions](../error-detection/reproduce.md). The local experiment includes the paired contexts, removed-source retrieval scores, calibration coefficients, and individual predictions. Pinned Hugging Face revisions and package versions appear in the GPU metadata. Re-running model forwards requires PyTorch, Transformers, datasets, accelerate, scikit-learn, NumPy and an NVIDIA GPU. The analyses additionally use pandas, SciPy and matplotlib.

The calibration program also requires both 71-row `../error-detection/outputs/{qwen,llama}-squad-top1.jsonl` files, the intact retrieval manifests, and the previous study's archived coefficients and predictions in `../error-detection/retrieval/answer-confidence/`. The repository ignores the older `outputs/` directory. Restore the original files or follow the parent GPU scoring commands on a fresh checkout.

## Inspect or regenerate the model scores

The supplied corpus reproduces the intact ranking before masking the designated source. The CPU build and complete 511-document refit are documented in the [corpus report](corpus/README.md). The source text in a retrieved paragraph can still answer a question after the designated source has been withdrawn.

```bash
old=../error-detection
mkdir -p rerun
for model in qwen llama; do
  if [ "$model" = qwen ]; then oldbatch=16; statusbatch=32; barbatch=24; boolbatch=24
  else oldbatch=8; statusbatch=16; barbatch=12; boolbatch=12; fi
  answers=("$old/outputs/evidence-$model-sciq_train.jsonl" "$old/outputs/evidence-$model-sciq_test.jsonl" "$old/outputs/evidence-$model-squad_val.jsonl")
  python "$old/retrieval_eval.py" score --inputs "${answers[2]}" --requests corpus/squad_val.requests.jsonl \
    --batch "$oldbatch" --out "rerun/$model.jsonl"
  python evidence_scoring.py status --model "$model" --contexts corpus/contexts.jsonl.gz --answers "${answers[@]}" \
    --batch "$statusbatch" --out "rerun/$model-status.jsonl.gz"
  python evidence_scoring.py ending --model "$model" --contexts corpus/contexts.jsonl.gz --answers "${answers[@]}" \
    --batch "$barbatch" --out "rerun/$model-boundary.jsonl.gz"
  python evidence_scoring.py closed-ending --model "$model" --answers "${answers[@]}" \
    --batch "$barbatch" --out "rerun/$model-closed-boundary.jsonl.gz"
  python boolq/choices.py score --model "$model" --batch "$boolbatch" --out "rerun/boolq-$model.jsonl.gz"
  python boolq/choices.py score-order --model "$model" --batch "$boolbatch" \
    --reference "rerun/boolq-$model.jsonl.gz" --out "rerun/boolq-$model-reversed.jsonl.gz"
  python confirmation/holdout.py score --model "$model" --batch "$oldbatch" \
    --cohort confirmation/cohort.jsonl.gz --out "rerun/confirm-$model.jsonl.gz"
done
```

The two GPU analyses on fixed short answers deduplicate question–passage pairs across the intact and removal states. Scores are joined by question ID, passage SHA-256 and frozen-answer SHA-256. The local corpus and the independently rebuilt Colab corpus have the same decompressed SHA-256, `55b103bb38217ee87cf1f5c323fba7b30d4799236abf90cfa26781a8a88d1763`. Their gzip headers differ. The 199-request additional-scoring manifest matches byte for byte. BoolQ chooses a binary answer once, using only the question. Its scorer reuses that choice under both retrieval conditions.

## Run the analyses from the saved scores

```bash
python confidence.py calibrate
python confidence.py selective-removal
python confidence.py spread
python confidence.py status
python endings.py evaluate
python endings.py control
python endings.py ablate
python confirmation/holdout.py evaluate --inputs confirmation/{qwen,llama}.jsonl.gz --out confirmation/results
python confirmation/holdout.py intervals
python corpus/passages.py sufficiency scores/{qwen,llama}-status.jsonl.gz
python boolq/choices.py analyze
python boolq/choices.py analyze-order
python monitor/source_loss.py margin
python monitor/source_loss.py sufficiency
python monitor/source_loss.py boolq boolq/boolq-qwen.jsonl.gz
python confidence.py brier
```

Use the archived inputs for the default analysis commands. For regenerated scores, point the corresponding CLI to the new directory or replicate the included folder layout in a separate project copy. The supplemental monitor takes an unlabeled batch of top-to-second retrieval margins. It requires known availability conditions on a separate calibration sample. Those calibration anchors and the alternative passage judgments have different information requirements from the runtime answer detectors.

`python verify.py` checks the archived exports, including the recorded Colab input digest. A new run can use the local copy of the context corpus. Its compressed digest differs from Colab's independently built copy even though their uncompressed data are identical. Rebuilding a gzip file or changing inference libraries can change file-level digests. The verifier checks archived scorer identities against the digests recorded before the CLI consolidation. New scores record the consolidated scorer's digest. The per-question UIDs, passage hashes, reference checks and paired predictions provide additional points of comparison.

The joint source-head file used for the fresh evaluation was sealed before seeing the new answers' outcomes. Its SHA-256 was `d9c33c3bd91db85e99641469603529c0598377ad25ecfe0968bb79259d409bd5`. The original two matched heads are also checked against their earlier standalone digest. [Source heads](boundary-identity/heads.json) · [Earlier digest](confirmation/frozen-source.json)
