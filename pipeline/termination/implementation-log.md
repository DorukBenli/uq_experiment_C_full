# Reproduction and validation notes

- The original cache and published tables remain in their project layout. New experiments and outputs are under `experiments/`. Each experiment directory contains its own scoring code. The analysis uses Python, PyTorch, Transformers, Hugging Face Hub/Datasets, NumPy, SciPy, pandas and scikit-learn where required. The per-run JSON records the exact revisions, GPU and installed versions.
- The live Colab runtime was an NVIDIA L4 with 23,034 MiB. Models ran in bfloat16 without quantization using public weights. Qwen2.5-1.5B revision `8faed761d45a263340a0528343f099c05c9a4323`, SmolLM2-1.7B revision `effd688a12921b4cc83e3312b6feb579f70f9c71` and Llama-3.1-8B base revision `e9a141a2091ea561b96483212645a2a05e6f99fc` were pinned. The full model IDs and revisions are stored with the results.
- The PopQA test TSV resolved at revision `098765c` and its SHA-256 was `9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b`. Preparing the 256 pairs independently in Colab and Windows with identical newline serialization gave SHA-256 `606df6e93b9257c3249996bec14754cc438b2c54aa5a63d666f209300cc662d1`. The scorer asserts that appending each answer leaves the prefix tokens intact, validates selected log probabilities against the conventional full model forward and checks the complete factorial grid. The analysis verifies that answer length ties on every assignment. Tokenization follow-up reruns use identical checkpoint revisions and batches.
- Steering uses the original dictionary, unit-normalized decoder columns, eight seeded same-layer controls and identical norm fractions within a prefix. Its shim is checked against raw unmodified logits. The crossed experiment also validates padded versus unpadded final-token indexing in a small Llama test.
- Natural generations save both answer text and token IDs. Before computing boundary metrics the analysis checks that the stopping token supplied no answer characters of its own. The smoke test exercised EOS, empty answers, merged punctuation/newline tokens, cap censoring, different stopping times in a batch, tied AUROC and alias matching.
- BoolQ uses an independently reconstructed archive calibration with recorded training moments. The audit ran an exact normalized question-string overlap check against the recovered archive. Frozen readouts use no validation labels in training. The optional incremental comparisons use held-out folds. The matched-assignment and generated-answer controls have different outcomes and use different performance measures.

## Running the matched PopQA comparisons

Run these commands from `experiments/paired-answers/`. The first two rebuild the pair manifest and its lexical audit from the source PopQA TSV. If both have already been restored from the archive, start with scoring. The scoring example uses Qwen. Use the model IDs, batch sizes and revisions in the saved metadata for the other checkpoints before running the three-model analyses. The tokenization command compares two ways to score the printed bar-newline prefix.

```sh
python paired.py prepare /path/to/popQA.tsv pairs.jsonl
python paired.py lexical-audit /path/to/popQA.tsv pairs.jsonl lexical-audit.json
python paired.py score Qwen/Qwen2.5-1.5B pairs.jsonl outputs/qwen.jsonl --revision 8faed761d45a263340a0528343f099c05c9a4323 --batch 16
python paired.py score Qwen/Qwen2.5-1.5B pairs.jsonl outputs/qwen-families.jsonl --revision 8faed761d45a263340a0528343f099c05c9a4323 --batch 16 --event-families
python paired.py analyze pairs.jsonl outputs outputs/qwen.jsonl outputs/smol.jsonl outputs/llama.jsonl
python paired.py lexical-slices outputs/assignment-margins.csv.gz lexical-audit.json outputs/lexical-slices.csv
python paired.py tokenization pairs.jsonl outputs outputs/tokenization.csv
```

The independent suites have their own protocols. [Archive reconstruction](experiments/archive-audit/README.md) · [Steering](experiments/latent-steering/README.md) · [Delimiter change](experiments/latent-steering/delimiter-swap-protocol.md) · [Generated errors](experiments/generated-errors/README.md) · [BoolQ transfer](experiments/binary-transfer/README.md)
