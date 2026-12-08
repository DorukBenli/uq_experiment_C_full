# Reproduce the Q26 source-editing experiment

Open [Research-Experiments.ipynb](https://colab.research.google.com/drive/1zlaZzlmTyd2YotZNhONEI7Mi5EjtmlRf) and run the Q26 section on a CUDA runtime. That section has its own setup and bundles the two Phase III SQuAD answer archives, the original retrieval manifest, frozen heads and scoring code. It can run independently of the external-judge pilot. The audit reads `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` from Colab Secrets. The primary experiment uses the two original base checkpoints.

For a local run, use the full Experiment C archive with the original directory structure. Install PyTorch with CUDA support, Transformers, Accelerate, Datasets, spaCy, the English spaCy pipeline, NumPy, SciPy, pandas, scikit-learn, requests and tabulate. From this directory run:

```bash
python -m spacy download en_core_web_sm
python experiment.py prepare
python experiment.py qwen
python experiment.py llama
python analyze_edits.py
python audit.py
```

The local audit reads its two credentials from environment variables. Passage preparation uses the pinned SQuAD v1 validation revision `7b6d24c440a36b6815f21b70d25016731768db1f`. Qwen uses `8faed761d45a263340a0528343f099c05c9a4323` and Llama uses `e9a141a2091ea561b96483212645a2a05e6f99fc`. The notebook records library versions, GPU type and SHA-256 hashes of the run outputs. API aliases may change and repeated calls can differ. For exact numerical comparisons retain the archived scores, audit responses and runtime manifest.

## Analysis choices fixed before scoring

- Start from the 512 SQuAD validation questions per checkpoint. Use the designated excerpt as C0 even where retrieval previously ranked another source first. Verify the original SQuAD character offset after mapping whitespace and truncation into the archived excerpt.
- Edit and bootstrap seed is 260612. Prefer a typed distractor from the same article, with approximately matched length. C4 requires a different entity of the same type outside the answer sentence. Reject substitutions that exceed the original excerpt budget. Report validity per condition and each exclusion reason.
- Hold exact-match-based constructions fixed for the containment reanalysis. C2 and C3 describe intended relations. A grade mismatch can still be a valid answer and deleting a sentence can leave implicit evidence.
- In the primary retrieval analysis, compare the forced passage cosine with the strongest other document in the frozen 512-paragraph index. A negative margin is possible here. The secondary analysis copies the original top-one cosine and margin into every condition.
- Apply the archived median imputation, normalization, coefficients and intercepts. Reuse the archived passage scores for unchanged text. Recompute the original likelihood and both verifier label orders for new text. Both head families are frozen.
- Use the same questions across all five conditions for the primary contrasts. A missing C4 therefore excludes a case from the primary estimate even when C1–C3 succeed. Row-level scores retain independently valid conditions. Compute 2,000 paired article-bootstrap replicates. Count the finite draws separately for each metric. The low/high confidence cut is the median among scored questions within checkpoint and grade definition.
- Require positive lower bounds on H1 in both classes, a positive original gap, an H2 point estimate below half the original gap, and an H4 interval containing zero for each checkpoint. Report the interval on H2 minus half the original gap as a precision diagnostic. The H4 criterion cannot demonstrate practical equivalence.
- For the diagnostic audit, sample up to five validated examples per model and condition, with both grade classes represented where available. Both API judges see only the question, candidate and passage. Report agreement with intent and fluency. The sampling scheme is enriched and the judges do not establish human ground truth.

The original notebook also contains a separate source-withdrawal API pilot. Its scores and estimand are distinct from Q26.
