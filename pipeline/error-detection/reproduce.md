# Reproducing the GPU experiments

Run the commands below in Bash from the folder containing this file, with the project's adjacent `termination` folder available. Use an NVIDIA GPU with enough memory for the chosen checkpoint. The recorded Colab runs used an L4. The per-run metadata in `outputs` pin model and dataset revisions, record library versions and identify each output by SHA-256. Create a fresh directory so repeated runs preserve the original scores.

The source checkout contains the experiment code. Commands that consume archived data require the corresponding cohorts, fitted weights and result files at the paths shown below. Generate them in an earlier step or restore them from the original run.

## Generate and rescore the model's own answers

```bash
mkdir -p rerun
for m in qwen smol llama; do
  batch=16
  if [ "$m" = llama ]; then batch=8; fi
  for d in nq wq; do
    python runner.py generate --model "$m" --dataset "$d" --n 768 --batch "$batch" --out "rerun/$m-$d.jsonl"
  done
done
python runner.py sae-replay rerun/llama-nq.jsonl rerun/llama-wq.jsonl \
  --calibration ../termination/experiments/archive-audit/trivia-calibration.json --out rerun --batch 12
python analyze.py fresh rerun/{qwen,smol,llama}-{nq,wq}.jsonl \
  --out rerun/fresh --sae rerun/llama-{nq,wq}-sae.jsonl
python audits.py nonlinear rerun/{qwen,smol,llama}-{nq,wq}.jsonl --out rerun/fresh/nonlinear.csv
python audits.py identical rerun/{qwen,smol,llama}-wq.jsonl --results rerun/fresh
python audits.py policy fresh rerun/fresh/predictions.csv.gz rerun/{qwen,smol,llama}-wq.jsonl \
  --out rerun/fresh/policies
```

Each model sees the same questions, and the normalized reference rule is fixed before fitting. The exported detector requires the same feature definitions, prompts and checkpoint for a new deployment. You can score existing runner rows, including rows that have had reference fields removed.

```bash
python analyze.py predict rerun/fresh/qwen-detectors.json rerun/qwen-wq.jsonl \
  --method strong --label exact --out rerun/qwen-wq-error-probability.csv
```

## Independent PopQA confirmation

```bash
for m in smol qwen llama; do
  batch=16
  if [ "$m" = llama ]; then batch=8; fi
  python pop_confirmation.py score --cohort confirmation/pop-cohort.jsonl.gz --model "$m" --batch "$batch" \
    --out "rerun/pop-$m.jsonl"
done
python pop_confirmation.py evaluate rerun/pop-{smol,qwen,llama}.jsonl --raw rerun --frozen rerun/fresh --out rerun/popqa
```

The cohort manifest has the public source revision, original object IDs and aliases. See the [sampling protocol](pop-confirmation-protocol.md) and [frozen analysis](popqa-confirmation.md).

## Verify a closed-book answer against passages

```bash
for m in qwen llama; do
  batch=12
  if [ "$m" = llama ]; then batch=8; fi
  for d in sciq_train sciq_test squad_val; do
    python evidence_qa.py generate --model "$m" --dataset "$d" --n 512 --batch "$batch" \
      --out "rerun/evidence-$m-$d.jsonl"
  done
  python retrieval_eval.py score --inputs "rerun/evidence-$m-squad_val.jsonl" \
    --requests retrieval/squad_val.requests.jsonl --out "rerun/$m-squad-top1.jsonl" --batch "$batch"
done
python evidence_analyze.py passages rerun/evidence-*.jsonl --out rerun/evidence
python audits.py policy evidence rerun/evidence/predictions.csv.gz \
  rerun/evidence-{qwen,llama}-{sciq_test,squad_val}.jsonl --out rerun/evidence/policies
python retrieval_eval.py analyze --inputs rerun/evidence-*.jsonl --extras rerun/*-squad-top1.jsonl \
  --index retrieval --out rerun/retrieved
python retrieval_eval.py budget rerun/retrieved/predictions.csv.gz \
  rerun/evidence-{qwen,llama}-{sciq_test,squad_val}.jsonl --out rerun/retrieved/budget.csv --figure rerun/retrieved/budget.png
python audits.py policy retrieved rerun/retrieved/predictions.csv.gz \
  rerun/evidence-{qwen,llama}-{sciq_test,squad_val}.jsonl --out rerun/retrieved/policies
```

The retrieval manifests and the 71 SQuAD requests already specify which paragraphs had to be newly scored. To rebuild the manifests from the source parquets, use `python retrieval_eval.py index --help`. Auditing retrieval itself requires the benchmark question–paragraph correspondence. Ranking passages for a new query needs only the query and passage texts. [Retrieval protocol](retrieval-protocol.md)

## Score a new question without a reference answer

Use the SciQ-trained weights produced by the retrieval analysis and an NVIDIA GPU. The CLI generates the answer without seeing the passage and checks the exact same text twice. The JSON output reports its estimated reference-mismatch probabilities before and after verification. Supply an existing retrieval result with `--passage`, or pass `--corpus my-paragraphs.json` in its place to select the best passage from a JSON array using the study's TF-IDF search.

```bash
python evidence_qa.py check --model qwen --question "Which planet is called the Red Planet?" \
  --passage "Mars is called the Red Planet because of its reddish surface."
```

## Reuse the original sampled answers

```bash
archive=../termination/experiments/generated-errors/outputs
python analyze.py archive "$archive/qwen-generated768.json" "$archive/smol-generated768.json" --out rerun/archive
python semantic_agreement.py prepare "$archive/qwen-generated768.json" "$archive/smol-generated768.json" \
  --out rerun/semantic-input.jsonl.gz
python semantic_agreement.py score rerun/semantic-input.jsonl.gz --out rerun/nli.jsonl.gz --batch 64
python semantic_agreement.py evaluate "$archive/qwen-generated768.json" "$archive/smol-generated768.json" \
  --nli rerun/nli.jsonl.gz --out rerun/semantic
```

For the retrospective binary decision study, use the command in its [report](evidence/README.md). For the blinded reference audit, use its [draw script](audits.py) and keep the model and detector hidden until judgments have been recorded.
