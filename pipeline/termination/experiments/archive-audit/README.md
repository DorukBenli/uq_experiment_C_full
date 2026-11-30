# What changes when Experiment C is scored with strict alias matching?

The meaning of “correct” changes the apparent value of answer length. On the original SciQ evaluation split, 861 of 1,000 answers passed the archived label called `em`. Only 488 exactly matched a normalized reference. Among the 360 answers with six or more tokens, 286 passed the archived rule, three matched strictly, and mean AlignScore was 0.055. A short answer can earn high marks for matching the requested format. An explanatory answer can contain the right answer and still fail exact match. Neither rule establishes factuality on its own.

## Recovered data and scoring

This audit analyzes existing Llama-3.1-8B base generations locally on CPU. The public folder linked in the original replication pipeline supplied 33 answer shards, AlignScore labels and split membership for 16,504 unique prompts. The three evaluation targets contain 4,890 unique prompts. Source file URLs and byte counts are in [sources.csv](sources.csv), and their SHA-256 hashes are in [checks.json](checks.json). Stored results for the separate NQ-Open, PopQA and WebQuestions replication permit aggregate comparisons only. [Original Drive archive](https://drive.google.com/drive/folders/1VDkwDVwJGmTXXE5iT2cVO9Rk_ZlBPSqu)

The historical `em` scorer returns one for normalized equality, a whole-boundary alias contained anywhere in the answer, or best token F1 of at least 0.5. Exact match here requires equality to one entire nonempty alias after lowercasing, deleting ASCII punctuation, removing English articles and collapsing whitespace. The containment column isolates the first two historical criteria. The residual difference between containment and overlap comes from token F1.

| Unique evaluation target | Prompts | Strict alias match | Alias contained | Historical overlap | Historical positives failing strict match |
|---|---:|---:|---:|---:|---:|
| SciQ | 1,000 | 488 | 839 | 861 | 373 |
| TriviaQA | 1,890 | 1,278 | 1,304 | 1,410 | 132 |
| CoQA (`qa`) | 2,000 | 1,058 | 1,335 | 1,545 | 487 |

Across these targets 992 of 4,890 answers changed labels. This quantifies benchmark sensitivity. It does not estimate a model's factual error rate. All numerator and denominator counts are in [label-audit.csv](label-audit.csv), with length strata in [label-by-length.csv](label-by-length.csv).

## Row order, ties and repeated prompts

We rebuilt all 60 published combinations of three targets, five settings, two historical labels and two surface baselines. Stable-sort prediction-rejection ratios (PRRs) agreed with the archived three-decimal table within 0.00049. Then we independently refit on strict labels, optionally deduplicated both train and evaluation IDs, and replaced qualities within each tied prediction group by their mean before computing prefix qualities. By linearity this gives exact expected PRR under uniformly random within-group ordering. The original point estimates used the input order to break ties. Across its two labels, switching only the tie rule changed length PRR by at most 0.019 and format PRR by at most 0.008 on these three targets.

| Leave-one-out target | Length PRR, strict | Length PRR, overlap | Length PRR, AlignScore | Format PRR, strict | Format PRR, overlap | Format PRR, AlignScore |
|---|---:|---:|---:|---:|---:|---:|
| SciQ | 0.706 | 0.167 | 0.780 | 0.753 | 0.404 | 0.807 |
| TriviaQA | 0.090 | 0.044 | 0.144 | 0.171 | 0.053 | 0.171 |
| QA | 0.467 | 0.076 | 0.456 | 0.116 | −0.103 | 0.189 |

These values average ties and deduplicate both partitions. The five shift settings reuse each target’s evaluation sequence. TriviaQA repeats 110 entries among 2,000 rows. Every train/eval pair has disjoint prompt IDs, but the SciQ and TriviaQA leave-one-out training pools share 1,405 of their 1,800 prompts. Counts across shifts therefore describe performance profiles on reused questions. Row bootstraps on duplicate target examples can understate uncertainty. The per-setting refits, number of distinguishable training labels and fraction of evaluation predictions in a tie are in [row-level-prr.csv](row-level-prr.csv). A training partition with a constant strict label yields a constant predictor and tie-averaged PRR zero.

## Does the archived comparison with another probe isolate an SAE advantage?

For the three original targets under the one-dataset/same-task shift, the unweighted mean layer-24 AlignScore PRR was **0.417 for format alone, 0.330 for format plus SAE, and 0.051 for format plus SAPLMA**. The SAE stack exceeded the probe stack while underperforming format alone. Under the different-task shift the corresponding means were 0.467, 0.502 and 0.051. Both historical stacks learn the combination on in-sample first-stage predictions. A flexible first-stage probe can receive too much weight if its training predictions are unusually accurate. Out-of-fold stacking on a shared fitting set would test this explanation. The archive cannot identify it as the cause. [All shift summaries](shift-summary.csv)

On the external validation sets the layer-24 TriviaQA-trained SAE stack increased average AlignScore PRR by 0.066 over format. The archived paired interval excluded zero on NQ-Open and WebQuestions. With the SciQ training pool, layer 16 also showed positive intervals on two of three sets for AlignScore, and on all three for overlap. “Specific to layer 24” depends on the label, pool and comparator. All summaries exclude the pooled row to avoid reusing the same observations twice. Paired intervals come from the archive, and no interval is asserted for a difference between training pools or layers. The archived external analysis lacks format plus SAPLMA. [External per-dataset results](external-datasets.csv) · [Macro averages](external-summary.csv)

## What the archived activations represent

The archive encodes the mean residual over answer tokens with a nonlinear SAE. That differs from averaging a feature's token-level activation. Both generation scripts explicitly include at least one generated token in the mean even when an immediate EOS yields empty answer text. Four SciQ evaluation answers were empty. Both scripts also strip initial newlines while searching for a stopping token, so decoding and the residual mean need an explicit empty-answer convention. These observations motivate testing a direction at the final answer token and comparing held-fixed prefixes across intervention conditions. Without per-position states for the original answers, this audit cannot attribute their PRR to a particular token.

## Ranking quality when the model generated the same answer

We recovered all original layer-24 answer means and recomputed the ten features selected in each target’s leave-one-out *training* pool using the archived AlignScore ranking. We kept those signs and training standardizers fixed for every downstream label. We also evaluated the signed sum of 22805 and 310 alone and the sum of the remaining eight features. We reimplemented only the selected columns of the checkpoint’s JumpReLU encoder on CPU in bfloat16. The largest absolute difference from the 30 archived training correlations was 0.0037. The largest absolute deviation from the three original test-set PRRs was 0.0025. Raw layer means and weights were kept in temporary storage. [Encoder checks](encoder-checks.csv) · [PRR checks](sae-prr-checks.csv) · [Checkpoint and original SAE Lens conversion](https://github.com/decoderesearch/SAELens/blob/main/sae_lens/loading/pretrained_sae_loaders.py)

The analysis pairs distinct, deduplicated questions within a single evaluation target. Each pair has identical values for all ten archive format features, or, in a stricter analysis, byte-for-byte identical generated answer strings. For every pair with different evaluation labels, concordance is one when the higher-scoring example has higher quality, one half for a score tie, and zero otherwise. Equal-quality pairs provide no ordering information. A scoring rule that uses only the matching variables ties on every eligible pair and has concordance 0.5. The result estimates a conditional ordering probability. It cannot be read as model accuracy or as performance on all QA examples.

| Leave-one-out target | Matched on all ten format features, AlignScore | Identical answer, AlignScore | Identical answer, strict alias match |
|---|---:|---:|---:|
| TriviaQA | 0.542 [0.518, 0.566] | 0.627 [0.486, 0.759] | 0.713 [0.550, 0.861] |
| CoQA | 0.587 [0.552, 0.626] | 0.620 [0.568, 0.671] | 0.588 [0.513, 0.662] |
| SciQ | 0.490 [0.433, 0.547] | 0.654 [0.286, 0.950] | 0.611 [0.172, 1.000] |

Intervals resample whole prompts on TriviaQA and SciQ. CoQA uses 2,000 whole-story bootstrap samples across 486 source stories because one story can have multiple turns. The identical-output CoQA AlignScore comparison has 12,565 comparable pairs involving 455 questions from 277 stories. The strict-label comparison has 5,720 pairs from 414 questions in 265 stories. Treating those pairs as independent observations would give spurious precision. TriviaQA’s strict-label identical-output comparison rests on 108 pairs across 163 questions. The SciQ strict-label comparison has only 18 pairs. These are exploratory analyses of previously inspected datasets. [All prompt-level results](matched-concordance.csv) · [CoQA story-level results](coqa-story-bootstrap.csv)

**Binary answers dominate CoQA.** The exact strings `yes`, `No` and `Yes` account for 5,342, 4,274 and 2,836 unequal-AlignScore pairs respectively. Across all case variants, 12,454 of 12,565 pairs are yes/no. The top-ten score reaches 0.621 [0.571, 0.671] within binary answers. Excluding every yes/no spelling leaves 111 pairs and 0.532 [0.368, 0.712]. The nonbinary strict-label estimate is 0.646 [0.350, 0.871] across 48 pairs. Under equal weighting of nonbinary strings, the AlignScore and strict-label estimates are 0.637 [0.498, 0.768] across 39 strings and 0.710 [0.535, 0.872] across 24 strings. The latter intervals resample whole observed string strata and answer a different question. Many strata contain very few prompts. [Every answer string](by-answer-string.csv) · [Equal-string estimates](equal-string-concordance.csv)

**The two targeted features retain some signal.** On identical CoQA outputs, their two-feature score reaches 0.601 [0.551, 0.650] for AlignScore and 0.602 [0.521, 0.686] for strict match. The eight remaining features give 0.608 [0.555, 0.662] and 0.572 [0.495, 0.647]. Both targets have positive signs. On the CoQA training pool the two-target score is the sum of the two standardized activations, with coefficients +0.3768 for 22805 and +0.5810 for 310 on raw unit activations, plus a fixed offset. On the TriviaQA training pool the corresponding slopes are +0.3724 and +0.5227. Re-ranking on strict test labels would leak information, so strict and overlap results use the identical AlignScore-trained readout. These component summaries measure association and cannot assign a unique contribution to either feature. [Full coefficients](sae-coefficients.csv) · [Portable TriviaQA-pool calibration](trivia-calibration.json)

The results support further study of repeated binary answers in conversational QA. Question type, passage content, preceding turns and answer-position dynamics can all influence the same output string's residual state. A model trained on a particular score target can capture those patterns without representing epistemic uncertainty. Independent fresh binary QA, identical candidate strings, competing token-logit baselines and a causal content endpoint would narrow the interpretation.

**Comparison with a dense hidden-state probe.** We fitted the archive's ridge regression on the same 4,096 residual dimensions and AlignScore fitting rows, with train-set standardization and fixed penalty 100. Its original aggregate PRRs reproduced within 0.00002. On identical CoQA answers its concordance was 0.543 [0.489, 0.597] under AlignScore and 0.619 [0.531, 0.708] under strict match. The paired top-ten minus ridge differences were +0.077 [−0.010, +0.162] and −0.031 [−0.154, +0.096] respectively. On strict CoQA labels the paired two-target minus other-eight difference was +0.031 [−0.068, +0.131]. These story-level intervals leave the relative ranking of the methods unresolved. [Paired results](coqa-story-bootstrap.csv)

For the separate BoolQ transfer study, we regenerated and hashed all original study prompts from ProbeDrift. All 30 ordered train/eval membership lists matched the archive. Searching for the full contiguous normalized token sequence of every BoolQ validation question anywhere in these 16,504 prompts yielded zero overlaps, including all 1,800 prompts used to fit the TriviaQA calibration. This check covers literal question reuse after normalization. It cannot rule out paraphrases or model pretraining exposure. [Overlap audit](boolq-overlap.json) · [Pinned ProbeDrift source](https://github.com/joestacey/ProbeDrift/tree/559cdd64cf7f0d15bf250ff8cdc38b9a9e24c975)

## Reproduction

Run `audit.py` with paths to the original `llama_run` folder and the base tokenizer JSON, or provide flat shards named as in the manifest. The run used Python 3.12 and tokenizers 0.21.4. Other dependencies are NumPy, pandas and scikit-learn. Pin the tokenizer to revision `e9a141a2091ea561b96483212645a2a05e6f99fc`. [Tokenizer](https://huggingface.co/unsloth/Meta-Llama-3.1-8B/blob/e9a141a2091ea561b96483212645a2a05e6f99fc/tokenizer.json)

```sh
python audit.py labels --llama-run /path/to/llama_run --tokenizer-json /path/to/tokenizer.json
```

For matched comparisons, the layer means must sit next to each original `rows.jsonl` shard, or be flat files using [the recorded names](state-sources.csv). This run used the pinned v2-format ProbeDrift release noted above, torch, safetensors, the official LlamaScope configuration and its layer-24 checkpoint. Tensor and checkpoint hashes are saved in [state-hashes.json](state-hashes.json). [Public checkpoint](https://huggingface.co/OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x/tree/8dbc1d85edfced43081c03c38b05514dbab1368b/Llama3_1-8B-Base-L24R-8x)

```sh
python audit.py within-format --llama-run /path/to/llama_run --tokenizer-json /path/to/tokenizer.json --checkpoint /path/to/final.safetensors --config /path/to/hyperparams.json --probedrift /path/to/ProbeDrift
python audit.py overlap --llama-run /path/to/llama_run --boolq /path/to/boolq-validation.parquet --probedrift /path/to/ProbeDrift
```
