# Prospective test on 256 previously unused SciQ questions

The earlier Qwen runs suggested that the probability of a complete demonstrated answer ending, a vertical bar followed by a newline, adds information about whether a fixed answer agrees with its reference. We reserved an additional SciQ test panel to assess that observation, with a new source library and the same fitted detectors. The experiment selected Qwen after observing earlier results. Llama serves as a prespecified secondary checkpoint. [Confirmation protocol](protocol.md)

## Cohort and evidence library

I excluded all normalized questions and source-excerpt hashes in the prior generated-answer SciQ training and test cohorts. The project had also examined 256 SciQ questions in a forced-choice delimiter study. I excluded their questions and source hashes too. There were 270 distinct eligible source excerpts in the remaining SciQ test pool. A prespecified shuffle selected 256 with distinct normalized questions and excerpts. The set is independent at the question and designated-source level within this dataset. Model pretraining exposure is unknown.

The library contains the 256 new source paragraphs and 256 background excerpts deterministically sampled from the previous SciQ test panel. These are the same 512 documents for all questions. TF–IDF originally retrieved the designated source on 240/256 queries. Removing the designated source thus changed the winning passage for 240 queries. On 133 of 256 queries the new winner came from the 256 older background excerpts. This reuse makes the targets independent at question level and the library partly shared with the previous experiment. Contexts, hashes and original row IDs are preserved in the manifest. [Question and passage manifest](cohort.jsonl.gz) · [Pinned dataset, background IDs and selection checks](cohort.jsonl.meta.json)

## What each model measures

Each checkpoint first generates one greedy short answer to an ordinary question with no passage. With that answer held fixed, the program runs the earlier closed-book likelihood and True/False verifier and the same readouts with either selected passage. In a second prompt format, every demonstration ends in a bar and a newline. The scorer measures the likelihood of the answer text, the literal bar token, and the full bar–newline continuation under each retrieved passage and with the passage line omitted. Both valid tokenization paths contribute to the full delimiter. Model prompts receive no official answer aliases. The original grading function assigns exact and containment labels after scoring. The analysis evaluates only previously fitted SciQ training heads. [GPU code](holdout.py) · [Frozen-head evaluation](holdout.py)

The primary comparison is exact-label Brier loss at 50% random source withdrawal on Qwen. The two heads have the same retrieval features and the same bar-prompt answer-likelihood score. One also observes the complete delimiter. A separate comparison adds the no-passage delimiter and no-passage answer likelihood to both heads. This tests how much context-specific information remains after controlling for the model's tendency to stop after that answer regardless of evidence.

## Qwen confirmation outcome

**The prespecified primary criterion failed on the new questions.** With a 50% probability of withdrawal, the matched-control Brier score was .13589. Adding the complete delimiter reduced it to .13352, a difference of −.00236 with paired 95% interval [−.00687, +.00150]. Exact-label AUROC increased by .00702 [−.00040, +.01680]. The signed effect agreed with the discovery panels, but its interval allows a small cost as well as an improvement. Of the 256 answers, 130 matched exactly and 143 passed containment. Each of the 752 distinct bar replays (240 changed-passage pairs, 16 unchanged pairs and 256 no-passage replays) was scoreable. [Primary and secondary contrasts](results/contrasts.csv) · [Absolute scores](results/metrics.csv)

Against the stricter no-passage stopping control, the exact-label Brier difference was −.000439 [−.000966, −.000009] and the AUROC difference was +.00131 [−.00003, +.00338]. This secondary result is small. Its tiny upper-bound clearance and the lack of a clear primary improvement both matter for interpreting transfer. Under containment, the corresponding Brier differences were −.00364 [−.00889, +.00067] against matched content and −.000544 [−.001039, −.000093] against the no-passage control. All 0%, 50% and 100% Brier and AUROC comparisons are available in the paired table. Intervals condition on the fitted heads, fixed index and sampled questions.

An exploratory numerical sensitivity check used 100,000 paired bootstrap draws with a second seed. For the exact-label no-passage-control comparison the interval became [−.000963, +.000017]. A paired t interval was [−.000932, +.000055]. The apparent exclusion of zero in 2,000 draws is fragile. For containment the corresponding intervals remained below zero at [−.001047, −.000092] and [−.001025, −.000062]. The primary matched-content comparison still crossed zero. [Interval sensitivity](results/interval-sensitivity.csv)

## Secondary checkpoint and interpretation

Llama-3.1-8B matched 147/256 references exactly and 159 by containment. All 752 of its distinct bar replays succeeded. At 50% withdrawal, adding the ending score reduced exact-label Brier from .13865 to .13500 against matched content, for a difference of −.00365 [−.01271, +.00377]. Adding the context ending after the no-passage control changed Brier from .13699 to .13491, a difference of −.00208 [−.00666, +.00149]. Exact AUROC changed by +.01918 [+.00008, +.04332] and +.00571 [−.00235, +.01687], respectively. The corresponding containment Brier estimates were −.00475 [−.01493, +.00425] and −.00277 [−.00816, +.00147]. The 100,000-draw sensitivity intervals also included zero for both Llama Brier comparisons. [Results for both checkpoints](results/contrasts.csv) · [Per-question forecasts](results/predictions.csv.gz)

Both models showed small average Brier gains on the new panel. The uncertainty on matched-content comparisons allows a modest loss on either checkpoint. The 256 new questions therefore limit the claim the original experiment can support. A larger unseen panel with frozen coefficients and independent factual-equivalence judgments could distinguish a small reproducible effect from sampling variation. The narrow Qwen residual under containment remains a secondary observation.

## Reproduction

Use Bash from the folder containing this file with the adjacent `missing-evidence`, `error-detection` and `termination` sources in their recorded layout. The generator accepts the supplied compressed cohort as input, or `python holdout.py build SCIQ_TEST.parquet` rebuilds it from the pinned SciQ test parquet and prior cohort files. The decompressed JSONL hash is `e9b89d8118221b6e30f6ce1fcbfd5317b08aa713a6c9abdbefbc955df005c829`. The recorded scorer checks the distributed gzip's SHA-256 before generating.

```bash
mkdir -p rerun
python holdout.py score --model qwen --batch 16 --out rerun/qwen.jsonl.gz
python holdout.py score --model llama --batch 8 --out rerun/llama.jsonl.gz
python holdout.py evaluate --inputs rerun/qwen.jsonl.gz rerun/llama.jsonl.gz --out rerun/results
```

The analysis requires the previously fitted `../boundary-identity/heads.json` in the original layout. Its SHA-256 and both score file digests are written with each analysis output. Running `python holdout.py intervals` repeats the 100,000-draw check on `results/predictions.csv.gz`. [Immutable source-head digest](frozen-identity.json) · [Numerical sensitivity code](holdout.py)
