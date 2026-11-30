# PopQA confirmation of the generated-answer findings

**The selected SmolLM detector improved Brier score on a second benchmark, but its improvement in error ranking remained uncertain.** The frozen detector's AUROC changed from .90176 to .90420, a paired gain of +.00244 [−.00184, .00697]. Brier changed from .07222 to .07034, a paired change of −.00188 [−.00366, −.00017]. The prespecified rule required favorable intervals on both outcomes. The SmolLM claim therefore did not confirm. [Confirmation protocol](popqa-confirmation.md) · [Complete estimates](outputs/popqa/metrics.csv)

**Llama's raw tokenization result did confirm in direction and statistical separation.** On 768 freely generated answers, including 181 strict matches, the bare bar-token score gave correctness AUROC .45310 and the printed bar-and-newline event gave .57643. Their paired difference was +.12334 [.03275, .21146]. Under whole-alias containment, 182 responses matched; AUROC went from .44968 to .57974, a paired gain of +.13006 [.04013, .21733]. All 768 Llama responses had both raw scores. The corresponding WebQuestions differences had been +.2084 [.1369, .2804] and +.1996 [.1359, .2646]. The held-out experiment reproduces the sensitivity of raw confidence measurement to what the tokenizer can emit. [Raw results](outputs/popqa/raw.csv) · [WebQuestions comparison](fresh-results.md)

## Frozen-detector performance

Each checkpoint evaluated the same 768 PopQA questions across 16 relations and 765 distinct subject IDs. The selection excluded previously used questions, and the evaluator found zero exact normalized question overlaps with the NQ source or earlier WebQuestions test cohort. The linear estimators used NQ coefficients, medians and standardization parameters saved before PopQA scoring. The boosted estimators used their original source data and fixed hyperparameters, reproducing their archived WebQuestions Brier scores. For each checkpoint, intervals used the same 2,000 paired resamples of the 384 target question-swap blocks. Intervals condition on the source model, relation mix and this dataset. [Cohort and hashes](outputs/popqa/overlap.csv) · [Predictions](outputs/popqa/predictions.csv.gz)

| Checkpoint | Exact matches | Linear strong → augmented AUROC | Paired ΔAUROC, 95% CI | Paired ΔBrier, 95% CI | Errors in most confident 384, strong → augmented |
|---|---:|---:|---:|---:|---:|
| SmolLM, primary | 93/768 | .90176 → .90420 | +.00244 [−.00184, .00697] | −.00188 [−.00366, −.00017] | 295 → 296 |
| Qwen | 83/768 | .92266 → .92683 | +.00417 [.00039, .00837] | −.00133 [−.00281, .00013] | 303 → 303 |
| Llama | 181/768 | .89316 → .89506 | +.00189 [−.00054, .00467] | −.00172 [−.00296, −.00039] | 214 → 214 |

The nonlinear augmented-minus-strong Brier differences were −.00222 [−.00566, .00127] for SmolLM, −.00114 [−.00324, .00103] for Qwen and +.00065 [−.00193, .00342] for Llama. With whole-alias containment, the linear SmolLM difference was −.00166 [−.00362, .00000] AUROC and +.00022 [−.00058, .00104] Brier.

The replicated Llama effect distinguishes two uses of uncertainty scores. Scoring the printed event materially changes discrimination when the ending probability itself is the entire score. Once a detector has question-specific answer likelihood, generation features and self-verification, that same boundary information adds little to its ranking on this cohort. More diverse tokenizers and answer formats, human judgments of factuality, and deployment thresholds fixed before evaluation would establish the scope and practical importance of this result.

## Reproduction

Run from the error-detection directory with the three JSONL inputs and the original frozen artifacts.

```shell
python pop_confirmation.py evaluate outputs/pop-smol.jsonl outputs/pop-qwen.jsonl outputs/pop-llama.jsonl --raw outputs --frozen outputs/fresh --out outputs/popqa
```
