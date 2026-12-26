# Grouped probe fits for Chapter 5

[Implementation](analysis/probes.py) · [Synthetic tests](tests/test_probes.py) · [Chapter 5 comparison](../chapter-5-research-plan.md#2--complete-the-e3-comparison)

Each call fits one reader on development rows supplied by the caller. Keep the row order, family IDs and assigned folds fixed across methods and sampling seeds. Save the reader revision, layer, prompt and sampling settings alongside the fit. The primary representation is the last pre-generation token after **block 16** in one-based numbering. For the sensitivity analysis run separate fits at blocks 8, 24 and 32, replacing 32 by the final block when necessary. Keep the primary layer fixed throughout.

## Targets and comparison sets

| Fit | Input features | Training labels |
| --- | --- | --- |
| E3 | Hidden state before the direct answer | One when clarified accuracy exceeds direct accuracy |
| Difference | Same hidden state | One for differing gold answers |
| Ambiguity | Hidden states on ambiguous and single-intent versions | One for ambiguous prompts |
| Semantic entropy probe (SEP) | Same hidden state | A training-fold cutoff applied to direct semantic entropy |
| Supervised comparisons | Pre-reply outputs available to each method | The same clarification benefit label as E3 |

Use ambiguous rows for the primary benefit comparison. Keep the pilot convention assigning zero benefit to single-intent rows as a separate analysis. The ambiguity fit needs both prompt types and its own aligned family and fold arrays. Single-intent versions of a family belong to the same fold as its ambiguous versions. A restricted support analysis cannot be used to refit a classifier after finding its errors.

Separate the reader, prompt protocol, access to candidate interpretations, model layer and sampling seed before fitting. Keep goals, answer keys, actual replies, correctness flags and post-reply activations outside feature tables. The module validates dimensions, IDs and family isolation. The caller must verify the meaning and origin of feature columns. Include `row_ids` so stack alignment checks can detect reordered variants within a family.

## Reference usage

The input arrays below refer to one fixed development view in manifest order. The three tier matrices contain raw features produced without fitting on these rows. `se`, `mi` and `pask` are one-dimensional arrays for matched access and sampling settings.

```python
from probes import baseline_sets, fit_baselines, fit_cv, stack_cv, restore

layout = dict(groups=family_ids, folds=fold_ids, row_ids=case_ids)
hidden = fit_cv(block16, helps, **layout, stackable=True)
difference = fit_cv(block16, gold_different, **layout)
sep = fit_cv(block16, se, **layout, kind="sep", stackable=True)
sep_checks = sep.evaluate(benefit=helps)

raw = baseline_sets(tier1, tier2, tier4, se, mi, pask)
baseline = fit_baselines(raw, helps, **layout, stackable=["tiers_124"])
joint = stack_cv({"outputs": baseline["tiers_124"], "hidden": hidden}, helps)

scores_for_development = joint.oof
frozen = restore(joint.model.to_dict())
scores_for_transfer = frozen.predict({"outputs": new_tiers_124, "hidden": new_block16})
```

`baseline_sets` returns Tier 1, 2 and 4 individually, their concatenation `tiers_124`, and `se_mi_pask`. Supply additional named matrices to `fit_baselines` for comparisons with other combinations of raw scores. A learned feature such as SEP requires cross-fitting. To include it in a combination, put its stackable result alongside the other bases in `stack_cv`. Keep separate comparisons for different information access. No evaluation label enters the feature matrices.

`Result.oof` stores probabilities, `oof_margin` stores logits and `labels` stores each held-out evaluation target. Use `result.model.predict(X)` on independent inputs. The output is one positive-class probability per row. `decision_function` returns the raw margin. A single feature matrix must have shape `[n_rows, n_features]`. A one-dimensional feature input is treated as a single column. To score a single hidden vector pass a matrix of shape `[1, hidden_width]`. For stacked predictions supply exactly the named input matrices used to fit each base. Serialize models and diagnostics with `model.to_dict()` and `result.diagnostics`. Keep the feature names, order, layer, reader and manifest digest with the serialized model. The module neither writes files nor accesses the network.

## Grouped fitting and selection

1. Use the five immutable outer folds. Each family must belong to exactly one. For each outer fold, the other four bins serve as grouped inner folds. A training partition contains every row outside the excluded bins. All supervised fitting and scaling take place inside it.
2. Center the training matrix by its column means. Hidden states use one scale equal to the root mean squared Euclidean norm of the centered vectors. Raw output columns and stack margins use per-column population standard deviations. Constant columns receive unit scale. Apply the training transformation unchanged to the excluded rows.
3. Fit L2 logistic regression with an intercept, scikit-learn LBFGS, tolerance `1e-6` and 500 iterations. Warm-start across ascending `C = 0.1, 1, 10` within one training partition only. No subsampling or random split occurs. Convergence warnings stop the run. Minimize pooled inner validation log loss, with one vote per row and the smaller C winning ties within `1e-12`. Families can contribute unequal numbers of rows. Report uncertainty by resampling families in the separate evaluation code.
4. Apply the selected model only to the omitted outer bin to form the development predictions. Select C independently for the final transfer fit using all five single-bin validation losses. Refit that C on all development rows. Never evaluate this full refit on the same development outcomes as evidence for generalization.

**Thin support.** If fewer than two training bins remain, either class occurs in fewer than two training families, or any inner training fold has only one class, use the candidate closest to one on the log scale. If a training partition itself has one class, use zero coefficients and the finite intercept corresponding to `(positives + 0.5) / (rows + 1)`. Record the fallback, support, inner losses and chosen C in the diagnostics. A single-class evaluation reports undefined AUROC as `None`. Two-fold standalone and three-fold stackable fits are available for reduced fixtures. The study uses five.

## SEP label construction

The caller supplies one scalar entropy per row from ten sampled direct answers at temperature 1, with a fixed semantic clustering procedure. Sample counts and clustering belong to the generation audit. For every training partition, sort the entropies and consider every gap between distinct levels. Choose the gap minimizing total within-class squared error using the equivalent maximum between-class sum of squares. Keep equal entropies together. In a numerical tie within relative tolerance `1e-12`, prefer the lowest gap. Use its midpoint and label a row high when entropy strictly exceeds the cutoff. For a constant training entropy the cutoff is that value, so the training labels are all zero and the one-class safeguard applies.

Inner validation and outer evaluation use cutoffs from their respective training rows. Transfer uses the all-development cutoff via `sep.model.target(new_entropy)`. `sep.evaluate(benefit=helps)` first compares predictions against the held-out entropy classes, then separately against benefit. Only entropy labels enter SEP fitting and C selection. Log loss against benefit is a diagnostic of the unmodified SEP probabilities, whose original target is high entropy. Report the raw entropy comparison separately.

## Why stacked inputs require extra fits

For outer fold A, a meta-training row in B needs a base margin from a fit excluding **both A and B**. Its base C is selected by validating on each remaining bin C while training on rows outside A, B and C. Thus the row's own family and the outer evaluation family have no influence on that margin, including scaling, regularization and SEP thresholding. A globally computed OOF column used as raw data in another ordinary cross-validation pass would allow A labels to affect B features.

The stack is a standardized logistic fit with prespecified `C=1`. It learns from these doubly held-out margins. Rows in A use base models fitted without A. For transfer, the final stack learns on the ordinary development OOF margins and consumes the full-development base models. The stack compares linear combinations of fitted margins. It does not estimate unconstrained interactions between every output feature and every activation coordinate.

The implementation caches paths by the set of excluded folds. With five bins and three C values, a standalone fit needs 15 paths plus one refit, at most 46 solves. Stackable bases add 10 paths and reach at most 76 solves. Multiple stacks can reuse these base results. Only margins, training summaries and selected models persist after the call. Set `stackable=True` only for bases you intend to combine.

A local Windows CPU check used a synthetic 6,000 × 4,096 float32 matrix, 500 groups of 12 rows, five folds and one BLAS thread. One stackable fit with the default grid completed in 24.1 seconds with a 524 MiB peak process working set. All held-out probabilities were finite. Timing depends on the CPU, numerical libraries and feature distribution.

## Historical controls and checks

Use `fit_historical(X, y, "original_mid")` for the original 48 balanced-label examples and `"retrained_mid"` for the 192 examples used by the archived ClariQ control. These fits preserve the old float64 centering, single RMS scale, fixed `C=10` and scikit-learn defaults with 500 iterations. Compare margins for the historical analyses. Their middle blocks are 16 for Llama and 14 for Qwen. See [replay inputs](replay-source.md) for exact calibration prompts and the separate synthetic reference rows.

Run `python -B -m unittest discover -s research/chapter-5/tests -p test_probes.py`. The synthetic fixtures perturb held-out features, labels and entropies, verify the nested stack inputs against independently restricted fits, compare the two historical variants with direct scikit-learn calculations and check serialization. They verify the implementation. Reader-level performance, calibration and transfer require actual frozen-model runs.
