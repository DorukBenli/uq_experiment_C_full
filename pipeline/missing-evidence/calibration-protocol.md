# Answer confidence when the source paragraph is unavailable

Protocol written before fitting the paired-availability models or examining their held-out predictions. The intact-library cohorts and their earlier results were known.

## Population and intervention

Use the frozen 512 SciQ training, 512 SciQ test, and 512 SQuAD v1 validation questions for both Qwen2.5-1.5B and Meta-Llama-3.1-8B base. For each original closed-book answer, rank the original 512 passages twice with the same question-only TF-IDF index. The intact run permits every passage. The removed run filters out all copies of that question's designated support hash before selecting its highest remaining passage. Keep the IDF fixed across these paired views. This is a per-query filter and each question has its own unavailable item. Other documents may answer the question, including paragraphs from the same article. Report the frequency of identical returned passages and of any known reference string in the selected paragraph.

## Frozen comparisons

For each checkpoint and target label, fit source-only logistic models using 512 distinct SciQ training questions. Predict benchmark correctness of the identical text before and after removing the source. Reuse the archived token-generation features, fixed-answer likelihood, and counterbalanced true/false verification with and without retrieved evidence. The retrieval-strength variables are top cosine and the margin to the runner-up. The archived heads already provide closed-book, intact-evidence, and intact-evidence-plus-strength predictions. Check that the new intact implementation reproduces the saved probabilities.

1. **Closed** uses only the generation and no-passage replay.
2. **Intact** uses closed and retrieved-passage features, including answer/passage overlap. **Intact + strength** also uses the two retrieval-strength values. Fit both on the intact source library.
3. **Mixed** and **Mixed + strength** use the identical feature sets. Train each on both library states of the same source questions with half weight per state and question. For the primary comparison match the L2 regularization strength measured per distinct training question. Fit scalers and medians to the source only.
4. **Fixed average** takes the arithmetic mean of the predictions of Closed and Intact + strength. It uses no additional training.
5. **Mixed + interactions** adds the products of the top cosine with the evidence-minus-closed mean answer log likelihood, the evidence-minus-closed verification log odds, and the lexical containment and overlap scores. All distinctions among these variants are secondary. The model receives no flag revealing the unobserved intervention.

The primary estimand is the exact-label Brier difference for **Mixed + strength minus Intact + strength** at 100% source removal, for each checkpoint and both destination datasets. Report the corresponding price or gain in the intact condition, and all conditions regardless of sign. Call the adaptation a replicated improvement at 100% only if all four paired 95% upper bounds are negative. Calling it a safe drop-in replacement additionally requires that each intact upper bound be below a prespecified Brier noninferiority margin of 0.01. Use containment under the original rule as a sensitivity check. Compare all methods with Closed. A negative Brier difference favors the first method.

## Operating conditions and inference

Evaluate dropout frequencies of 0%, 25%, 50%, 75% and 100%. Treat withdrawal as independently assigned to a query with probability d. For Brier, integrate the two observed per-question losses exactly rather than draw random masks. AUROC is the probability that a correct answer outranks an incorrect answer, counting half for ties. Its expectation is the weighted sum of the four intact/removed positive-negative pairings, giving an exact mixture without random masks. These curves describe this intervention and the specified deletion mechanism, independent of correctness. Report the dropout frequency where a pair of Brier curves crosses, when interior. A single prevalence threshold cannot be assumed across datasets.

Use 2,000 paired nonparametric bootstrap draws. Cluster SQuAD by article title (each selected paragraph occurs once) and SciQ by paragraph. Hold trained coefficients fixed. Model, outcome, frequency, and method comparisons outside the primary rule are secondary. Per-condition confidence intervals are pointwise. Report conditional mean predicted correctness among correct and incorrect answers and row-level prediction changes, highlighting whether removal systematically shifts confidence even on unchanged predictions. Inspect secondary alternative-passage string coverage post hoc only.
