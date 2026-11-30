# Question-only sufficiency on the alternate-support audit

The 48 replacement-excerpt readings and rationales were recorded before this analysis or seeing the new model scores. For each reviewed question, match its removed passage hash to the original new GPU record. Use the raw question-only Yes-minus-No next-token logit as the predicted sufficiency score. The three-way answer-aware outputs refer to a generated answer, while the reviewed target concerns the official answer. The two tasks have different objects.

The primary descriptive comparison is restricted to the 24 replacements with a literal official alias, where lexical match cannot rank cases. Direct support is positive. Partial and insufficient judgments are negative. Report within-split AUROCs and the mean of the two split AUROCs for each checkpoint. Repeat while counting partial support as positive. Also show the pooled 48-item AUROC, observed contingency counts for the fixed threshold logit > 0, and the same split-wise and pooled ranking for top-passage TF–IDF cosine. Full-sample comparisons reflect deliberate enrichment for alias-containing passages.

All comparisons are descriptive, with no target fitting or cutoff search. The same reader assigned every characterisation. Distinct questions may still refer to the same source article. No interval or nominal significance claim is planned for this small audit.
