# History-shared primary contrasts

Retrospective rigor check for R2-005; this does not change the review verdict. `analysis/history_check.py RAW_DIR RECORDS_PATH STUDY_DIR` exclusively creates `STUDY_DIR/main/history-check.json`. It recalculates scores and binary outcomes from each model's saved raw records, checks them against the aligned CSV, averages scores within the 427 exact visible histories in the 450-episode/51-topic cohort, recomputes fractional half-budget topic allocations, and asserts identical weights for every member of every history. It uses the original 10,000 paired whole-topic bootstrap draws and simultaneous .05/3 intervals for MU, MR and L. Every shared B, H and B_H U/U accuracy matches the previously saved `history_sensitivity` to 1e−9 percentage points.

Here MU and MR are B-minus-H allocation margins with T_U and D_U or D_R, respectively; L = MR−MU. Values are percentage points and brackets are the simultaneous percentile bounds. No reader meets the locked reversal criterion.

| Reader | MU | MR | L |
|---|---:|---:|---:|
| Qwen3 0.6B | −2.38 [−4.03, −0.87] | −2.44 [−4.11, −0.83] | −0.06 [−0.52, 0.45] |
| Qwen3 1.7B | −0.94 [−2.46, 0.61] | −1.14 [−3.09, 0.98] | −0.19 [−1.27, 1.10] |
| Qwen3 4B | −1.39 [−3.24, 0.38] | −2.34 [−4.45, −0.32] | −0.95 [−2.49, 0.30] |
| Qwen3 8B | −1.69 [−3.40, −0.09] | −1.91 [−3.64, −0.24] | −0.22 [−0.87, 0.00] |
| Qwen2.5 7B | −1.59 [−3.53, 0.14] | −2.18 [−4.03, −0.55] | −0.59 [−2.06, 0.00] |
| Llama 3.1 8B | −2.31 [−4.65, −0.20] | −3.84 [−6.11, −1.88] | −1.53 [−2.92, −0.44] |

For shared B-then-H versus shared H, 0.6B, 4B and 2.5B have identical weights and all three contrasts are exactly zero. For 1.7B, MU = MR = +0.15 [−0.24, 0.64] and L = 0; for 8B, MU = MR = −0.18 [−0.74, 0.00] and L = 0; for Llama, MU +0.18 [0.00, 0.74], MR −0.06 [−0.25, 0.00], and L −0.25 [−0.98, 0.00]. None meets the strict simultaneous reversal criterion.

The script reports both averaging the existing exact-lexicographic `B_H` dense-rank scores within history (the original sensitivity definition), and constructing a fresh exact lexicographic rank from history-shared B and H. Their contrast results are identical in these data; they are retained as separate definitions. Source files and CSV hashes are included. The check remains conditional on the existing cohort, fixed model outputs, scripted question/reply replay and exact assigned-facet match; it does not establish transport to new topics or causal effects.
