# Does resolving the year improve the answer?

Initial protocol, 24 December 2026. Frozen before viewing any new scored outcomes. The study extends the December 21 follow-up, especially §§4.5–5. It leaves that report, prior notebook cells, datasets and result archives unchanged. Base repository revision `2b48789bcd040143a2f79ba4ac36a19e3314a4b0`.

## Question and scope

Can an uncertainty score that values a change in the predicted decision allocate informative replies better than divergence between answer distributions? The follow-up's closed-book E3 pilot found benefits even for questions with identical reference answers across the two candidate years. Its prompting and loose answer match make the mechanism uncertain. We test a new, controlled open-book setting. It does not reproduce the 400-question pilot or establish the cause of its anomalies.

Aim for a defensible ACL or EMNLP Findings analysis. The contribution under consideration is an empirical test of which kinds of answer instability predict useful follow-up under a controlled intervention. Novelty remains open pending literature review. Existing local work in `research/reply-value/code/scores.py` already studies Bayes accuracy gain under a reply channel. The formulas below use standard decision theory. The specific target here is a reader's generated answer after disambiguation, with wording controls and reversed archive bindings. No claim of a new decision-theory identity, natural user behavior, unrestricted QA performance, or a solution to a table that already admits an exact parser.

## Data and units

Use `pipeline/pretoken-steering/reclarification/followup_situated/{situated,situated_counterfactual}.json` and its manifest as supplied. The two files' working-tree SHA-256 hashes are `826a6aec4c82449121e320690e6b0c7d5af3e834daad417885fc9814f7c82998` and `5b5719d9890dfcbfa082afa8bc1df731c5f91a95fb64861b428326f57ce2b3c9`. Verify bytes when transferring or record normalized equivalent digests. Credit Zhang and Choi's SituatedQA, revision `1ef854512fe0f692ca55f92ff2feedf3d7612eda`, CC BY-SA 4.0. The original repository describes exclusions, scripted turns, equal-gap year pairs, date shortcut and binding swaps. Counterfactual answers are artificial and are correct only within the displayed archive.

Local inventory checked before inference gives 63 unique questions, each with two pairs in each of two versions. The 252 states contain 63 in each version × reference-agreement combination. There are 35 train, 16 dev and 12 test source IDs. Pool them for this fixed, training-free protocol. This is a selected sample already used for other experiments, not a fresh benchmark test split. Existing model exposure is unknown. Use the same two candidate years as the original user turn. Extract the displayed archive from the messages, bearing in mind that the swap file retains the original `source_records` separately. Treat both intentions as equally likely. Derive the two distinct menu answers from the displayed strings, with no year-to-answer mapping revealed to the score beyond the input itself. Verify all mappings against metadata independently. Keep all states and versions of each source question together in every split or resample.

## Predecision forecasts

Evaluate frozen Llama-3.1-8B-Instruct first (`unsloth/Meta-Llama-3.1-8B-Instruct`, `a2856192dd7c25b842431f39c179a6c2c2f627d1`). Replicate on Qwen2.5-7B-Instruct (`Qwen/Qwen2.5-7B-Instruct`, `a09a35458c702b33eeacc393d103063234e8bc28`) as resources allow. Pin actual revisions and record any changes before execution. Score answer A/B probabilities with the two menu orders, canonicalize to the displayed vocabulary, then take the arithmetic mean. Record token IDs, chat template, prompts and per-order scores. For each state obtain distributions p0 for the ambiguous prompt, p1 and p2 for simulated resolutions to each candidate year. Simulations are possible because both years are in the prompt. This requires structured alternatives and does not extend automatically to unknown intents. Avoid consuming actual outcome text, correctness, or the reference mapping as predictors.

Let a0 maximize p0, m = (p1 + p2)/2, and M(p) denote its largest coordinate. For exact p0 ties average over maximizing actions. The primary score is

    S = [M(p1) + M(p2)] / 2 − m(a0).

This measures how much accuracy the branch forecasts predict could be lost by retaining the current choice. It is a proxy, as forecasts may be miscalibrated and free answers can fall outside the menu. It also responds when both branches agree with one another but disagree with the current choice. Decompose it into

    V = [M(p1) + M(p2)] / 2 − M(m)
    R = M(m) − m(a0)
    S = V + R.

V measures the value of knowing the year under coherent branch beliefs. R measures inconsistency of the current choice with the mixture. Zero V with positive R is a specific competing explanation for any success of S. A matched model can still make errors on both branches. Report V, R, their sum, and the frequency and realized gains of these cases. The primary comparator is answer–year mutual information under the same two model forecasts, JS = H(m) − [H(p1)+H(p2)]/2 in nats. This is a two-answer approximation, not full SEA or the sampled pilot estimator. Count six answer prompts per S, four per JS or V, two per current entropy. Compare the same menu access wherever possible.

Other prespecified controls are current entropy, total variation between p1 and p2, greedy branch disagreement, explicit order-balanced P(ask), random allocation, exact parser ranking by whether the two entries differ, and an unattainable oracle ranked by realized gain. Also report direct-answer baselines. Prioritize these over additional generation. Any supervised extension is exploratory and requires grouped out-of-fold predictions, preprocessing fit only inside training folds, and the same labels and splits for all learned competitors. No hyperparameter search on full outcomes.

## Intervention and measurement

Collect separate free greedy outputs using a fixed answer-only instruction to give a single best answer from the archive. No A/B menu in this outcome task. Keep the prior dialogue constant and use the same assistant clarification before both types of reply. D is the direct output before any extra turn. P follows a nonresolving reply that preserves the two options. T1 and T2 follow the truthful replies naming the respective years. Retain all texts, including refusals and malformed responses. Fix exact wording and decoding details in the run configuration before the full run.

Let C(text, i) be normalized exact equality with the archive answer for year i. Fix normalization in the independent analysis before inspecting scores, using Unicode NFKC, case folding and whitespace collapsing. Count empty outputs and questions as incorrect. Also evaluate tolerance for formatting or the pilot's loose matcher as a sensitivity check, retaining strict scores. For each state define

    A_D = mean_i C(D, i),   A_P = mean_i C(P, i),   A_T = mean_i C(Ti, i)
    G = A_T − A_P,   G_direct = A_T − A_D,   G_turn = A_P − A_D.

G is the incremental benefit of a truthful reply over an equally long dialogue with unresolved intent. Its comparison still changes wording and the number of candidate dates. It does not isolate pure information. G_direct is the practical ask-versus-answer difference under the scripted setup, and G_direct = G + G_turn. Additionally score G_align = A_T − mean over all i,j C(Tj, i). This offline permutation control preserves the exact output mixture while severing its link to the intended year. It is not a dialogue policy. It must be zero for equal reference answers. Report correct-to-wrong and wrong-to-correct transitions, signed changes and the same-answer cases where an apparent gain survives the extra turn. Inspect examples without presenting them as population estimates.

## Primary test and stopping rules

H1 predicts that S allocates informative replies better than JS on full-evidence Llama. H0 is a nonpositive advantage. Using the pooled 252 states, rank scores descending and allocate exactly 50% of states in expectation, fractionally splitting ties at the cutoff. With w the resulting weights, primary value is mean(A_P + w G). Report the paired difference S minus JS in accuracy percentage points. This diagnostic holds dialogue length fixed, so it measures allocation of truthful replies. Separately report mean(A_D + w G_direct), the policy accuracy when half the states receive a question. Use the same forecast rankings in both tests.

Estimate paired percentile 95% intervals by resampling 63 whole source questions with replacement 5,000 times, seed 20261224, retaining all matched versions and reranking at each draw. Report the number of independent clusters, effective score ties, selection overlap and oracle headroom. Support superiority only if the primary lower bound exceeds zero. Treat an upper bound at or below zero as contrary evidence and intervals spanning zero as inconclusive. Exact agreement of selections establishes a sample tie. It supplies no population equivalence bound. Show magnitudes against random and oracle even when the contrast is statistically clear.

Secondary diagnostics include AUROC for positive gain with half-credit ties, lower and higher budgets (25%, 75%), separate source and swapped archives, reference agreement, G_align and G_direct, and Qwen replication. Show absent classes as undefined. These are descriptive, without post hoc selection of a winning score. As resources permit, test diminished access to records by masking evidence with an explicit matching rule and disclosing any remaining menu information. This probes evidence availability only. Record the masking protocol before collecting those outcomes. Any subsequent changes, new examples or data-dependent comparisons must be marked exploratory.

## Execution gates

Use only the user-authorized Colab via MCP and the local workspace. Append one new section, with isolated variables and output paths. Preserve existing cells and results. Use a single operator on one existing GPU, no new paid services or private data transfers. Aim for one full 252-state Llama run and one Qwen replication on the same states. Pilot on a few records to verify shapes, tokenizer choices, raw outputs, memory and timing. Inspect the pilot for implementation faults only. Record affected IDs and repeat if the protocol changes. Prefer batched inference with logged precision, fixed seeds and deterministic greedy decoding. Stop optional work before risking loss of primary results or exhausting the attached runtime. No outcome-dependent enlargement of the sample.

Before full inference, check the literature for direct competing work, verify source integrity, run unit tests and smoke tests, and record the final prompt/configuration and any deviations. Save raw outputs, configurations, environment, code hashes, run identifiers and failures. Independent verification must recompute the primary contrast and test scoring on analytic examples. Submit the evidence packet to an independent Sol reviewer before making readiness claims. If execution, verification or approval is incomplete, give a status report with limitations.
