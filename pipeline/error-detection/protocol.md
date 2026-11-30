# Estimating error risk for a model's own short answer

Decision recorded before fresh GPU scoring. Use NQ-Open validation as the labeled development set (768 questions) and WebQuestions test as the transfer set (768 questions). Use the same question IDs across three base checkpoints. The primary target is a wrong greedy answer under normalized exact alias match. Whole-alias containment is a sensitivity label. Freeze discovery on NQ and transfer each detector within its own checkpoint. Cross-dataset duplicate question wordings must be excluded from the reported external assessment, or reported separately if discovered. All methods must score the same rows, including empty or capped generations under a documented missing-feature policy.

## Deployment decision

Estimate the chance that a response fails the reference label and determine which responses to withhold. Evaluate AUROC for ranking, Brier score for probability accuracy and error among the half of responses retained. Also report area under the risk–coverage curve, error prevalence and subgroup sizes. A change in a separator's likelihood is interesting only insofar as it changes these decisions on out-of-sample data.

## Candidate sources of information

1. **Generation confidence.** Token likelihood, entropy, response length and censoring flags measure how decisively the model generated its answer.
2. **Verification.** Score a separate forced True/False judgment of the question and the same response with balanced prompt ordering. This gives a stronger baseline than answer length alone.
3. **Question specificity.** Replay the exact answer under its own and a length-matched different question. The difference measures how much a specific question supports that answer relative to the selected alternative. This is a contrast with a negative example, not a marginal probability. Compare content and boundary contrasts separately.
4. **Completion.** Replay identical answer strings with two demonstrated separator formats. Compare the designated literal token with all token paths printing the requested boundary. Test whether normalized boundary scores add to a verifier that already has content confidence and question specificity.
5. **Internal state, Llama only.** Apply the ten pre-existing layer-24 SAE directions with their original signs and scales, using the mean residual of the answer tokens, under both own and swapped questions. Split the score into the two line-ending features and the eight others. The prespecified extra internal information is the two components and their own-minus-swapped differences, added to the same external baseline. A within-answer subtraction controls for a large part of the answer-string main effect. Grade transfer separately from the ability of an uncalibrated score to rank answers.

## Decision rules

Primary behavioral contrast is a frozen content and verifier model versus the same model plus decoded boundary information, with paired intervals on WebQuestions. A broadly promising new detector requires a positive interval for AUROC improvement and lower Brier loss in at least two checkpoints. An archived Llama-specific mechanism can at most earn a within-checkpoint claim here. Additional checkpoint/dataset confirmation would be needed for a general mechanism. Novelty also requires comparison to PMI-like scoring, self-verification and prior sparse-feature work. Mid-course modifications motivated by data will be marked exploratory. A negative result should be retained when a stronger baseline absorbs the putative gain.

The archive sampling trial, evidence-withholding trial and any fresh confirmation will be reported with their own sampling units and labels. Labels measure dataset-reference agreement. A human-adjudicated error study remains separate.

Before viewing the destination predictions, fix three illustrative deployment thresholds at estimated probabilities of correctness of 0.50, 0.80 and 0.90. Report the number accepted, observed errors and coverage at all three. A threshold that accepts zero items has undefined conditional risk. Intervals for small nonempty selections are descriptive. These policies reuse the source-fitted detector and never select a cutoff using target labels.
