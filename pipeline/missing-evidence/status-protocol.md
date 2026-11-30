# Can a verifier distinguish contrary evidence from silence?

This protocol precedes the new evidence-status forwards and their held-out analysis. The intact-corpus results from the parent experiment are known. We use the paired document filter and frozen answers specified in the [calibration protocol](calibration-protocol.md).

## Question

An ordinary True/False verifier has no explicit response for a passage that never addresses the proposed answer. Compare two additional measurements from the same frozen checkpoint. The first asks whether the passage supplies enough information to answer the question, without showing the answer. The second asks whether the passage supports the model's fixed answer, contradicts it, or leaves it unresolved. Use three short demonstrations, a fixed label convention, and next-token logits. Keep both independent contrasts of the three logits. None of the inference prompts uses reference answers, support identities, or deletion flags. Identical retrieved text for the same question and answer must receive identical scores across the two states.

## Outcome and decision rule

Fit four source-only logistic heads, with equal total weight per SciQ training question and half that weight on each state. All include the mixed-training comparator's closed-book, retrieved, and retrieval-strength features. Add either (i) no signal, (ii) question-only sufficiency, (iii) the two answer-aware contrasts, or (iv) all three. Primary comparison is (iv) versus (ii) at 50% independent source withdrawal, measuring exact-match Brier differences with 2,000 paired bootstrap draws, grouped by SQuAD article and SciQ paragraph. Count this as a replicated incremental signal only if all four model-by-dataset upper limits are below zero. Report endpoint Briers at 0% and 100%, containment, discrimination, comparison (iv) versus (i), and direction of effects even when the primary criterion fails.

As a secondary diagnostic, estimate how well question-only sufficiency identifies the designated passage and report passage-status judgments on a blinded subset when available. Passage identity and factual support have distinct labels. Use a single demonstration and label order per prompt template throughout. No thresholds or prompt selection on target outcomes. Intervals condition on the fitted heads and collection of passages.

Before reading any new status scores we also specify a grounding-gated comparison motivated by FRANQ. Estimate the probability that the passage settles this proposed answer as the sum of the three-way softmax probabilities of support and contradiction. Interpolate the archived intact-strength probability with the closed-book probability using that weight on the passage verifier. Evaluate alongside mixed training. This uses a prompted relation head with frozen language-model logits and is an adaptation of the grounding principle, not a reproduction of FRANQ's long-form pipeline.
