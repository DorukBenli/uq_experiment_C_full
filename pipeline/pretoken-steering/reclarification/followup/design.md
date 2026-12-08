# Can an assistant tell whether the requested answer is already fixed?

7 December 2026. Exploratory follow-up to the four-record re-clarification pilot. The initial Colab section recorded the principal comparison before the new runs. This document records the implemented design. The study has no public preregistration.

## Why a different test is needed

The old records always had three occurrences of one answer and one occurrence of the other. Checking whether the unusual row belonged to the user's group solved the old ask decision exactly. To establish a more general representation of the need for clarification, a score should still track the requested answer after this clue is removed.

## Test conditions

1. **Four-record bridge.** Keep the old names, order, attributes, question and partial user reply. Rearrange the answers to occur twice each. In one world each user's surviving pair agrees. In the matched world both pairs disagree. This comparison changes neither length nor output histogram. It can still be solved from the global arrangement of the table.
2. **Eight-record, two-property crossover.** Four groups contain two records each. Both properties have two values occurring four times each. Keep the exact same records, partial user reply and follow-up choices. Switch which property the user requests. Exactly one of those two properties now has a single answer for the user. Which property agrees is counterbalanced across groups in every world. A rule that only reads the table, only reads the user reply, or only reads the target property cannot win the paired test consistently. The corpus averages over four task families.
3. **Rare-value factorial.** Eight records have global outcome counts 2, 3 and 3. Cross whether the queried group includes the rare outcome with whether the surviving pair agrees. Correctly answering the second question requires distinguishing those two factors. Compare scores within each level of rare-outcome presence and check their response to rare-value presence at a fixed ground truth.
4. **Prose transfer.** A separately authored module supplies 48 English narrative scenes from eight domains. Each has four histories formed by two partial replies and two bindings. Count each scene once when estimating uncertainty. These stories retain the four-fact structure and unequal answer frequencies, making them a test of format transfer. The third and fourth conditions answer distinct questions.

## Measures and interpretation

The primary diagnostic uses the middle-layer, final prompt-position logistic score, fitted exclusively on the original 48 calibration states. The strongest controlled contrast asks whether it increases in the correct direction after switching the requested property within a fixed eight-record world. A compatible result should have a scene-level 95% interval above 50%. Each frozen language model is examined separately. Accuracy of wording-level score shifts and AUROC across individual new questions answer different questions.

Secondary results examine early, later and last layers and an alternative readout fitted on separate generated calibration worlds from the same four eight-row domains. That alternative tests recovery within a format and should not be presented as zero-shot domain transfer. Both readouts use the same regularization, normalization and frozen model. A final-layer readout is supervised. First-token entropy and the model's explicitly elicited choice use no probe calibration.

As a higher-compute reference, supply the *same model* with each of the two possible answers to a known disambiguating question. Measure the Jensen–Shannon divergence between the resulting distributions over the final values. It is zero when the distributions are identical. This branches on known possible replies and requires a supplied question, possible replies and value menu. The offline two-branch analysis uses no actual user's private intention. It is a benchmark with privileged structure and a different inference budget.

For final answer accuracy, compare routing at 50% question budget with the same direct and after-clarification reader. These results assume a scripted, useful second question and truthful reply. They estimate how well the model uses that information in a constrained value choice. Open-ended spontaneous responses are recorded separately. A question mark measures surface interrogative behavior and does not assess relevance.

Scene resampling keeps together every mutation or requested property of the same world. Intervals reflect variation across scenes in the observed domains. Positional and structural rules can still solve these constructed tasks. For explicit records a parser that enumerates the surviving values remains an exact ceiling.
