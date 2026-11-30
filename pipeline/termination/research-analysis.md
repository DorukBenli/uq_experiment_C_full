# Research decisions

| Evidence | Consequence for these experiments |
| --- | --- |
| Experiment C ranks model answers under dataset shift. Its strongest features recur across training pools. | Recover archived answers and check scoring rules, ties and train/evaluation overlap before interpreting effects. Crossed reference-answer assignments and naturally generated answers measure different outcomes. |
| Same-string confidence and surface-form competition affect factual QA. | Swap the same two answer strings between two questions with the same relation. Compare separator-only scores with summed and mean content likelihood, as well as the probability of the completed string. |
| Confidence studies have already localized effects to the newline after a response. | Measure the probability of a separator before feeding it. Change which separator the demonstrations teach and record the other separator as a control. |
| Prior work already steers output length at Llama block 24. | Test the two previously selected decoder rows, the sign of the intervention, eight random same-layer rows and the response of a content token conditional on continuation. Distinguish literal newline, bar and EOS. |
| CASE incorporates both disagreement and token-level information. BiG-SURE describes repeated errors at different temperatures. | Generate independent draws alongside a greedy answer. Compare observable agreement with strict reference match and evaluate stop probability against mean content log probability. The trial measures lexical agreement. |
| Sparse ambiguity steering and entity-recognition steering both have published precedents. | Any later novelty claim for A needs a crossed manipulation and distinct behavioral outcomes for clarification and missing knowledge. |

The full review records datasets, quantitative precedents and limitations for all twelve retained papers. [Literature review](../../research/termination-and-uncertainty.md)
