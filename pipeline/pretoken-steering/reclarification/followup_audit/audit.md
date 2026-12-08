# A frequency shortcut in the re-clarification pilot

7 December 2026

Every original pilot table has four records. One answer occurs three times, the other once. A reader can locate the unusual record and inspect its group field. If that field matches the user's first clarification, the two remaining records have different answers. If it does not match, their answers agree. This rule only needs to check one group association. It never has to compare the two candidate answers and needs no training.

We reconstructed the archived held-out tables, including the independently shuffled chat replication. We checked the calculated labels against the stored labels for all original and swapped cases. All 64 table histories used in each chat model's routing experiment also matched the archived prompts exactly.

| Diagnostic in 64 held-out scenes, two user replies per scene | Base tables | Chat tables |
|---|---:|---:|
| Rare-row rule, correct classification on original bindings | 128/128 | 128/128 |
| Rare-row rule, correct classification on swapped bindings | 128/128 | 128/128 |
| Rare-row rule, correct direction after the swap | 128/128 | 128/128 |
| Last row's group matches the user's reply, correct on originals | 58/128 | 78/128 |

Keeping the word counts constant during a swap controls a bag-of-words classifier. It also moves the one unusual answer to the other group, which switches the prediction of the rare-row rule every time. The previous Llama result establishes a sensitivity to an association in the input. These trials cannot determine whether the model used the unusual row or computed uncertainty over the selected candidate answers.

## Final answers and question costs

A still simpler rule always gives the most common answer in the full table. It ignores every user message and scores exactly 75% across the possible users by construction. We evaluated this rule and the rare-row policy against the saved potential outcomes of both chat models. Each model had 32 routed scenes, two first clarifications per scene and two equally weighted possible users per clarification. When a policy asks, the same model-generated question, honest simulated reply, and generated final answer are used. When the matched-budget policy spends more than 32 questions, ties among the remaining states are broken uniformly in expectation.

| Policy | Llama questions / 64 | Llama final accuracy | Qwen questions / 64 | Qwen final accuracy |
|---|---:|---:|---:|---:|
| Native forced direct answer | 0 | 69.53% | 0 | 75.00% |
| Most frequent answer in the table | 0 | 75.00% | 0 | 75.00% |
| Hidden gate | 46 | 75.00% | 49 | 84.38% |
| Ask only if the unusual row matches the user | 32 | 74.22% | 32 | 86.72% |
| Unusual-row rule, then spend remaining questions at random | 46 | 68.75% | 49 | 86.30% |
| Same budget, all questions randomly allocated | 46 | 63.92% | 49 | 83.37% |

At equal spending, Llama's hidden gate exceeds the rare-row ranking by 6.25 percentage points (95% paired scene bootstrap interval 1.76 to 10.45). At its natural budget the rare-row policy is 0.78 points behind the hidden gate (difference interval −3.13 to 5.47) while spending 14 fewer questions. For Qwen, the hidden gate is 1.93 points behind the equal-budget rare-row ranking (difference interval −4.69 to 0.46). Intervals condition on these four observed domains and the realized budget and weight 32 scenes. Forcing additional questions on cases whose answer is already determined can hurt the final model reader.

With one question charged at 0.10 correct-answer units, Llama's score is 0.678 for the hidden gate, 0.692 for the rare-row policy, and 0.750 for the no-question mode. Qwen's corresponding scores are 0.767, 0.817 and 0.750. The hidden gate can carry information about how the downstream model will use a turn beyond the dataset's ideal ask label. This small retrospective comparison provides no estimate of performance on human conversations.

## A counterexample that distinguishes the explanations

Construct eight records with exactly two A, three B and three C outcomes. Vary the two records consistent with the user's reply while keeping the total answer histogram fixed. The four rows below exhaust the two independent binary factors. Shuffle record order, rotate the strings playing A/B/C, counterbalance the queried group, and sample multiple scene families.

| Two selected answers | Globally rare A present? | Clarification needed? |
|---|---|---|
| A, A | Yes | No |
| A, B | Yes | Yes |
| B, B | No | No |
| B, C | No | Yes |

In the balanced four-cell design the rare-presence shortcut scores exactly 50%. A comparison of the two selected answers still scores 100%. The local decision label has semantic content only to the extent that the candidates and their answers represent the user task. A deterministic parser remains a perfect solver of this structured synthetic problem. Additional tests on natural language and self-generated interactions address a different generalization question.

The script reads the three original archives, reconstructs prompt tables, verifies the labels, and calculates all policy and bootstrap estimates. The JSON also records complete costs, differences and factorial examples. [Reproduction script](audit.py) · [Machine-readable results](audit-results.json)
