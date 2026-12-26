# Chapter 5 transfer protocol

Recorded December 26, 2026, before held-out inference. Development outcomes are already available, including Qwen's sensitivity to the amount of evidence and the change in Llama's apparent benefit after typographic normalization. Neither result changes the primary analysis. The source definitions, aliases, feature computations and fit settings are fixed in [the original decisions](decisions.md).

## Which data each model may see

Train or refit only on the screened temporal rows. Keep fixed layer 16 for E3 and the semantic entropy probe, with source-family folds and nested choice of regularization. One reader's labels do not train the other reader's E3. Use separate program instances for generating responses, freezing predictions and evaluating downstream outcomes. Preserve every case of harm. Primary answers must match accepted aliases. The secondary outcomes apply typography normalization or the historical loose matcher without changing the primary coefficients. Appended dialogue gains are a different target and use the same frozen rankings.

The exhaustive one-pass comparison includes **27,116 rows for each reader**. Use all 5,424 new venue comparisons, 21,376 place comparisons and 316 AmbigQA questions. Report named and opaque conditions separately. No selection on correctness. Keep MultiWOZ and flagged temporal rows in separate diagnostic outputs. Run the missing-row sensitivity only on the 7,896 temporal development views that change when placeholders are removed. If applying a frozen E3 probe there, that comparison is a paired in-source sensitivity.

## Intensive comparison

Use the same three sampling seeds for both readers. One conditional Qwen pass and one Hou pass in the first development seed took 311 and 262 seconds for 115,920 draws each. Cross-scoring, semantic grouping, the second reader and the other priors cost additional time. Expensive methods use the same deterministic subset regardless of method, performance or seed.

| Panel | Split groups | Evaluation rows | Distinct visible chats |
|---|---:|---:|---:|
| Screened temporal development | 184 | 2,944 | 1,656 |
| Held-out venue, named | 339 | 2,712 | 2,712 |
| Held-out places, four entries, opaque | 370 | 1,480 | 962 |
| Held-out places, three entries, opaque | 596 | 1,192 | 956 |
| Held-out AmbigQA | 316 | 316 | 316 |

For development take one hash-selected parent and one pair of years per group. Keep all four bindings and all masks. For the held-out venue set keep every evidence condition in the named view. For the large single-template place set take the opaque view, order families by a stable hash within the table design, and assign the sequence both, left, both, right, hidden in rotation. Keep all within-group assignments. This covers all 1,621 held-out groups while controlling sampling cost. The natural closed-book questions enter unchanged. Use per-source comparisons. Repeated seeds represent Monte Carlo variability, with identical underlying families.

The matched supervised comparisons, including E3, train on the 2,944 rows of the development panel. The larger development fit, other layers, ambiguity, answer difference and prior synthetic calibration probes are labeled separately. Do not pool methods with and without supplied alternatives. Report the direct semantic entropy target for SEP before its benefit AUROC. Inspect nonfinite scores, negative SEA components, disagreement between exact strings and NLI groups, the generator's repeated interpretations, and sample caps. Keep original scores. No re-estimation on test labels.

Use 1,000 paired family draws per source for the primary rankings. Share cutoff ties at the half budget. Report allocation accuracy and AUROC among initially mistaken branches, plus harms, ties and source support. Label undefined AUROCs. Replay ClariQ separately, without any fit on its 450 conversations, using 2,000 whole-topic draws. The historical diagnostic that matches allocation by initial correctness is post hoc.

## Input signatures

* Full input build `b8c07f66198248a53af69c2066badfc5915023025ca514fd5a693166b36aefaa`
* Development panel `3e5b93c88546cc30a16cfb5a2a0f5a4a98e3fc812deabfbd579a34e4ce3aceb6`
* Transfer panel `15cab9fbeead6adc0441eda9047bc0f944084daf2c63ad080c8a92deee6cd4e7`
* Full transfer trial list `31847cb2faa90be2220a237a20e4fed49130a0f797b2743d6763e8dc5a6dfc7b`
* Missing-row version `029c4f878592bdcb4c62144d1c67a7641533233d1474b815b7a286c98cafdec1`

The signed model and panel manifests are made by the fitting scripts. Feature extraction is independent of transfer labels. If execution needs repair, preserve the exception and change in the registry. Historical reproduction remains limited by the missing original generations.
