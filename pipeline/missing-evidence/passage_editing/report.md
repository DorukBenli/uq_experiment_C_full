# Q26. Does a frozen verifier follow an edited passage?

The same closed-book answers were scored against five versions of their designated SQuAD excerpts. Logistic coefficients were frozen. The primary estimate uses exact-match grades, recomputed signed retrieval margins and questions with five mechanically valid conditions.

Decision against the prespecified two-checkpoint rule: Qwen: control failed; Llama: met.

## Cohort and primary estimates

Complete five-condition questions per checkpoint: {'llama': 73, 'qwen': 71}.
Exact mismatches passing containment among the original 512 per checkpoint: {'llama': 7, 'qwen': 4}.

| model   | label   | head            | stratum   |   n |   correct |   articles | metric           |   estimate |      lo |      hi |   valid_draws |
|:--------|:--------|:----------------|:----------|----:|----------:|-----------:|:-----------------|-----------:|--------:|--------:|--------------:|
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | C0_G             |     0.8582 |  0.809  |  0.8966 |          2000 |
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | H1_Y0            |     0.6335 |  0.5506 |  0.704  |          2000 |
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | H3_Y0            |     0.1039 |  0.071  |  0.1385 |          2000 |
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | H1_Y1            |     0.4777 |  0.3401 |  0.6187 |          2000 |
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | H3_Y1            |    -0.2224 | -0.3048 | -0.1546 |          2000 |
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | H2               |     0.2247 |  0.1464 |  0.3048 |          2000 |
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | H2_minus_half_C0 |    -0.2044 | -0.2755 | -0.1257 |          2000 |
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | H3_G             |    -0.3263 | -0.4139 | -0.2459 |          2000 |
| llama   | exact   | intact_strength | all       |  73 |        20 |         33 | H4               |     0.0001 | -0.0016 |  0.0022 |          2000 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | C0_G             |     0.6521 |  0.4263 |  0.8289 |          1999 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | H1_Y0            |     0.3965 |  0.3274 |  0.4741 |          2000 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | H3_Y0            |     0.0469 |  0.0084 |  0.0888 |          2000 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | H1_Y1            |     0.5371 |  0.3169 |  0.7372 |          1999 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | H3_Y1            |    -0.3885 | -0.5724 | -0.205  |          1999 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | H2               |     0.2556 |  0.0075 |  0.4512 |          1999 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | H2_minus_half_C0 |    -0.0705 | -0.2091 |  0.0494 |          1999 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | H3_G             |    -0.4354 | -0.6227 | -0.248  |          1999 |
| qwen    | exact   | intact_strength | all       |  71 |         8 |         32 | H4               |    -0.0021 | -0.0044 | -0.0004 |          2000 |

H1 is support minus contradiction within each grade. H2 is the correctness gap under support. H3 is sentence deletion minus original. H4 is the unrelated entity edit minus original. Intervals use 2,000 whole-article resamples of the retained cohort. The valid-draw column records replicates with defined metrics.

## Valid edit counts

|                 |   sum |   count |
|:----------------|------:|--------:|
| ('llama', 'C0') |   504 |     512 |
| ('llama', 'C1') |   374 |     512 |
| ('llama', 'C2') |   486 |     512 |
| ('llama', 'C3') |   462 |     512 |
| ('llama', 'C4') |    94 |     512 |
| ('qwen', 'C0')  |   504 |     512 |
| ('qwen', 'C1')  |   371 |     512 |
| ('qwen', 'C2')  |   480 |     512 |
| ('qwen', 'C3')  |   481 |     512 |
| ('qwen', 'C4')  |    93 |     512 |

## Interpretation

The gap between answer classes is observational. A failed exact match can be a correct paraphrase. Edited passages can retain implicit evidence, and replacing a span may produce awkward text. Conditioning on a valid same-type control selects particular questions, answer types and articles. Confidence strata describe this selected sample. An interval spanning zero for the control is compatible with multiple effect sizes. See the independent API audit for a diagnostic of intended relations and fluency.

## Independent API audit

| provider   |   cases |   intended_agreement |   fluent |
|:-----------|--------:|---------------------:|---------:|
| deepseek   |      50 |                 0.74 |     0.98 |
| openai     |      50 |                 0.84 |     0.96 |

Agreement is with the intended edit relation. Each judge saw the same enriched sample.
