# Exploratory depth feature ablations

The [replay instructions](../README.md#reproduce) include this analysis. The standalone command takes raw, records and fresh study paths in that order. Outputs are in `study/turns/ablations.json`: six readers, five feature blocks, topic-macro accuracy, paired difference against joint, action shares and expected spend, with 10,000 paired topic bootstrap intervals (seed 9421). Both gain targets are fitted on the other topics with alpha 1 and the same history-constrained at-most 0.5-turn frontier. Lexical is train-only character 3–5-gram TF-IDF with cached fold kernels; scalar, hidden, uncertainty (H and error), and equal scalar/hidden joint use training-only centering and normalization. All 449 complete rows enter each fit/evaluation. Joint predictions reproduce the previously saved joint predictions within 1e-9, and joint allocations within 1e-8 for all six readers.

| Reader | Joint accuracy % | Scalar − joint pp [95%] | Hidden − joint pp [95%] | H/error − joint pp [95%] | Lexical − joint pp [95%] |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 84.24 | -0.46 [-1.60, 0.71] | -1.72 [-4.35, 0.41] | -2.67 [-5.22, -0.73] | -4.12 [-7.23, -1.39] |
| Qwen3 1.7B | 89.63 | -1.83 [-3.70, 0.09] | -0.35 [-2.27, 1.55] | -1.02 [-3.46, 1.49] | -2.83 [-5.87, 0.18] |
| Qwen3 4B | 92.42 | -2.24 [-3.98, -0.60] | 0.71 [-0.62, 2.15] | -1.51 [-3.43, 0.35] | -2.81 [-4.76, -0.98] |
| Qwen3 8B | 92.98 | -4.53 [-6.69, -2.62] | 0.07 [-1.01, 1.13] | -5.13 [-7.70, -2.80] | -1.36 [-3.36, 0.75] |
| Qwen2.5 7B | 93.42 | -2.96 [-4.62, -1.49] | -1.37 [-2.35, -0.51] | -6.82 [-9.46, -4.44] | -2.25 [-4.40, -0.21] |
| Llama 3.1 8B | 91.66 | -2.09 [-3.35, -0.92] | 0.18 [-0.59, 1.07] | -1.75 [-3.50, -0.08] | -0.98 [-2.69, 0.79] |

These are exploratory comparisons across multiple readers and feature sets, with no multiplicity adjustment. Intervals condition on out-of-topic fitted predictions and do not account for overlapping training folds; no independent generalization claim follows. Hidden alone is near joint for several readers, so the results do not establish that combining features is necessary. The replay assumes both recorded replies are available when choosing two turns.
