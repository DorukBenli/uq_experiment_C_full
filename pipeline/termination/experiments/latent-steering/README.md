# Do two layer-24 directions change the probability of ending an answer?

## Design recorded before inspecting token counts or running model interventions

Experiment C selected features 22805 and 310 from a 32,768-feature sparse autoencoder. Both had positive training correlations with the archive's AlignScore target. The archive encoded the **mean** residual over generated answer tokens. That nonlinear operation can select different examples from the mean of token-level feature activations. This follow-up examines individual positions in teacher-forced answers.

1. Inspect the two public Neuronpedia feature records and eight same-dictionary feature IDs drawn uniformly without replacement with Python seed 8321. At the maximum activation in each displayed positive-activation context, count line breaks at the current token and the next token separately. Keep display-bin counts and the denominator with a visible next token. This is a description of the provided examples. Their selection prevents a corpus prevalence estimate.
2. On a deterministic subset of NQ-Open validation, feed each question and its first reference answer into the archive's five-shot template. Omit the original 1,000 archived sample indices (conditional on the same dataset ordering), blank or multiline answers and answers with fewer than two tokens. For each eligible item compare the middle and final answer tokens. A middle token has at least one following reference token.
3. At each position, add or subtract a unit decoder direction after zero-based block 24. Intervention magnitude is 5% of that position's unmodified residual L2 norm. The two chosen features, eight random same-dictionary features and a sham intervention receive the same prefixes and patch site. Equal perturbation norms control for intervention magnitude. The random features are sampled without conditioning on activation frequency.
4. Compare the change in next-token stop log odds. Define stopping as any token containing LF or the model's end-of-sequence token. Use log-sum-exp separately over stop and continuation tokens. At the middle prefix also record the probability of the actual next reference token conditional on continuation, to identify changes in lexical prediction after removing stop mass. This design measures local decoder-direction sufficiency. Factual accuracy, spontaneous stopping, necessity and transfer across models require additional experiments.
5. For each direction and stage compute half the positive-minus-negative log-odds difference, then compare the signed target response to the mean signed response of the eight controls at the final token. Bootstrap whole questions. Give individual target estimates and a descriptive two-target mean, and show absolute control responses to expose signed cancellation. Effect magnitude and sampling uncertainty are conditional on these fixed features.

The published checkpoint is 537 MB and the full base-model weights are 16.1 GB. The SAE Lens converter transposes the original `decoder.weight`. Its direction is preserved by positive rescaling. Unit normalization lets this test express the dose in model residual units and removes dependence on an SAE encoder implementation. [Checkpoint](https://huggingface.co/OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x/tree/main/Llama3_1-8B-Base-L24R-8x) · [SAE Lens hook registry](https://decoderesearch.github.io/SAELens/v6.51.4/pretrained_saes/meta-llama_llama-3.1-8b/) · [Converter](https://github.com/decoderesearch/SAELens/blob/main/sae_lens/loading/pretrained_sae_loaders.py) · [Base model](https://huggingface.co/unsloth/Meta-Llama-3.1-8B) · [NQ-Open](https://huggingface.co/datasets/google-research-datasets/nq_open)

## Public display measurements

Counts below are from the records retrieved November 30, 2026. The script removes exact duplicate token windows within each feature and display group. The eight control records expose fewer windows for some features. The denominator for the next-token column is the number of windows in which that token is visible. [Feature 22805](https://www.neuronpedia.org/llama3.1-8b/24-llamascope-res-32k/22805) · [Feature 310](https://www.neuronpedia.org/llama3.1-8b/24-llamascope-res-32k/310) · [Dashboard field descriptions](https://docs.neuronpedia.org/sparse-autoencoders/feature-dashboards)

| Features | Peak token contains LF | Next token contains LF | Next token contains LF, top display group only | Top positive-logit tokens containing LF |
|---|---:|---:|---:|---:|
| 22805 | 0/45 | 40/45 | 21/23 | 10/10 |
| 310 | 0/44 | 33/43 | 23/25 | 10/10 |
| Eight fixed controls pooled | 1/268 | 6/266 | 2/173 | 1/80 |

These two features usually peak **one token before** a line break in their displayed contexts. Five of the six next-token LF instances among controls came from feature 26994. The public density field ranges from 0.00010 to 0.03746 across controls, versus 0.02046 and 0.01297 in the targets. A pooled control count weights features by their window counts. Overlapping passages, editorial selection, position availability and the small control sample prevent population-level confidence intervals. The displayed positive-logit tokens describe a separate vocabulary projection. See [all record counts and response hashes](display-counts.json).

## Reproduction

Run from this directory. Public-hub access and a CUDA GPU with space for the base model are needed for the final command. The runner stores the exact three Hub revisions, unique question indices, GPU, package versions, raw decoder norms, conditions, event token IDs, per-question measurements and paired bootstrap intervals. A zero-vector hook must exactly reproduce all unpatched logits for the first real prompt.

```bash
python steer.py displays --out display-counts.json
python steer.py nq --n 32 --batch 4 --out latent-steering.json
```

The offline test passed on a seeded three-block miniature Llama with random weights. The archive five-shot prefix was checked byte for byte against the replication prompt in [generation.py](../../../../uq_experiment_C/scripts/generation.py). The checkpoint configuration identifies 4,096 residual coordinates, 32,768 latents, JumpReLU and the post-block-24 hook. [Exact SAE parameters](https://huggingface.co/OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x/blob/8dbc1d85edfced43081c03c38b05514dbab1368b/Llama3_1-8B-Base-L24R-8x/hyperparams.json)

## Factual selectivity on crossed answers

Before collecting this follow-up's outcomes, fix pairs 000–011 from each of four PopQA relation strata in the committed paired-answer manifest. Each pair has two questions and two different answer strings. Evaluate all four assignments under the newline template in `paired.py`. This gives 48 pairs and 192 question/answer prefixes on the same Llama checkpoint. The chosen 48 pairs are a subset of the fixed-candidate observational experiment.

Perturb the last content-token residual using both signs at 5% norm with the same two target directions and eight random dictionary directions. Keep a sham. Primary outcome is the log odds of the exact single-LF token after the answer, with the full stop vocabulary as a secondary outcome. Within each question/answer assignment compute each direction's half positive-minus-negative response, then subtract the average response of the eight controls from the average of the two targets. For each pair compare the mean of its two correct assignments with the mean of its two swapped assignments. The resulting interaction asks whether the target directions have a larger intervention effect for factual assignments at fixed answer strings and question marginals. Estimate a 95% percentile interval by resampling whole pairs separately within each relation, 4,000 draws, seed 8321. Report base sham and effect magnitudes in each factual condition, individual target estimates and all per-pair/condition measurements. A null interval alone cannot establish practical equivalence. Candidate correctness is defined by the paired PopQA records and alias filtering.
