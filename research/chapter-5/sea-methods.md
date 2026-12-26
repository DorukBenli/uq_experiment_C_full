# Section 5 uncertainty calculations

[The NumPy implementation](analysis/sea.py) processes **one visible prompt under one sampling seed**. Its inputs describe hypothetical predictions. It does not read the actual reply, task answers, correctness or observed gain. All entropies and divergences use natural logarithms. A high specification term means that predicted answer meanings change across clarifications. Whether a reply improves the reader’s answer is a separate empirical question.

## Preparing a SEA input

The equations follow [Vashurin et al., v1, Appendices D–F](https://arxiv.org/html/2611.02956v1#A4). This project calls the number of clarification draws `Z` and the number of distinct strings `K`. The paper uses `K` for the former. Keep the controlled two-interpretation run separate from the five-generated-clarification run.

| Argument to `estimate(draws, log_prob, clusters)` | Shape | Required contents |
| --- | --- | --- |
| `draws` | M × Z × N | Integer indices into one pool of cleaned answers. Each index 0 through K−1 occurs at least once. |
| `log_prob` | M × Z × K | Every reader’s summed answer-token log probabilities for **every** candidate in each clarification context. |
| `clusters` | K | One shared semantic class ID per candidate. Nonnegative integers may be nonconsecutive. |

1. Freeze the same clarification sequence across readers, keeping repetitions. With two readers, five clarifications and ten answers each there are 100 draws. Different seeds repeat the experiment. They never expand the reader axis. The two frozen readers and local proposal generator adapt the paper’s ensemble and [clarification procedure](https://arxiv.org/html/2611.02956v1#A10).
2. Within this run, index cleaned strings in first-occurrence order by reader, clarification and sample. Preserve every occurrence in `draws`. Log the cleanup, original text, token boundaries, truncation and termination policy. Avoid mixing in direct-answer samples, greedy answers, or strings from other evidence conditions.
3. Teacher-force each string with the scoring reader’s tokenizer. Exclude prompt tokens and sum continuation log probabilities. Use the same procedure for the original reader and every other reader. A candidate absent from a branch’s samples still needs a score there. Record any mismatch between the sampling distribution and scoring policy.
4. Supply a square Boolean matrix with entry `[i,j]` true if answer i entails answer j. `representative_partition(entails)` considers candidates in order. The first candidate starts a class. Each subsequent candidate joins the first representative entailing it in both directions. Otherwise it starts a new class. Representatives remain fixed. [Appendix F](https://arxiv.org/html/2611.02956v1#A6) uses `microsoft/deberta-large-mnli`. Its AmbigQA heterogeneous run caps the encoded pair at 100 tokens including special tokens using longest-first truncation. Record the NLI checkpoint, token cap, class map and directed decisions. Screen suspicious entity and date mergers without reference to correctness.

## Calculation

For a semantic class `c`, sum distinct candidate probabilities within that class under each reader `m` and clarification `z`. Average **probabilities** over clarifications to obtain a reader mixture, then over readers for the ensemble. Summing class masses before mixing is algebraically equivalent to mixing strings first. The implementation uses log-space operations throughout.

```text
P[m,z,c] = sum over strings k in class c of exp(log_prob[m,z,k])
Q[m,c]   = mean over z of P[m,z,c]
R[c]     = mean over m of Q[m,c]
c        = clusters[draws[m,z,n]]

residual      = mean over m,z,n of −log P[m,z,c]
specification = mean over m,z,n of  log P[m,z,c] − log Q[m,c]
epistemic     = mean over m,z,n of  log Q[m,c] − log R[c]
total         = mean over m,z,n of −log R[c]
```

The differences inside the means are the matched-sample form of Eqs. 10–15. Every draw contributes once, including repeated answers. No length correction, smoothing, clipping or normalization over the finite candidate pool is applied. The three terms add to `total` up to floating-point error. One reader gives zero epistemic uncertainty. One clarification or identical conditional distributions gives zero specification.

The result includes the four terms, `per_member_specification`, `per_member_residual`, `per_member_total`, `conditional_entropy`, `partition` and `audit`. Per-member terms in `estimate` still use candidates from other readers. For [Appendix I](https://arxiv.org/html/2611.02956v1#A9), `estimate_member(draws, log_prob, clusters, member)` restricts candidate support to the selected reader’s draws and retains the existing semantic labels.

**Audit before interpretation.** Negative finite-sample estimates remain signed. Check `negative_components`, member indices, duplicate counts, branch log pool masses, the additivity error and mass above one. The latter flag uses a log-mass tolerance of 10⁻¹² solely for reporting. Overlapping continuation prefixes, inconsistent removal of termination tokens and tokenization collisions can inflate pooled mass. Missing tails can depress it. Explicit −∞ is accepted only for zero probability at a branch that never drew that string. Review `zero_cross_scores` in a neural run. Missing scores, NaNs, positive log probabilities and zero probability at a draw’s own branch are invalid.

## Two worked checks

**Complete binary support.** Two readers give answer A probabilities (0.8, 0.2) and (0.6, 0.8) across two interpretations. Give each cell ten draws with exactly those frequencies. The reader means are 0.5 and 0.7, the pooled mean is 0.6. The result is residual 0.543555, specification 0.108451, epistemic 0.021006 and total 0.673012 nats. It matches the first decomposition in [the existing two-choice implementation](../ask-again-uncertainty/analysis/probes.py) on this fixture.

**Finite answer pool.** Strings 0 and 1 share a meaning. String 2 has another. The example runs with `analysis` on the Python path.

```python
import numpy as np
import sea

draws = [[[0, 0, 0, 2], [1, 1, 2, 2]]]
log_prob = np.log([[[.2, .1, .1], [.25, .25, .25]]])
clusters = [5, 5, 11]
result = sea.estimate(draws, log_prob, clusters)
count_based = sea.empirical_mi(draws, clusters)
```

1. The branch masses of classes 5 and 11 are (0.30, 0.10) and (0.50, 0.25). String 1 contributes to the first branch despite never being drawn there.
2. Their mixture masses are 0.40 and 0.175. Evaluate their negative logs on five and three draws respectively.
3. Residual entropy is 1.259173 and total entropy is 1.226295. The negative specification estimate −0.032878 survives unchanged. Count MI is +0.033822. These finite-sample estimates can differ even in sign.

## Other baselines

| Function | Data and interpretation |
| --- | --- |
| `empirical_mi(draws, clusters=None)` | One value per reader. Count answer classes separately for each clarification. Subtract mean conditional entropy from the entropy of pooled frequencies. Without `clusters`, entries are the class IDs. |
| `hou(draws, clusters=None, unknown=None)` | The same conditional-frequency MI with an optional Boolean refusal mask of shape M × Z × N. Reports two documented treatments of unknowns below. |
| `pairwise_disagreement(greedy, clusters=None)` | Supply M × Z integer IDs of separately generated greedy answers. Returns each reader’s fraction of unequal unordered pairs. Two branches give a binary response. A singleton returns zero by convention. |
| `semantic_entropy(draws, clusters=None)` | SEC, the entropy of observed meaning frequencies in a vector of direct-answer draws. Use ten direct samples at temperature 1 and a separately constructed answer partition for E3. |
| `intent_sim(entails, draws=None)` | Entropy of connected-component frequencies for simulated user responses. `intent_partition` returns the assignments. Supply draw IDs when using a deduplicated response matrix. |
| `co_sement(categories)` | Entropy of the frequencies of category strings or IDs assigned by the deterministic interpretation-clustering LLM. Retain one label per generated clarification, including repeats. Missing or empty assignments fail validation. |

[Hou et al., Eq. 3 and §4.1](https://arxiv.org/pdf/2311.08718#page=5) estimate MI from conditional answer frequencies. Pooled disagreement alone loses the association with the clarification. Two branches with samples AA / BB and AB / AB have identical pooled frequencies. Their MIs are respectively ln 2 and zero. Hou used ten predictions at temperature 0.5 and LLM answer clustering. Reusing E3 samples at another temperature, NLI classes or the pilot matcher changes the protocol. Label it as an adaptation.

[Hou Appendix A.6](https://arxiv.org/pdf/2311.08718#page=15) drops a clarification if all its answers are unknown. Remaining unknown draws contribute one count each, spread uniformly across the reader’s non-unknown classes. `per_member_mi` follows that rule and is null when all branches disappear. [The released QA evaluator](https://github.com/UCSB-NLP-Chang/llm_uncertainty/blob/master/evaluate_uq_qa.py) instead checks the global output space before dropping a branch. `released_drop_rule_mi` reproduces that decision and its all-unknown zero fallback. Both variants here use nats and exact zero terms. The release uses bits and adds a small constant. Supply the refusal mask from generated text alone, before consulting reference answers. No mask means raw count MI.

[Zhang and Choi, Figure 2](https://aclanthology.org/2025.findings-naacl.306.pdf#page=12) greedily generate one clarifying question, then simulate replies at temperature 0.5. For E3 use ten replies. Each NLI input includes that question plus one simulated response. Entailment in **either** direction forms a graph edge. For a chain 0 ↔ 1 ↔ 2 → 3, INTENT-SIM returns one connected component. Feeding the same directed decisions to SEA’s first-representative rule yields [0, 0, 1, 2]. [Nahum et al., §4](https://arxiv.org/html/2609.04543v1#S4) instead group the generated interpretations themselves. CO-SemEnt here uses the empirical frequencies without likelihood reweighting.

### Original menu-based branch divergence

Use this control **only when the full value menu is available independently of hidden records and gold answers**. Otherwise mark it unavailable. For each of two hypothetical replies, `menu_probabilities(forward_logits, reverse_logits)` applies a softmax over the public option letters in each order, realigns the reversed distribution and averages. `branch_js(a, b)` computes Jensen–Shannon divergence from the two resulting aligned probability vectors. Under equal binary intent weights this equals single-reader specification on a complete fixed distribution. It is a distinct information condition from free-text SEA. The historical [menu implementation](../../pipeline/pretoken-steering/reclarification/followup/evaluate.py) also clips tiny probabilities inside entropy. Here exact zero contributes zero.

## Verification

```sh
python -B -m unittest discover -s research/chapter-5/tests -p "test_sea.py" -v
```

[The tests](tests/test_sea.py) check the worked examples, both NLI rules, pathological inputs, structural zeros, numerical underflow and an independent probability-space calculation over two readers, five clarifications and ten draws. The repository checks compare the binary fixture to the historical method and reproduce 2,168 archived branch divergences to 13 decimal places across Llama and Qwen. They require the original checkout. These are CPU arithmetic checks. Generator fidelity, token alignment, NLI quality and realized clarification gains require separate measurement.
