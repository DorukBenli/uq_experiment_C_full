# Exploratory pre-reply cross-reader signals

This is a frozen candidate definition before examining the new study outcomes. These additional scores are exploratory and do not amend the existing primary test, rankings or inferential decision rule. `consensus.py` reads no files and performs no inference or fitting. `scores(rows, results_by_model, target)` returns a dictionary of per-row NumPy vectors; each result list must follow the input row order and have exactly matching canonical option IDs. All forward and reverse distributions are normalized within 1e−5 and averaged after canonical alignment, exactly as in the primary core. Both distributions' menu masses are validated. Realized T arms, gold facet, a2 and future turns are never inspected. Episode IDs are used only for validation; option IDs only resolve exact probability ties by the fixed lexical action rule, never as a numerical feature.

For target reader t, define `p_t` as its D_U forecast and `p_j` as each other reader's D_U forecast. The peers exclude t; `p_peer` is their equally weighted mean. `a_U`, `a_R`, `a_C` are the target's direct argmax actions, and `a_Y`, `a_N` its hypothetical literal-reply argmax actions. Target-reply channel `C_t` has yes/no/other rows for each option; `C_peer` is the equally weighted mean of the *other* readers' channels. Conditional distributions for R/C direct actions and Y/N are all obtained before seeing the actual response. Higher values are assigned higher asking priority.

| Name | Definition and interpretation |
|---|---|
| `peer_error` | `1 - p_peer[a_U]`; a peer-belief proxy for target direct error, not a calibrated probability of observed error. |
| `peer_entropy` | H(`p_peer`), in nats. |
| `cross_JS` | Generalized Jensen–Shannon divergence across all reader D_U distributions, `H(mean p) - mean H(p)`; disagreements rather than entropy of their consensus. |
| `pooled_entropy` | H(mean of target and peer D_U probabilities); includes both uncertainty shared by readers and disagreement. |
| `peer_action_disagreement` | Fraction of leave-target-out peer direct argmaxes different from `a_U`. |
| `peer_B` | `sum_j max_i(p_peer[i] C_t[i,j]) - max_i p_peer[i]`; hypothetical Bayes value under peer belief and the target's forecast channel. |
| `peer_G` | `sum_j p_peer[a_j] C_t[a_j,j] - p_peer[a_U]`, with actions (a_Y,a_N,a_U) for (yes,no,other); signed proxy for improvement of the *target's* actions under peer belief. |
| `peer_channel_B`, `peer_channel_G` | Same expressions using the mean leave-target-out channel `C_peer` instead of `C_t`. |
| `peer_worst_cue_error` | `max_{z∈{U,R,C}} (1-p_peer[a_z])`; conservative proxy when the direct prompt could change. |
| `peer_mean_cue_error` | Mean of the same three action-specific peer-error proxies. |

`peer_B` uses a peer-optimal baseline while `peer_G` uses the target's actual direct action as baseline. Thus G can exceed B and is not interpreted as Bayes value or a regret identity. Both are model-based thought experiments; they rely on unvalidated peer and reply forecasts, category coarsening, and matching of independently generated posterior and channel approximations. When models share training data and architecture, leave-target-out does not imply independent errors. Generalized JS and pooled entropy are intentionally distinct mathematical signals, not aliases. All pinned checkpoint names supplied under multiple recognized aliases are rejected, preventing accidental peer double weighting. If there is only one peer, some helper and peer features necessarily coincide; they are retained under their prespecified roles rather than dropped after examining values.

## Cheap helper variants

The 0.6B reader is the single helper for every other target. For the 0.6B target, the helper is 1.7B. Pinned experiment labels `q3_06` and `q3_17`, and full IDs containing `Qwen3-0.6B` or `Qwen3-1.7B`, are recognized. Duplicate aliases of any pinned checkpoint are errors; arbitrary unrecognized aliases cannot be identified automatically. If the required helper is unavailable, all helper-specific keys are omitted rather than silently substituting a different reader; callers must record that omission. At least one other reader is required for the peer ensemble. Helper fields are `helper_error`, `helper_entropy`, `helper_B`, `helper_G`, `helper_worst_cue_error`, and `helper_mean_cue_error`: replace `p_peer` in the matching peer expressions with the helper's D_U belief and retain target channel and target actions. These features require no helper reply channel.

## Data access and costs

Peer uncertainty and target-action disagreement require one D_U forward/reverse pass per additional reader. Peer/helper B and G additionally consume the target's existing per-option yes/no/other forecasts and target hypothetical Y/N reader calls. The two `peer_channel_*` variants also require per-option channel forecasts from each peer. The robustness scores need the target's R and C direct calls but no additional peer cue calls. These are auxiliary reader/model queries, not free priors or answers to the user, and are not comparable to target-only scores without disclosing that additional access. The module validates all supplied peer channels, since channel-ensemble features are part of the fixed set.

Six unit tests cover analytic B/G and helper values, leave-target-out behavior, self-helper fallback, canonical alignment and normalization, missing or duplicate helper names, validation failures, and invariance to changes in gold, observed replies and corrupted T arms. Run `python research/oracle-gap/analysis/test_consensus.py -v`. Test fixtures are synthetic; no actual study result files were opened to design, implement or validate these candidate scores. If results later become available, keep the same named features and compare on the existing topic-grouped evaluation without post hoc model or feature selection. No result here establishes improved allocation or generalization.
