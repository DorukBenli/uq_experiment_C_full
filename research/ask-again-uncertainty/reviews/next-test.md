# Proposed independent test of a change in ranking

**Design only.** This test has not run. Finalize the data manifest, sample size, model and prompt hashes, and analysis code before observing any new outcomes. Existing ClariQ results are development evidence.

## Decision

In an intent-identification replay with human requests and clarifications, does changing the no-ask prompt reverse which of two fixed rankings delivers higher accuracy at the same question budget? The intervention repeats only the already visible request. The consequential prediction concerns the choice of ranking. A mean accuracy change by itself fails the test.

## Materials

* Use untouched topics from a natural multi-turn intent dataset with verified references and human replies. Keep the original [ClariQ facet replay](../../clarification-results.md) as a development comparison. It is a project-specific task. Exclude overlapping topics and near duplicate requests using a frozen text audit. Keep both resolving and unresolved exchanges, including harms.
* Validate the gold intent, equivalence of the repeated request, and ambiguous responses independently of reader outputs. Use two blinded assessors, a prespecified disagreement process and an explicit excluded-case log. Report agreement and sensitivity to disputed labels. Freeze a sample size based on a topic-level precision calculation on separate development data.
* Use one pinned reader for the primary analysis, for example the existing Llama checkpoint, and Qwen as a replication. Preserve the complete dialogue and existing goal set, scoring both menu orders. Compute original Bayes gain and entropy from pre-reply inputs only, before revealing the held-out reply. Retain all outcome strings, scores, resource use and templates.
* Follow the earlier equal-cost 50% within-topic budget with fractional ties. For each action collect three final cues, the original, the exact request repeated, and a generic reminder matched for length and placement. Cross all three with direct answer D and answering after the logged clarification T. Hold the authorized facts fixed. Archive the exact text, including any counterbalancing rule.

## Primary analysis

Let wB and wH be the two fixed allocation weights and z index the direct-response cue. Average within each topic and weight topics equally. Keep the truthful outcome under the original cue in both policies.

    M(z) = mean_topic mean_case [(wB − wH) × (T_original − D_z)]
    M(repeat) − M(original) = mean_topic mean_case [(wB − wH) × (D_original − D_repeat)]

Because both rankings receive the same budget in every topic, a uniform improvement within a topic cancels exactly. A change in M must involve differential outcomes on cases where selection differs. Compare the two margins and their paired change on the same topics. Lock the test and resampling code before collecting outcomes. Use 10,000 paired whole-topic resamples. Construct simultaneous bounds for these three comparisons by using the 0.00833 and 0.99167 quantiles for each.

Require opposite signs on the two margins with both bounds excluding zero, plus a supported paired change, before claiming a reversal. Otherwise report the signed change and uncertainty, including a null or opposite result. A claim specific to the repeated request also requires the corresponding comparison against the generic cue, with multiplicity addressed before testing. Report all six cue-by-action means, random and oracle headroom, the proportion of unlike selections, both menu orders and the fully crossed truthful-versus-direct interactions. The recorded-reply assumption limits the finding to replay. A claim about user utility additionally requires a separately justified interaction cost and observations under the proposed policy.
