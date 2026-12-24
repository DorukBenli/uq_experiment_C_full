# Round 1 independent review for EMNLP Main

```yaml
review_round: 1
verdict: REJECT_RETHINK
summary: >-
  For a forced-answer reader of a four-row temporal archive, repeating the
  question changes the observed accuracy gain from a scripted truthful reply.
  The locked Llama comparison is convincing in that setting. The result
  survives swaps and matching sensitivities, while the Qwen result depends
  sharply on which unresolved reply is used. Separately fitted predictors
  also give different allocations across the two wording regimes. The
  evidence supports a bounded measurement warning. It does not yet support
  a distinctive, consequential finding about how to evaluate clarification
  beyond the constructed task or how predictors respond to that measurement.
scores:
  significance: 2
  originality: 2
  methodological_soundness: 4
  experimental_rigor: 3
  reproducibility: 4
  clarity: 4
confidence: high
strengths:
  - >-
    A separate protocol fixes one confirmatory contrast before examining
    responses on 402 new source question IDs. The interventions and outcomes
    are paired, and uncertainty is estimated at the source-question level.
    From the archived rows and manifests, I verified complete matching and
    recomputed the primary contrast at 50.75 and 31.34 percentage points for
    Llama and Qwen. Both direction and magnitude survive the prespecified
    lexical sensitivity and two matching sensitivities.
  - >-
    The archive, scripts, registry and lock preserve unsuccessful runs,
    counterevidence, the numerical tie correction, and the chronology of
    development, confirmation and prediction. H1 failed to establish
    superiority, and the new test does not retroactively rescue it.
  - >-
    Separate direct, unresolved and truthful scores, a named unresolved
    reply, a generic reminder, and swapped bindings reveal when the headline
    contrast changes and how each arm contributes. This is stronger evidence
    than a single clarified-versus-unclarified accuracy difference.
issues:
  - id: R1-001
    severity: blocking
    category: novelty
    concern: >-
      The study applies known rereading and counterfactual reply evaluation
      ideas to one deliberately brittle task. The paired interaction on
      constant-answer cases is a distinct empirical question, but the paper
      has yet to establish that it exposes a material error in a clarification
      benchmark or changes a decision researchers or systems would make.
    evidence: >-
      literature-review.md, methodology.md and the saved SEA v1 text. SEA
      Appendix A gives zero-one Bayes value and Appendix I covers individual
      readers. Xu et al. and Leviathan et al. manipulate rereading. CIGAsk
      ablates replies for credit, CLEAT learns from paired action outcomes,
      and REVOIR and CIRCLECLAR cover reply utility and recoverable answers.
      The literature file documents different endpoints for those papers.
      The original H1 comparison is -2.78 pp [-5.16, 0.00] for Llama and
      -1.29 pp [-3.73, 0.63] for Qwen, per analysis/corrected.json.
    why_it_matters: >-
      The strong H2 contrast shows that an accuracy difference can move when
      an accuracy-improving instruction is added. The Main-level advance
      would be showing when a consequential comparison fails for this reason
      and how to recognize it. The existing formalism and predictor cannot
      independently carry the novelty claim.
    required_resolution: >-
      Rethink the central contribution as a measurement test with a concrete
      empirical consequence. Define an existing clarification evaluation
      decision or a clearly motivated alternative contrast and formulate a
      distinguishing prediction beyond a raw rereading effect. Confirm it
      with new data in a setting that removes the four-row temporal scaffold,
      or show a consequential discrepancy in an independent established
      clarification evaluation with its original comparison and outcome.
    acceptance_criterion: >-
      A locked evaluation in an independent relevant setting reports paired
      per-arm outcomes and shows a supported change in a specified label,
      ranking, or action conclusion under a control preserving the available
      task facts. The test must discriminate the proposed measurement failure
      from a generic change in answer accuracy. Specify the consequence and
      the comparator before inspecting results. A larger H2 estimate on more
      instances of the same template does not meet this criterion.
  - id: R1-002
    severity: major
    category: methodology
    concern: >-
      The intervention identifies a change in the full wording of the reply
      contrast. It does not identify a content-specific repair, a pure effect
      of knowing the year, or a general reduction in the value of asking.
      The active generic reminder was run only after the P reply.
    evidence: >-
      holdout/plan.md, holdout/runner.py and holdout/H2-*.json. For Llama, P
      increases by 38.81 pp while T decreases by 11.94 pp, both contributing
      to B. For Qwen, P increases by 45.77 pp and T increases by 14.43 pp.
      Naming both years in the unresolved user reply changes Qwen's same-answer
      B from 31.34 to 1.49 pp [-2.62, 5.72] and its pooled B to -0.06 pp
      [-2.36, 2.30]. Llama retains a large named-control contrast. A generic
      cue already raises P by 28.36 and 22.14 pp, respectively. Exact echo
      transitions describe observed outputs under two interventions.
    why_it_matters: >-
      Much of the apparent clarification gain can come from the particular
      unresolved turn. T can help even when no distinction between reference
      strings is needed. Its model-behavior effect is real for that prompt.
      Calling that effect spurious, identifying a mediator, or interpreting
      the gap change as a reason to ask less needs further evidence.
    required_resolution: >-
      For the bounded diagnosis, report the decomposed T, P, N and D
      contrasts together, including the inconclusive named-control result and
      per-arm effects. Existing files suffice. If the Main contribution
      depends on task wording specifically, collect new matched controls:
      cross a generic cue and a semantically equivalent task cue with each
      reply arm and counterbalance position or length where appropriate.
    acceptance_criterion: >-
      Every claim identifies the reply and suffix against which it is tested.
      A specificity claim additionally requires a prespecified paired
      difference between the task-cue and comparison-cue interactions, with
      the truthful and unresolved arms both observed, and uncertainty that
      supports the stated direction. Do not interpret exact-output transition
      counts as a causal mediator. An operational gap result can pass without
      making a specificity or mechanism claim.
  - id: R1-003
    severity: blocking
    category: analysis
    concern: >-
      The pooled alignment comparison is driven by the share of the budget
      assigned to cases where alignment is identically zero. It cannot show
      that the joint predictor is worse at selecting intent-aligned cases
      within the group where the outcomes can distinguish intents. The U/R
      comparison also changes labels, hidden features, fits and outcome
      distributions together.
    evidence: >-
      holdout/predict.py, holdout/predictions/contrasts.json and the archived
      per-state outputs and scores. In U at the pooled 50% budget, the joint
      G ranking gives 57.59% and 50.50% of selected mass to different-answer
      states, compared with JS at 87.44% and 85.45%. Among selected
      different-answer states, joint has higher point mean alignment than JS
      on both readers (41.95 vs 38.41 pp on Llama and 39.53 vs 28.13 pp on
      Qwen). Reranking at a separate 50% budget within different-answer states
      yields the same ordering at the point estimate (21.36 vs 20.83 and
      19.84 vs 17.51 pp allocated alignment). These are retrospective point
      checks under different conditioning, consistent with the reported
      lower pooled joint alignment. Freezing U rankings and scoring them on R
      outcomes gives 57.99% and 56.22% joint accuracy versus JS at 59.27%
      and 57.93%. The separately fitted R rankings give 60.45% and 58.80%.
    why_it_matters: >-
      Target choice does change the allocation. The present evidence does
      not show that the probe identifies response repair as a mechanism or
      fails to rank cases by intent alignment within a comparable population.
      A change in predictor margin can also reflect reduced oracle headroom.
    required_resolution: >-
      With existing data, cross-score frozen rankings on both wordings and
      show source-cluster intervals, allocated mass and alignment conditioned
      on answer agreement, plus random and oracle headroom for each contrast.
      If attributing change to the training target, also cross the U/R labels
      and features with identical training rows and ridge settings. Use a
      predictor fit to unresolved accuracy or echo risk to test the response
      repair explanation if it remains a scientific claim. New archived
      intervention outcomes are required to make this inferential rather
      than exploratory or to claim a causal repair mechanism.
    acceptance_criterion: >-
      The reported allocation change decomposes exactly into the alignment
      eligible share and the conditional alignment selected in that group,
      with paired uncertainty for any population-level claim. Any learned
      signal claim survives the stated conditional comparison against a
      matched simpler predictor and the U/R label-feature cross-check, with
      fixed comparisons verified on independently generated outcomes. A
      descriptive claim can instead report the pooled selection shift and
      acknowledge the conditional reversal and exploratory scope.
  - id: R1-004
    severity: major
    category: evaluation
    concern: >-
      The target is selecting which scripted unresolved turns are replaced
      with truthful replies. It is not a utility estimate for deciding when
      to ask versus answering or repairing the prompt without involving the
      user. Two explicit candidate years and two displayed answer strings
      also give the menu substantial input structure.
    evidence: >-
      holdout/runner.py and holdout/predict.py. AP + wG gives the unresolved
      second turn even to unselected states. The direct counterpart uses AD.
      holdout/predictions/contrasts.json and the updated ledger show that a
      direct-target joint predictor versus JS is only +0.87 pp [-0.40, 2.24]
      on Llama U and +0.59 pp [-0.37, 1.68] on Qwen R, while Qwen U has an
      encouraging positive direct result. Joint and the answer-agreement rule
      are essentially tied in the pooled repeated-wording gain estimates.
      A direct table lookup answers the explicit binding task.
    why_it_matters: >-
      An advantage against unsupervised JS on a fixed-budget reply replay
      does not establish a routing method or a practical gain from a user
      turn. A directly available prompt change or lookup can change what the
      decision needs to optimize.
    required_resolution: >-
      Keep the current results as diagnostics using existing assets. For a
      policy claim, use the existing direct and no-turn restatement responses
      as comparisons and evaluate a realistic ask/no-ask action with new data
      at matched cost and information access. Compare against equally
      supervised text, menu or confidence baselines as relevant, along with
      a feasible reply-value baseline if claiming policy superiority.
    acceptance_criterion: >-
      For each proposed operational benefit, document which turns, candidates
      and observations each action consumes. A policy advantage must be
      supported by paired end-task utility compared with feasible no-turn
      alternatives and strong budget-matched ask policies under stated
      assumptions about response and cost. Omitting deployment claims makes
      this extra interactive evidence unnecessary for the diagnostic alone.
  - id: R1-005
    severity: major
    category: evaluation
    concern: >-
      Exact string agreement is well-defined over the supplied archives but
      does not establish agreement of semantic answers or which clarification
      is needed in an ordinary dialogue. The two model runs share questions
      and scripts, and the catalogue pilot repeats the same structural
      choices on constructed inputs.
    evidence: >-
      holdout/data/manifest.json and situated.json, source ID
      -7757189852370426684, where the different strings are 'Ney York Cirty'
      and 'Ney York City'. The source median-date break classifies every
      original label and reverses on swaps. The swaps are valuable controls
      on the same questions, not a new source sample. transfer/protocol.md
      yields 142 selected states from 114 dialogue IDs, primarily hotels,
      with synthetic property requests and all clarifications scripted.
      The December 21 extract uses closed-book decoding and a loose matcher.
      Its underlying generations are unavailable in the study archive.
    why_it_matters: >-
      Selection and response scoring limit the interpretation to readable
      archive values, scripted intent and the tested checkpoints. Two answer
      strings can be semantically equivalent, while an exact date echo can
      be an observable format failure rather than a loss of knowledge. The
      present study cannot validate the historical E3 anomaly.
    required_resolution: >-
      For a semantic answer claim, obtain blinded judgments on an explicit
      sample of labels and disputed outputs, document alias handling and
      re-estimate with semantically valid labels. For a claim about ambiguity
      outside the scaffold, the new independent setting in R1-001 must include
      naturally occurring question/reply variation and reference answers
      grounded under each intended reading. Existing artifacts suffice to
      limit the statement to archive-string correctness.
    acceptance_criterion: >-
      Specify label provenance, what counts as an agreeing answer, who or
      what evaluated equivalence, and the uncertainty around disagreements.
      For broader claims, report the paired contrasts by validated agreement
      stratum and retain the different-answer and adverse cases. State the
      original pilot's mechanism as unverified unless its actual outputs are
      recovered and separately analyzed.
previous_issues: []
unsupported_claims:
  - S is superior to JS or introduces a new Bayes-risk principle.
  - >-
    The measured truthful-reply effect is a prompt-invariant amount of
    intent information, or has been identified as pure instruction repair.
  - >-
    The hidden readout isolates knowledge, uncertainty calibration, or intent
    alignment, or establishes a generally better ask policy.
  - >-
    The controlled open-book result explains the historical closed-book E3
    anomaly or generalizes to natural clarification dialogues.
remaining_risks:
  - >-
    Question-level intervals describe the selected cohort conditional on
    these checkpoints, scripts and, for H3, the fixed training sample. They
    do not account for training-sample variation or transport to other tasks.
  - >-
    The holdout is independent of the development set by source ID and
    normalized question text, with a heuristic lexical sensitivity. Prior E3
    overlap and model pretraining exposure remain unknown. These limits do
    not invalidate the paired scripted intervention.
  - >-
    Reproduction materials document pinned checkpoints and archived outputs.
    Saved arithmetic and hash verification are not independent decoding
    replications. The review directly checked the local SEA text and the
    supplied report. Other literature judgments rely on documented source
    sections and should not be used to assert exhaustive priority.
approval_rationale: null
```

H2 earns its narrow interpretation. The evidence supports an exact-match contrast for the specified model, task and prompts, with a useful counterexample to treating gain labels as invariant. It does not establish a general measurement failure in a consequential clarification evaluation. H3's pooled alignment penalty is consistent with spending more of a shared budget on cases that cannot score alignment, and Qwen's main gap reduction nearly disappears under an already available unresolved wording. These findings favor rethinking the contribution for Main. Clearer framing and the existing saved-data analyses could make a credible Findings-scale evaluation contribution, pending a separate review. They do not close the Main significance blocker without new evidence.
