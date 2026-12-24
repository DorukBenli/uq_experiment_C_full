# Round 2 independent review for EMNLP Main

```yaml
review_round: 2
verdict: REJECT_RETHINK
summary: >-
  This study evaluates fixed-budget routing on a closed-menu replay of
  ClariQ. The locked test asks whether a repeated direct-answer cue
  reverses the ordering of a coarse reply-channel score and entropy.
  No tested reader shows the predicted point reversal. The primary
  difference in margins is inconclusive. An exploratory extension
  quantifies the extra hindsight accuracy available when a fixed turn
  budget may buy two follow-ups for some cases. That increase is real
  on the recorded outcomes. The evidence for selecting those cases
  before the replies arrive is weaker and comes from the same topics.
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
    The locked test has a clear decision consequence and clean paired
    intervention. It holds the allocations and after-reply outcomes
    fixed, crosses both action prompts with three cues, and preserves the
    distinction between simultaneous primary intervals and secondary
    intervals. The study reports the failed prediction plainly.
  - >-
    I independently recovered Qwen3-4B's three locked estimates from
    raw probability vectors. I ran the archived checks for all nine
    action pairs across six readers and verified 63 files from seven
    exports and the recorded input and code digests. The cohort script
    recovers 450 episodes, 51 topics, 427 visible histories, and 449
    complete third turns. The independent third-turn checker recovered
    the outcomes, linear-program objectives and paired intervals for
    all six readers. These are offline checks of the saved inference.
  - >-
    The depth analysis charges two turns for the two-turn outcome, retains
    harmful transitions, evaluates the same 449 cases under both action
    sets, and distinguishes the effect of underspending from the effect
    of expanding the action set. The history bound, matched-spend
    comparisons and scope disclosures materially improve the evaluation.
  - >-
    The ridge analysis holds out topics, separates preprocessing from
    evaluation labels, preserves the cheaper hidden-only and text
    controls, and reports negative and adverse results. The shared
    first-stage entropy sensitivity addresses the identified numerical
    split in the retrospective adaptive comparator.
issues:
  - id: R2-001
    severity: blocking
    category: novelty
    concern: >-
      The locked comparison establishes neither the proposed consequential
      evaluation failure nor a practically informative invariance result.
      The tested reply-channel score has such a large zero plateau that
      the primary comparison mostly contrasts informative entropy ranking
      with uniform selection among tied cases.
    evidence: >-
      In study/figures/table-2.csv and the independently checked raw
      Qwen3-4B outputs, B minus H is -1.49 pp [-3.34, 0.29] under U and
      -2.43 [-4.56, -0.43] under R. The change is -0.95 [-2.49, 0.30].
      R lowers direct accuracy from 82.80% to 78.04% while 20.37% of
      allocation mass would move from one ranking to the other. This
      confirms a real wording perturbation. No reader reverses the
      point ordering. Llama has an exploratory negative margin change,
      with the same winner. Qwen3-4B assigns B=0 to 415 of 450 cases.
      In the original cue condition the already specified B-then-H
      ranking lies within -0.18 to +0.07 pp of H across the six readers,
      per study/main/*.json. The earlier clarification-results.md
      already reports the zero plateau and entropy advantage for the
      same ClariQ cohort with two earlier readers.
    why_it_matters: >-
      The prior Main rationale was a change in a specified evaluation
      conclusion on an independent setting. The available result
      puts bounds on a specific margin in a known replay. It neither
      broadly falsifies the possibility of reversals nor establishes
      that a method would be selected incorrectly under another
      evaluation, and the B tie control substantially narrows the
      interpretation of the apparent weakness of value-of-information.
    required_resolution: >-
      Existing evidence suffices to report this as a failed prospective
      test and to quantify dependence on how B ties are handled. A Main
      contribution centered on prompt sensitivity needs new evidence.
      Define a consequential comparison, including a competitive
      pre-reply comparator with an informative ordering, before accessing
      outcomes for disjoint topics in a relevant evaluation. Preserve
      the original negative test. A different hypothesis about ranking
      stability would need a prespecified, decision-relevant tolerance.
    acceptance_criterion: >-
      A fresh, prospectively locked evaluation supports the stated
      decision consequence through paired arm results and adequate
      precision relative to the specified effect or equivalence margin.
      The conclusion survives the named active cue control and the
      prespecified treatment of score ties. More models on the same
      archive or more retrospective cue combinations do not provide
      that confirmation.
  - id: R2-002
    severity: blocking
    category: novelty
    concern: >-
      The depth pivot measures an interpretable empirical upper bound.
      The nested hindsight result and the uncertain feasible-policy
      improvement do not yet amount to a distinctive finding about
      budgeted depth for Main.
    evidence: >-
      The independently verified 4B episode bound rises from 94.30%
      to 97.56%, +3.27 pp [1.90, 4.82], and its history counterpart
      rises from 93.75% to 96.47%. On these binary endpoints, after
      funding one-turn repairs the episode-oracle increment is just
      the mass of affordable initially wrong, still wrong after one
      turn, correct after two cases. I count 19 such cases across
      16 topics for 4B. The exact-spend joint improvement is +1.29 pp
      [-0.35, 3.24]. With shared initial entropy the adaptive control
      reaches 91.11%, +0.84 pp [-0.03, 1.80] over the matched static
      control, and -1.31 [-3.07, 0.35] against exact-spend joint.
      See study/turns/{turns,depth,adaptive}.json and the per-case
      allocation file. The literature packets identify RegretBench
      and REVOIR as precedents for sequential reference comparisons
      and effort-aware asking, and SEA, CLEAT and the multi-arm Qini
      literature as precedents for key value and allocation ideas.
      The specific breadth-versus-depth calculation on full logged
      prefixes is a distinct empirical application. The summaries
      do not establish the novelty of the solver or objective.
    why_it_matters: >-
      Optimizing a larger set of known endpoints can only improve the
      hindsight optimum. A positive interval for its magnitude documents
      repair opportunities in this cohort. It does not establish that
      an allocator can find them or that the pattern changes a benchmark
      recommendation. The ridge fits test standard supervised
      prediction of two gains from the same features. The best-supported new claim
      remains a bounded descriptive result.
    required_resolution: >-
      If depth replaces prompt reversal as the Main contribution, lock
      an independently falsifiable depth claim and test it on new
      topics or an independent task. A policy paper needs a competitive
      static plan and a strong adaptive stopping policy with matched
      spend. A measurement paper instead needs to show that a specified
      common evaluation or reference rule yields a materially different
      substantive conclusion, and explain why. Existing outputs can
      decompose concentration, gap and counterexamples and support
      design choices for either route. Directly verify the relevant
      comparisons with the closest papers before assigning priority.
    acceptance_criterion: >-
      The independent test supports a prespecified, decision-relevant
      contrast at matched user-turn budgets and with documented inference
      budgets. A policy claim requires end-task gains against feasible
      comparators. A measurement claim requires a replicated diagnosis
      beyond the fact that a nested hindsight ceiling increases. An
      independently supported negative result could meet this criterion
      if it rules out a material possibility raised by prior work.
  - id: R2-003
    severity: major
    category: evaluation
    concern: >-
      The supplied facet menu, question proposals, uninterrupted logged
      trajectories and exact facet key define a defensible replay
      endpoint. They leave important alternative explanations for a
      substantive interpretation of the depth gains.
    evidence: >-
      The 450 rows are a previously studied sample of human role-play
      exchanges with only 51 topics and 2-8 supplied facets, selected by
      fixed exclusions. The route sees the logged second question as a
      candidate before committing. D omits it and T includes both the
      question and the reply. The full runs contain a Q-only reader view.
      T3 adds both the third question and its linked reply on the logged
      path. There is no independent semantic adjudication, third-question
      ablation, measured reply availability or observed cost beyond turn
      count. The original ClariQ task included downstream retrieval.
    why_it_matters: >-
      Questions can themselves supply semantic cues. Additional text
      and prompt structure can change the reader's choice even when
      the user's new information is weak. Assigned-facet correctness can
      disagree with what the transcript supports. Per-topic fractional
      budget accounting assumes access to a topic batch and constrains
      expected spend. It does not represent an online interruption limit.
    required_resolution: >-
      Preserve the strict replay claim with the present artifacts.
      Existing saved Q outcomes support a second-question-only contrast
      if interpreting reply credit. If the new contribution depends on
      what the third reply adds, measure a third-question-only view on
      the same paired histories and assess a blinded sample of cases
      driving the result. Claims about actual user value or answering
      performance require independent grounded end-task outcomes and
      evidence about continuation or measured costs for that intended
      setting.
    acceptance_criterion: >-
      Match each claim to its recorded information set and measured
      endpoint. A strict replay result may retain the original key.
      Claims about semantically useful new reply content, real users,
      generated questions, or retrieval effects need direct evidence
      for that outcome and an uncertainty analysis.
  - id: R2-004
    severity: major
    category: analysis
    concern: >-
      The supervised depth gains and cross-reader patterns are suggestive
      conditional estimates. They cannot identify a stable advantage of
      the predictor, its feature combination or the tested policy class.
    evidence: >-
      The one-turn Qwen3-4B joint improvement over H is +0.43 pp
      [-1.63, 2.25]. All six joint point estimates exceed H and all
      six intervals include zero. For expanded depth, only Qwen3-8B and
      Qwen2.5-7B have individual unadjusted gain intervals excluding
      zero. The five-fold check reuses the same cases and topics, with
      4B estimates from -0.34 to +1.34 pp. The bootstrap holds fitted
      scores fixed under heavily overlapping leave-one-topic-out
      training sets. For 4B hidden alone edges out joint by +0.71 pp
      [-0.62, 2.15] in the at-most analysis. Entropy costs two reader
      orientations, hidden alone can use those same passes, and joint
      uses six paired views plus two channel calls per facet. The
      adaptive entropy rule is one heuristic with one first-stage rule.
    why_it_matters: >-
      The rankings are evaluated out of topic and the paired intervals
      are meaningful for those saved rankings. Reader correlation, model
      and diagnostic selection, and omitted fit variability limit
      inference about future trained policies. Equal user turns alone
      leave a meaningful compute difference between feasible selectors.
    required_resolution: >-
      With existing outputs, present the full comparison set, actual
      inference access, fixed-score interpretation and matched-spend
      estimates. Use a cheap hidden-only or risk baseline and a matched
      adaptive incremental-gain comparator when motivating a policy
      advantage. A claim about transferable improvement needs new
      prospective test topics scored after complete method and baseline
      selection. An independent test with a frozen fit estimates the
      performance of that fit. A claim about the learner across
      training samples needs uncertainty that also covers refitting.
    acceptance_criterion: >-
      Scope descriptive results to the fixed scores. For general policy
      claims, a locked comparison demonstrates a material advantage
      against the stipulated stronger baselines with uncertainty
      appropriate to the claim and any model or comparator selection.
  - id: R2-005
    severity: minor
    category: analysis
    concern: >-
      A numerical history-consistency sensitivity is supplied for the
      original endpoint and the adaptive first stage. The primary
      three-contrast table still uses raw per-episode H and B.
    evidence: >-
      In study/main/q3_4.csv, weight_H and weight_B each differ
      within one exact visible-history group. The shared-score UU
      results remain close to raw outcomes, about 90.64% versus
      90.66% for H and 89.25% versus 89.17% for B. The newly added
      history_shared_initial fields in study/turns/adaptive.json
      explicitly verify equal first-stage selection probabilities and
      leave the substantive adaptive interpretation unchanged.
    why_it_matters: >-
      The locked primary estimates remain valid for the specified raw
      replay. Raw arithmetic differences within repeated inputs limit
      their interpretation as a policy based solely on observed history.
    required_resolution: >-
      Preserve the raw primary table and add the archived-data sensitivity
      for all three primary contrasts using shared histories. Promote the
      shared-initial adaptive results into the central evidence packet or
      point the reader to them where discussing feasibility.
    acceptance_criterion: >-
      Shared input histories receive equal initial selection probabilities
      and all sensitivity choices and resulting margins are visible.
      This requires reanalysis only.
  - id: R2-006
    severity: minor
    category: reproducibility
    concern: >-
      Offline verification is strong within the workspace. The public
      artifact and its dependencies are not yet specified end to end.
    evidence: >-
      experiments/replay.py --check verifies hashes and main estimates.
      Its --out path rebuilds the original figures and depth table. The
      retrospective controls use separate entry points. The independent
      checkers reference the earlier replay data path, and the README
      states that the portable notebook embeds source records while
      advising readers to check redistribution terms.
    why_it_matters: >-
      Other readers should be able to reproduce all headline tables from
      permitted inputs and understand what requires the pinned GPU
      environment. Local availability does not settle data distribution.
    required_resolution: >-
      Document commands for the complete reported analysis and verify
      them using the intended artifact layout. Check upstream terms for
      the human-authored records and ship retrieval instructions if
      redistribution is unavailable. Continue to distinguish checksum and
      offline reanalysis checks from independent inference replication.
    acceptance_criterion: >-
      The release instructions identify each required input, source terms,
      environment and command. Every main value and retrospective
      sensitivity is reconstructible from authorized records and scores.
previous_issues:
  - id: R1-001
    status: unresolved
    justification: >-
      The new setting removes the temporal scaffold and tests a specified
      allocation decision, but the reversal fails and the ClariQ topics
      were studied earlier. The depth result does not replace the missing
      Main-level consequence. See R2-001 and R2-002.
  - id: R1-002
    status: resolved_for_bounded_claim
    justification: >-
      The direct and reply cue crossing supplies the missing generic arm
      for the new test. For the primary reader, repeat versus generic
      changes the ranking margin by -0.70 pp [-1.97, 0.37] and the
      crossed arm interaction by +1.86 [-0.34, 4.42], using the planned
      97.5% intervals. Position matching leaves wording and length
      coupled. No mechanism is established for either study.
  - id: R1-003
    status: resolved_by_scope
    justification: >-
      The study abandons the pooled alignment and repair interpretation.
      It verifies frozen rankings on alternate endpoints and reports
      fallback-specific headroom. The new predictor targets signed
      assigned-facet correctness, without an internal-signal claim.
  - id: R1-004
    status: resolved_for_replay_only
    justification: >-
      Unselected cases use a genuine direct D action, and the depth
      comparison charges cumulative turns with a matched-spend check.
      The data do not establish deployment benefit. See R2-003 and R2-004.
  - id: R1-005
    status: resolved_for_literal_endpoint_only
    justification: >-
      The facet key has documented provenance, archives and joins. The
      temporal pilot mechanism remains unverified and outside the new
      claims. The semantic endpoint and role-play limits remain relevant
      to any broader conclusion. See R2-003.
unsupported_claims:
  - The direct-answer cue reliably reverses the locked policy ordering.
  - Failure to detect the reversal establishes practically equivalent margins across cues.
  - The coarse B comparison rules out value-based or adaptive clarification.
  - The learned allocation reliably beats entropy, identifies a useful internal signal, or justifies the additional inference cost.
  - The hindsight expansion demonstrates an implementable two-turn benefit or measures real users' costs or satisfaction.
  - The fixed-facet replay measures official ClariQ retrieval, validates other tasks, or establishes a scaling law.
remaining_risks:
  - >-
    The model outputs are new measurements on known data. The readers
    share potentially overlapping pretraining and the same held-out
    topics. The strict topic checks do not eliminate paraphrases or
    pretraining exposure.
  - >-
    The exact history bound remains an in-sample optimum and can exploit
    realized label and reader variation. Its difference from the episode
    bound isolates one information constraint within the logged batch.
  - >-
    Literature appraisal used the supplied source notes and the available
    local SEA text. No independent exhaustive priority search or remote
    GPU rerun was conducted for this review.
approval_rationale: null
```

The recorded evidence supports two narrow findings. The prescribed cue failed to reverse the priority ordering on the ClariQ replay. The additional action raises the hindsight ceiling materially on those recorded trajectories. The second finding is worth reporting alongside the fixed-budget forecast and its uncertainty. It leaves open whether feasible selectors can capture enough of the extra headroom to change a decision. I would reconsider a depth paper with a prospectively specified result on independent evidence, or a measurement paper that independently demonstrates a consequential change in a benchmark conclusion. The archived data suffice for the reported diagnostics and the remaining replay checks.
