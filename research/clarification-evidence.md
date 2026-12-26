# Development report · When does clarification actually help?

26 December 2026 · Section 5 of [the Dec 21 follow-up](../when-should-a-language-model-ask-again-followup-Dec21%20%281%29.pdf#page=9) · Repository at `96b4eea`

**Proceed with SEA on the existing data. Keep the dataset priority open for confirmation.** The archive is large enough to test how the model responds to evidence and wording. The main missing evidence is independent, naturally ambiguous requests where different intentions sometimes lead to the same correct answer. We also need genuine user replies and more cases in which a model can answer only one interpretation.

**Can we tell when the user's reply supplied needed information and when another turn simply helped the model answer the original question?** On 88 questions, direct-answer correctness changed with wording while all clarified answers stayed correct. That is enough to change whether asking looks useful.

**Next decision.** Review 100 of 420 candidate shared-answer questions from AmbigQA. Use the 63 existing development questions to check SEA under matched prompts. No sparse autoencoder training is needed for SEA.

## How far Section 5 is complete

| Requirement | Evidence in this repository | Remaining work |
|---|---|---|
| Several interpretations with separate correct answers, including shared answers | [SituatedQA](ask-again-uncertainty/holdout/data/README.md) has 63 development questions and a later set of 402. Each provides one same-answer pair of years and one different-answer pair. | The year pairs and dialogue are constructed. A chronological shortcut predicts the label in the source records. Keep the swapped bindings as a check and count the underlying question once. |
| Control over available evidence | All four record values were shown or hidden on the 63 questions. The 402-question study used visible records. | Cross visible, partly hidden and fully hidden evidence at scale. Hiding records cannot guarantee that a model lacks the fact. |
| Several hundred positive examples per relevant condition | The PDF had 22 different-answer states with both years known. In the later 402-question study Llama answered both truthful branches correctly on 274 different-answer pairs, Qwen on 171. | These are different protocols. The later numbers measure performance after a reply. Some conditions remain sparse, particularly when only one branch works. |
| Realistic replies | [MultiWOZ transfer](ask-again-uncertainty/transfer/protocol.md) has 71 same and 71 different cases with human dialogue openings. [ClariQ](clarification-results.md) has real exchanges. | The MultiWOZ requests for a property and the resolving replies were scripted. ClariQ concerns intent selection and lacks the same per-interpretation factual answers. |

**Development counts.** Each row below uses 402 distinct source questions with original wording and visible evidence. Repeated wording and artificial swaps add no independent questions. Llama is Llama 3.1 8B Instruct. Qwen is Qwen2.5 7B Instruct.

| Model | Correct answers across the two years | Both truthful replies correct | One correct | Neither correct | Asking improved accuracy over answering now |
|---|---|---:|---:|---:|---:|
| Llama | Same | 272 | 66 | 64 | 209 |
| Llama | Different | 274 | 77 | 51 | 334 |
| Qwen | Same | 180 | 71 | 151 | 158 |
| Qwen | Different | 171 | 95 | 136 | 251 |

A forced single answer can get at most one of two distinct answers right. If both truthful replies work, improvement is guaranteed in that condition. Those 274 cases give us a useful check on the experiment, but little evidence about which hard cases are fixable. Report the asymmetric cases separately. Never select the evaluation set using the model's eventual successes.

## What our SEA already shows

The earlier [allocation study](ask-again-uncertainty/analysis/summary.md) found no reliable advantage of the original single-model decision rule over Jensen–Shannon disagreement. The ensemble analysis below addresses a separate question about which source of uncertainty varies across conditions.

[SEA](https://arxiv.org/abs/2611.02956) separates uncertainty due to the missing intent (**specification**), disagreement between models after averaging over intent (**epistemic**) and uncertainty left inside each model after intent is supplied (**residual aleatoric**). The [existing implementation](ask-again-uncertainty/analysis/probes.py) uses two candidate answers, two supplied intentions and two equally weighted models. I reproduced five archived quantities on all 252 development states per evidence condition to within 1.2 × 10⁻¹⁶, then applied that calculation to the 402 source questions.

| Mean contribution in nats, visible records | Same answer | Different answers |
|---|---:|---:|
| Specification | 0.024 | 0.461 |
| Epistemic | 0.042 | 0.012 |
| Residual aleatoric | 0.203 | 0.205 |

The paired difference in specification was **+0.437 nats** (95% interval 0.418–0.456). Giving each of the 306 retained lexical clusters equal weight gave +0.459. On the 63 development questions the difference was +0.459 with records visible and +0.040 with all values hidden. The paired change was +0.419 [0.365, 0.469]. The answer options remained visible in the forecast task. SEA is sensitive to whether the model can use the supplied distinctions. This result does not establish that the model will benefit from a real follow-up.

### The most useful discrepancy

For same-answer pairs, a truthful reply tells us which year the user meant but leaves the correct answer unchanged. Repeating the original question before the final answer changed both the direct and clarified prompts. The separate A/B forecasts were fixed by the [runner](ask-again-uncertainty/holdout/runner.py).

| Same-answer questions | Asking helped with original wording | Asking helped with question repeated | Changed helpfulness label |
|---|---:|---:|---:|
| Llama | 209/402 | 73/402 | 166/402 |
| Qwen | 158/402 | 97/402 | 157/402 |

Llama's rate fell 33.8 percentage points [28.6, 39.3]. Of 214 questions where **both clarified answers stayed correct under both wordings**, 88 still switched classification. In 87 of those, repeating the question made the direct answer correct. In one it did the reverse. The analogous Qwen count was 76 of 171. This subset is selected after observing outputs and illustrates how the label changes. It gives no causal explanation of the internal mechanism.

An earlier [independent audit](ask-again-uncertainty/reviews/arms-audit.md) compared a truthful reply with an unresolved reply. For Qwen, the wording effect on that accuracy gap fell from 31.34 points to 1.49 when the unresolved reply named both years. The choice of comparison changes the conclusion. The existing SEA calculation never saw the altered wording, so this is a reason to improve the comparison before judging SEA.

## Which data to use next

| Priority | Dataset | Practical use and caveat |
|---|---|---|
| 1 | [AmbigQA full train](https://huggingface.co/datasets/sewon/ambig_qa/tree/e969d0132f4dd28c2939d55be34f1788c00ccfe7/full) | Screen natural questions with distinct readings and the same answer. Among 10,036 questions I excluded 45 by prior ID or exact normalized question text. **420** remaining questions had at least one pair of distinct rewrites with identical normalized answer sets. **4,559** had a pair with disjoint answer sets. These pools can overlap. |
| 2 | [CAmbigNQ / AskCQ](https://github.com/DongryeolLee96/AskCQ) | [5,653 ambiguous questions](https://aclanthology.org/2023.findings-emnlp.772/) with passages, alternatives and edited clarification questions. Use to test how we phrase the question we ask. Match AmbigQA IDs before splitting. The clarification question alone cannot tell us how a real user will respond. |
| 3 | [MultiWOZ 2.2](https://github.com/budzianowski/multiwoz/tree/master/data/MultiWOZ_2.2) and [catalogues](https://github.com/budzianowski/multiwoz/tree/master/db) | Build matched hotel pairs where an attribute such as parking agrees or differs. Have people with a privately assigned hotel answer naturally, including partial or uncertain replies. Label this as human role-play. The [original audit](../pipeline/pretoken-steering/reclarification/followup_audit/multiwoz-audit.md) found just 35 property targets in 24 openings. |
| 4 | [AmbigDocs train](https://huggingface.co/datasets/yoonsanglee/AmbigDocs/tree/19d318a5e6717f63b9b864aa804bc57f69e824df) | Use for controlled evidence removal and different-answer comparisons. Of 25,268 training rows, 25,260 had a pair of distinct titles and different normalized answers. Zero had a qualifying same-string pair. It cannot fill the shared-answer gap as released. |
| Later | [SituatedQA](https://github.com/mikejqzhang/SituatedQA) and [ClariQ](https://github.com/aliannejadi/ClariQ) | Keep the exposed temporal examples for debugging. Reserve fresh, non-overlapping human topics for downstream replay on mistakes a reply can fix. |

**First data decision.** Have two reviewers independently inspect 100 randomly selected questions from the 420, blinded to model results. Require two genuinely different plausible intentions, independent evidence for each answer, compatible answer granularity and no paraphrase duplicates. Adjudicate disagreements. At least 71.4% of all 420 would have to qualify to reach 300 usable questions even before entity deduplication or model errors. If yield is low, prioritize the catalogue collection. Even 300 valid questions cannot guarantee 300 positive outcomes.

Counts above refer to questions with a qualifying pair, grouped within a single annotation for AmbigQA. Strings were normalized with Unicode NFKC, case folding and whitespace collapse. String equality can conceal distinct entities and disjoint aliases can denote the same answer. Group by question, entity, document and paraphrase family across sources before any split. Keep reviewed pilot families out of confirmation.

## One SEA experiment to run next

**Primary test.** When the correct answer changes with intent, does a truthful clarification improve factual accuracy over an equally specific reply that supplies no new information? Does that advantage survive a reminder of the original task?

1. **Hold facts fixed.** For each request, define two interpretations and independently verified answers. Cross same versus different answers with both evidence records visible, only the first visible, only the second visible or neither visible. Randomize names, dates, candidate order and record positions. Use distractors so the missing answer cannot be deduced by elimination. Track whether each interpretation is answerable in a separate single-intent check.
2. **Separate the interventions.** Compare answering immediately, asking and receiving a reply naming both candidates, and asking and receiving the true candidate. Add a wrong-candidate reply as a diagnostic. Run each with the original wording, exact question repetition and a length-matched generic reminder. Keep the instruction in the same position for every arm. Report improved, unchanged and harmed counts as well as paired accuracy differences.
3. **Match SEA to the task.** Recompute each model's forecasts for each wording using the same dialogue history as generation. Before seeing the actual reply, simulate both possible replies. First use the supplied alternatives. Then remove the answer menu, sample free answers and group equivalent answers in one shared partition across models and intents. Keep refusals and off-topic answers visible. Finally generate plausible intents without access to gold labels and measure how often the real intent is missing. This separates failures of intent generation from failures of answer generation.
4. **Test the three components separately.** Check whether specification tracks the benefit of truthful information after the named unresolved control. Test whether residual uncertainty tracks errors that remain after clarification. Check whether model disagreement changes when evidence is supplied. Two different models provide a limited approximation to epistemic uncertainty. Repeat sampling with several seeds and report each model separately.
5. **Make a decision.** At the same 50% question budget compare SEA with random selection, ordinary output entropy, Jensen–Shannon disagreement, probability of asking and character TF-IDF. For two equally likely intents and one model, log-loss specification already equals Jensen–Shannon disagreement. Treat this equality as a sanity check. Report the result within each answer type, include harms and resample independent families. Only advance a policy if its advantage survives both reminder controls and an independent domain.

**Stop condition.** If a generic reminder gives the same benefit as receiving the user's intention on shared-answer cases, report that as sensitivity to prompting. A compelling result would be extra benefit from the truthful reply specifically on different-answer cases, robust to reminders and supported by the available evidence. Hidden representations become useful if they explain remaining failures among cases matched on output probabilities and SEA. No standalone score is proposed.

## Evidence and scope

For reproducibility, the two answer orders are realigned and averaged. For each model, average the two conditional answer distributions, then take the entropy of that mixture. Its excess over the mean conditional entropy gives specification for that model. Averaging this excess gives the reported specification term. Residual is the mean conditional entropy. Epistemic is the entropy of the grand mixture minus the mean of the two models' mixture entropies. Logs are natural. The reply actually received and the correctness labels stay outside these calculations.

The original Dec 21 generation file remains [unavailable in the project audit](ask-again-uncertainty/decisions.md). The later open-book data cannot explain the original closed-book anomaly. The repository has Qwen results, lexical controls and supervised comparisons. The free-answer SEA experiment, remaining Section 5 baselines including INTENT-SIM, CO-SemEnt and a semantic entropy probe, and independent fixable-error replay remain open. Repeated cross-validation partitions do not count as independent generation runs.

The new calculations are retrospective. For each question I compared the average correctness of the two truthful branches against that of one direct answer evaluated against both keys. A strictly positive difference means asking helped. Match rules require a nonempty exact normalized answer without a question mark. The original study also measured other comparisons. The source-only analysis excludes artificial swaps. Intervals are 95% paired percentile bootstrap intervals over 10,000 question resamples with seed 261226. The [archive manifests](ask-again-uncertainty/holdout/H2-llama.json) and [Qwen counterpart](ask-again-uncertainty/holdout/H2-qwen.json) matched both sets of output hashes. No new model generations, training or Colab edits were made for this report.

## Research notes

Search window 26 Dec 2021 through 26 Dec 2026. I searched arXiv, ACL Anthology, Semantic Scholar and the web for clarification value under SEA, datasets separating ambiguity from useful clarification, and evidence in hidden states beyond output probabilities. From 11 shortlisted papers I kept eight based on direct relevance. Comparable citation counts were unavailable. Three papers on sparse probing, SAE training and correctness features were set aside when the scope narrowed to SEA.

### Specification-Aware Predictive Uncertainty Decomposition

[Roman Vashurin et al., arXiv 2026, v1](https://arxiv.org/abs/2611.02956). The authors separate predictive risk by varying interpretations and model parameters over a shared semantic answer space. In Table 1 the heterogeneous ensemble's specification AUROC is 0.7873 on CoQAR-U and 0.6017 on AmbigQA for underspecification. Generated interpretations and ensembles approximate unknown distributions. Detecting an ambiguous input and establishing an accuracy gain from asking are different outcomes.

### Decomposing Uncertainty for Large Language Models through Input Clarification Ensembling

[Bairu Hou et al., ICML 2024](https://arxiv.org/abs/2311.08718). They generate clarifications and estimate uncertainty from variation across answers. On AmbigQA, Table 2 reports ambiguity AUROC of 71.7 with GPT clarifications and 89.8 with gold disambiguations, on a 100-point scale. Implicit ambiguity is difficult to recover. Compare supplied and generated intents separately.

### What Is a Clarification? Estimating Model-Dependent Input Ambiguity

[Jingqin Tang et al., NeurIPS LP4FM workshop 2026](https://arxiv.org/abs/2610.20052). CIRCLECLAR checks whether answers can be recovered through clarifications. On AmbigQA-HQ with Qwen3-4B, set F1 is 60.02 versus 39.23 for ICE. The initial candidates limit recall and sets omit intent frequencies. This motivates checking what each model can actually answer.

### Asking Clarification Questions to Handle Ambiguity in Open-Domain QA

[Dongryeol Lee et al., Findings of EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.772/). CAmbigNQ connects ambiguous questions to retrieved passages and machine-drafted, human-edited clarifications. The paper reports F1 values of 61.3 for ambiguity detection, 25.1 for question generation and 40.5 for clarification-based answering. Errors can propagate between stages. The collection does not measure spontaneous replies to our questions.

### AmbigDocs: Reasoning across Documents on Different Entities under the Same Name

[Yoonsang Lee, Xi Ye and Eunsol Choi, arXiv 2024](https://arxiv.org/abs/2404.12447). The paper constructs ambiguous requests about names shared by different entities in Wikipedia. With few-shot examples, GPT-4 and Mistral-7B provided complete answers to 58% and 43% of questions, respectively. Supplying evidence still leaves failures of multi-document reasoning. A complete answer covering all entities differs from choosing one intended entity.

### Knowing When Not to Answer: Cross-Domain and Multi-Turn Generalization of Latent Underspecification Signals

[Jerzy Kamiński et al., arXiv 2026](https://arxiv.org/abs/2610.08413). The study tests hidden-state probes across six models and turn-specific answerability in 423 conversations. TF-IDF reaches 0.94 AUROC on both SelfAware and KUQ because question sources differ. A strong probe can reflect data construction. Preserve matched language across conditions.

### Interpretable Uncertainty for Adaptive Retrieval and Reasoning in Question Answering

[Ritajit Dey, Iadh Ounis and Graham McDonald, SIGIR workshop 2026](https://arxiv.org/abs/2607.07380). The authors propose separating missing knowledge from conflicting evidence. Preliminary NQ retrieval with Llama-2-7B-chat improved over the model alone by 5.9% with semantic entropy and 4.7% with WEPR. The proposed two hidden probes still require validation. Retrieval and clarification address different missing information.

### Sparse Neurons Carry Strong Signals of Question Ambiguity in LLMs

[Zhuoxuan Zhang et al., EMNLP 2025](https://arxiv.org/abs/2509.13664). Linear probes and neuron interventions investigate ambiguity representations. Llama 3.1 8B macro accuracy was 90.65% on AmbigQA and 95.40% on SituatedQA for ambiguity classification. That label leaves open whether an actual answer improves.

**Synthesis.** SEA and clarification ensembles provide the direct baselines. The data studies show why generating the right alternatives and using evidence need separate checks. The probe studies give strong reasons to control vocabulary and data source. The open question here is whether the advantage of true information survives a fair comparison with an equally helpful reminder.
