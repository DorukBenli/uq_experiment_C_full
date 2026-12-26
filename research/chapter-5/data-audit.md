# Chapter 5 data audit

**Frozen before any study predictions, December 26, 2026.** [Colab verification](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=bZHKZY0tsfa5) · [Manifest](data/manifest.json) · [Section 5 plan](../chapter-5-research-plan.md)

**Decision.** The controlled study can proceed. It has known record values, genuinely different readings, real instances in which those readings have the same answer, and explicit controls for missing evidence. There is no basis for claiming several hundred *fixable mistakes* in every slice. The available question groups cap some slices below 300 even if every group contains a positive. The reader's performance determines how many are actually fixable. Only ClariQ supplies recorded replies to the clarification of interest.

## Dataset size in ordinary terms

There are **1,950 main requests in 1,805 groups**. Of those, 329 requests in 184 groups are used for development. The 1,621 held-out requests contribute 1,621 groups. Adding diagnostic data gives 2,122 original requests in 1,911 groups. A separate ClariQ replay has 450 exchanges on 51 topics.

* The 465 time questions give **254 groups**. For example, “who has most assists in premier league history” and “who has the most assists in premier league” belong together. Grouping links similar wording (sequence similarity ≥0.80), identical normalized answer vocabularies and reviewed timeline links, including transitively linked questions. It can deliberately merge different facts.
* One search context and three matched venues count together. This gives **339 SGD and 36 MultiWOZ groups**. Each search tests an equal-value and a different-value comparison.
* Springfield in Minnesota, New Jersey, Pennsylvania and South Dakota is **one of 966 place-name groups**. All pairings, identity conditions and masks remain together. The 966 names use one question template, so this is a stress test of evidence reading rather than 966 distinct natural ways of asking for help.
* The natural question and its two rewrites count once in **316 AmbigQA groups**.

These counts describe content and split units, not 1,911 independent studies. Geography provides just over half of the groups, so each source is reported separately.

## What counts once

One family is the smallest grouping we use for splitting or resampling. A record pair, another wording, a different order, a repeat seed and a visibility change never become additional independent families. Some families contain associated requests, so even family counts are an upper bound on independence.

| Cohort and role | Families | Source requests | Shared / different pairs per view | Evidence | What is real |
|---|---:|---:|---:|---|---|
| Screened SituatedQA, fit and validate | 184 | 329 | 1,316 / 1,316 | Four masks | Historical annotations, plus three artificial binding controls |
| Other SituatedQA, sensitivity only | 93 | 136 | 544 / 544 | Four masks | Flagged readings, kept out of the primary fit |
| MultiWOZ, diagnostic | 36 | 36 | 36 / 36 | Four masks | Role-play context and catalogue properties. Previously displayed venues |
| Schema-Guided Dialogue, venue transfer | 339 | 339 | 339 / 339 | Four masks | Search contexts and returned venue attributes. Scripted private request |
| GeoNames, two zones with two towns each | 370 | 370 | 740 / 740 | Four masks | Four distinct locations per name. Scripted request and response |
| GeoNames, three-town comparison | 596 | 596 | 596 / 596 | Four masks | Three distinct locations per name. Scripted request and response |
| AmbigQA, closed-book transfer | 316 | 316 | 82 / 234 | None | Original question, human rewrites and answer annotations |
| ClariQ, separate replay | 51 topics | 450 exchanges | Different target | Recorded exchange | User answers to follow-ups and a designated facet |

Screened and flagged time questions share 23 groups. The full time archive has 254 groups. Venue and geographic rows appear again with anonymous listing labels, with the same underlying records and families. Do not sum these repeated views. The QA lock covers **1,911 distinct families, 4,393 unique location IDs, 10,880 base comparisons and 42,572 evidence views**. They yield 31,530 distinct direct inputs. The seven arms combined give 217,455 unique chats. ClariQ is separate.

## Why the initial sources needed repair

**Time.** The 63 earlier and 402 subsequent [SituatedQA](https://github.com/mikejqzhang/SituatedQA/tree/1ef854512fe0f692ca55f92ff2feedf3d7612eda) questions exhaust the prior balanced four-year design. All were exposed and 18 linked families span the two batches. Two annotation-level AI reviews flagged 25 clear defects and 136 under a broader standard. The 25 are a subset of the 136. The reviewers used different thresholds and discussed three examples in advance. The conservative primary set has 329 source questions. Five whole-family folds contain 66, 66, 65, 66 and 66 screened questions. The largest retained component has 44 questions, so use whole-family intervals and show equal-family sensitivities. [Rebuild and exclusions](data/temporal-audit.json) · [Broader review](data/temporal_coordinator.json)

**Venue choices.** Earlier runs displayed all 33 hotels and 110 restaurants from [MultiWOZ 2.2](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b). A new dialogue alone cannot make a fresh venue. For each retained dialogue we ask about a private venue and a property absent from the constraints. A common anchor, another venue with the same property and a third with a different value generate two matching comparisons. The builder screened for delegated choices, duplicate identities and overt property clues. The pre-outcome review below found one remaining direct conflict. [SGD](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) supplies 100 hotel and 239 restaurant families, 1,017 distinct venue names and 293 contexts with a preceding exchange. The 246 binary families include 123 shared yes and 123 shared no. Both answer positions are balanced within property and label. Nonbinary answers need separate checks. A second implementation rechecked 1,500 answers and 3,096 constraints against the two raw archives. An AI and programmatic review is not human validation. [Catalogue construction](data/catalogue_notes.md) · [Independent checks](data/catalogue_verified.json)

**Additional review before venue inference.** A second AI reading covered the original user turns, the appended question templates and all 375 three-venue sets, hiding reader predictions. One SGD request explicitly asks for the best option in the same turn that asserts the user has a particular restaurant in mind. The first filter missed it. Eight more sets contain possible earlier delegation, an apparent location or preference change, a named closed restaurant or an RV park in a hotel search. Keep 339 as the original locked denominator. Show 338 without the direct contradiction and 330 without all nine. Programmatic comparisons and these readings establish agreement with the benchmark records only. Names and prior knowledge can still conflict with the service metadata. [Decisions](data/catalogue_content.json) · [Rebuild the review deck](data/catalogue_review.py) · [Exclusion analysis](analysis/venue_exclusions.py)

**Natural questions.** Of 10,036 [AmbigQA](https://huggingface.co/datasets/sewon/ambig_qa/tree/e969d0132f4dd28c2939d55be34f1788c00ccfe7) training records, 45 match exposed IDs or normalized questions. There were 420 questions with equal alias sets and 4,559 with disjoint sets. A question can support both. In a hash-sampled audit of 100 equal-set candidates, the two AI screens found 63 plausible in common and agreed on 88 four-way codes. All 100 and linked questions were kept out. We also screened out the 4,721 available temporal IDs and related titles, rewrites and overlapping timelines. In 915 additional preselected candidate pairs, 408 passed both AI screens. We removed 74 further links to temporal or audit material, six opposite-key matcher conflicts and 12 repeated entities. This leaves 82 shared and 234 different, with 632 unique rewrites. The absolute shortfall versus 300 positives is at least 218 and 66 families respectively. Some facts may be stale. This checks annotations, not historical truth, pretraining independence or private intent. [Source and exclusions](data/transfer-audit.json) · [Review record](data/transfer_lock.json)

**Entity evidence.** The [AmbigDocs audit](../clarification-evidence.md) found no equal-string pairs in 25,268 training rows. We used the plan's comparable-record option. [GeoNames](https://www.geonames.org/export/) via [geonamescache 3.0.2](https://pypi.org/project/geonamescache/3.0.2/) supplies actual IANA identifiers. Among 970 US names with a usable comparison, four spelling pairs collapse after normalization. We keep 966 names and 3,268 locations. Primary records define truth. Nine original IDs have an alternate-name collision with a different zone in the same state. A state-only lookup excluding the entire queried name predicts agreement for 2,561 of 2,680 original pairs (95.6%). State names therefore stay outside the anonymous control. The [international coverage check](data/world_places_audit.json) found only 37 further names under strict alias, region and distance checks. None was added. [Independent record checks](data/places-check.json)

## What the masks establish

The direct prompt, two intent substitutions and four appended controls are constructed from a redacted table. The candidate labels are never an answer menu. In the partial and hidden time conditions every noncandidate value is withheld. Under the original assignment, a boundary between the middle two years predicted agreement on 930 of 930 comparisons. Rebinding entries reversed that result on all 930. The complement assignments make all four outputs AA, AB, BA and BB available for a fixed year pair. Only one of these four uses the historical source mapping.

For each complete crossing, showing one or no entries produces exactly equal counts of matching and differing labels **for each identical visible chat**. For triples the guarantee applies only with neither or just the common anchor visible. Other conditions remain diagnostics. The builder checked all seven arms of all 8,442 such prompt groups. Agreement is balanced within them, so no classifier confined to that visible text can exceed 50% accuracy on this label there. This statement concerns whether the two answers match. It says nothing by itself about realized gain.

A state with no correct single-intent responses cannot improve by substitution. With strict disjoint aliases and two correct resolved answers, exactly one direct answer cannot cover both, so a gain is guaranteed. With shared keys, a gain can arise from prompt confusion. The named-both and reminder controls distinguish this from evidence added by a truthful reply. Report the number of eligible groups and observed class counts before reporting discrimination. Never impute 0.5 AUROC for a one-class cell.

## Matching and provenance

Use normalized exact accepted aliases for the primary analysis. Keep the pilot-style containment or token F1 ≥ 0.6 rule as a sensitivity. It credits a response concatenating both answers in all 5,516 differing base comparisons. Even a single shared token can get both answers right in 3,007. The strict check finds zero cross-credit between different reference sets and zero unequal shared sets. Report both scoring rules and inspect disagreements blind to arm and method. The [historical script and outputs are unavailable](historical-audit.md).

| Material | Attribution and terms |
|---|---|
| SituatedQA | Zhang and Choi, CC BY-SA 4.0 |
| MultiWOZ 2.2 | Budzianowski et al. and Zang et al., MIT |
| Schema-Guided Dialogue | Rastogi et al., Google, CC BY-SA 4.0 |
| AmbigQA | Min, Michael, Hajishirzi and Zettlemoyer, CC BY-SA 3.0 |
| GeoNames | GeoNames contributors, CC BY 4.0 via Ramiro Gomez's snapshot |

The source builders pin revisions and verify downloads. The repository tracks the code, aggregate diagnostics and review decisions. Cached downloads, derived prompts and private join tables stay in ignored directories. Keep their source terms and provenance when redistributing derivatives.

## Reproduce

From the repository root, install Python 3.11 or later and PyArrow, then run these commands. The first command downloads the checksum-verified historical records if a cache is empty. The remaining builders fetch their own pinned public files.

```powershell
python -B -c "import sys,pathlib; sys.path.insert(0,'research/chapter-5/data'); import temporal; temporal.download(pathlib.Path('research/chapter-5/cache'))"
python -B research/chapter-5/data/prepare.py
python -B -m unittest discover -s research/chapter-5/tests
```

The expected SHA-256 of the canonical manifest content before appending its signature is `b8c07f66198248a53af69c2066badfc5915023025ca514fd5a693166b36aefaa`. The local build and the paired Colab runtime had identical hashes for the inputs, arm IDs, private gold and provenance files. The [builder](data/prepare.py) writes them under `build/`. To generate, read only the selected input IDs and messages. Never concatenate JSON metadata into the chat. The [renderer](data/dialogues.py) and [failure tests](tests/test_prepare.py) show exactly which information each arm receives.
