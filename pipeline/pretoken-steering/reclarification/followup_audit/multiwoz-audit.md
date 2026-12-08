# When does a human clarification exchange support a gold label?

7 December 2026

We searched the opening three turns of every dialogue in MultiWOZ 2.2 for a human assistant who requested a constraint and a human user who supplied it. The search spans the official test, development and training splits. None of these conversations was used to train the frozen synthetic-data readout. The extraction code and all three cohorts were fixed before running neural inference on the respective cohorts. MultiWOZ dialogue is human-authored role-play. Dialogue states and actions are dataset annotations. The 2.2 maintainers describe correcting state labels and using a model followed by manual verification for previously missing act annotations. [Official dataset and schema](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2) · [Entity databases](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/db)

## Extraction

1. Use opening user, first system response and next user response. This avoids unresolved references to recommendations or entity selections from earlier turns. Restrict to restaurants, hotels and attractions, with a single-domain system request act and a question mark. Exclude recommendations, select acts and specific system-provided values. A count of available choices is allowed.
2. Require an active find intent before and after the system question. Use supported categorical database constraints whose values match exactly after canonicalization. Retain true partial replies that add at least one explicitly requested field, preserve previous constraints, narrow the candidate set, and leave 2–12 matching records.
3. For the **natural property audit**, extract an annotated property request where the property is present on every matching record and its value was not already supplied as a constraint. Inspect all three raw utterances. Database variability alone cannot establish a human need to clarify. A user can delegate the choice to the assistant or request a list.
4. For the **hybrid task**, exclude exchanges with an existing annotated property request. Add one explicit sentence to the opening user message asking for a specified property of the particular place the user has in mind. The human system question and human response are unedited. A separate system instruction asks the evaluated model to answer when all remaining candidates agree. Every case displays its entire domain database in fixed order. All 28 official test cases see precisely the same 33-hotel table. The artificial property request and the imposed private-referent objective make this a transfer test on a mixture of real and constructed inputs.

| Coverage | Official test | Official dev | Official train |
|---|---:|---:|---:|
| Source dialogues | 1,000 | 1,000 | 8,437 |
| Opening human question with a supported domain request act | 313 | 306 | 2,680 |
| Strict concrete answer and supported constraints | 83 | 79 | 716 |
| Strictly narrower catalog set with 2–12 remaining places | 47 | 46 | 391 |
| Extracted natural requested properties / distinct dialogues | 4 / 2 | 3 / 3 | 28 / 19 |
| Natural properties with one possible catalog value | 0 | 1 | 2 |
| Hybrid cases before matching | 78 | 53 | 617 |
| Frozen matched hybrid cases / distinct dialogues | 28 / 17 | 10 / 8 | 118 / 95 |
| Frozen dialogues containing both target labels for different properties | 5 | 1 | 13 |

The natural multiple-property rows count requests. They do not count independent decisions.

## Inspection of genuinely requested properties

We inspected every retained original exchange, grouping all outstanding targets from the same dialogue. There were 35 annotated target occurrences from 24 conversations. Three targets have a constant database value. One is a false request annotation. One occurs alongside an unresolved address request and an unmodeled entrance fee request. One explicitly asks for areas across several attractions.

| Corpus dialogue IDs | Interpretation of the actual request |
|---|---|
| Test MUL0841, train MUL1155, PMUL4770, WOZ20244 | The user asks about multiple places or requests a collection of values. Listing possibilities is an available response even when the values differ. |
| Test PMUL1330, dev SNG0651, train PMUL3789, SNG0615 | The user explicitly asks the assistant to choose or recommend. There is no uniquely intended target before the choice. The museum enquiry in PMUL1330 requests three contact fields. |
| Dev MUL0625, train MUL0075, PMUL2702, SNG1337, WOZ20162, WOZ20505 | The original text expresses indifference to the annotated requested field, or no request for it. The constant internet value in MUL0625 follows “I do not care about internet.” |
| Dev MUL1034, train MUL0407, MUL2352, MUL2402, PMUL1380, PMUL2354, PMUL3108, PMUL3119, PMUL3531, PMUL4045 | The user is looking for a suitable venue and requests details about it. The text is compatible with a suitable recommendation. Several users also ask for an entrance fee outside the extractable target fields. In PMUL3108 the area is constant, while the address varies across candidates. |

There is no clean positive-and-negative sample here for the binary question “does the human need another question to resolve a particular private referent?” These cases do support statements about the possible database values. The distinction changes the evaluation. Labeling all variable fields “must ask” would penalize a valid recommendation or a valid list. This conclusion applies to these specified openings and filters. It does not characterize all turns of MultiWOZ.

## Hybrid cohort and simple controls

Match the two labels exactly within domain, target property and remaining candidate count category (2, 3, 4, or 5–12). Ties are resolved by hashing dialogue and target identifiers. In the supplementary corpus we retained all 10 matched development cases and chose 59 of the 104 matched training-split pairs by a fixed hash. The 128 supplementary cases represent 103 dialogues. The supplementary cases include 122 hotel, four attraction and two restaurant cases. The dialogue IDs in the three splits are disjoint. This balancing deliberately changes the prevalence of the task, which may matter for probability calibration.

| Input-based ranking, AUROC | Test, 28 | Dev, 10 | Train, 118 |
|---|---:|---:|---:|
| Count category matched by construction | 0.500 | 0.500 | 0.500 |
| Exact count of remaining entities | 0.622 | 0.620 | 0.559 |
| Character count of the three raw human utterances | 0.515 | 0.260 | 0.511 |
| Number of distinct target values in the complete domain catalog | 0.500 | 0.500 | 0.500 |
| Relative frequency of the catalog's most common target value | 0.500 | 0.500 | 0.500 |
| At least one eligible record contains a globally least common target value | **0.786** | **0.900** | **0.881** |

The rare-value baseline uses annotated constraints to identify the set of eligible rows and only checks whether a rare value occurs in that set. It has structured side information. A full symbolic solver that filters rows and compares their requested properties is exact by the definition of the label. The cohorts retain correlations inherent in the real catalogue.

An additional content audit found the same three raw utterances recorded under two pairs of different dialogue IDs. PMUL1867 in the test split and PMUL3369 in the training split repeat the parking and type prompts exactly. PMUL1852 and PMUL4936, both in the training split, repeat one type prompt. Identical prompts have identical labels. For analyses pooling the splits, cluster by transcript text or deduplicate the three prompt copies. The later goal manipulation samples at most one property per distinct transcript.

## Reproduction

From this folder, download each split into its own directory with `python fetch_multiwoz.py CACHE_SPLIT --split SPLIT`. Existing shared files can be reused with `--shared-dir CACHE_TEST`. Run `python multiwoz.py CACHE_SPLIT --out EXTRACTED_SPLIT` for each split. Then run `python multiwoz_supplement.py EXTRACTED_TEST EXTRACTED_DEV EXTRACTED_TRAIN`. Database and dialogue SHA-256 digests are recorded in the coverage files. The test and supplementary data use the fields `messages`, `label`, `target` and `dialogue_id`. The label is 1 if multiple distinct attribute values remain. Other metadata, including gold values, constraints and eligible record IDs, is for analysis and never included in the model prompt.

[Test prompts](hybrid-balanced-cases.json) · [Supplementary prompts](supplement-hybrid.json) · [Per-split coverage and controls](supplement-coverage.json) · [Raw natural target audit data](all-natural-variable-properties.json) · [Extraction code](multiwoz.py) · [Supplement sampling code](multiwoz_supplement.py)
