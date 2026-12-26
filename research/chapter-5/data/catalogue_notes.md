# D2 venue data for Section 5

**339 families support a controlled test on a separate source.** Each pair asks whether a single property answer works for both possible referents. A scripted follow-up identifies one of the two venues. There are zero observed private replies. The experiment can test how answers depend on evidence and clarification. It cannot establish when a human would actually ask again.

| Cohort | Context | Families | Hotels | Restaurants | Distinct venues | Same / different states |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SGD, held out from earlier experiments | Crowd paraphrases of simulated exchanges | 339 | 100 | 239 | 1,017 | 339 / 339 |
| MultiWOZ, diagnostic | Human role-play, fresh opening exchanges, exposed catalogue | 36 | 10 | 26 | 108 | 36 / 36 |

## Why MultiWOZ alone cannot supply the test

The [earlier 142-case transfer](../../ask-again-uncertainty/transfer/build_metadata.json) drew on 114 dialogues. Auditing only that subset would miss prior exposures. [The archive check](catalogue_manifest.py) reconciles 156 hybrid cases from 120 dialogues against both readers' archived runs. Their prompts included the complete relevant catalogue. All 33 hotels and all 110 restaurants were displayed. There are **zero previously unseen hotel or restaurant records** in this MultiWOZ release.

The [exclusion manifest](catalogue_sources.json) covers the historical cohorts at repository revision `ef84f08`. Of 10,437 MultiWOZ dialogues, the builder removes 144 prior dialogue IDs and six more IDs with identical normalized opening exchanges. It requires a system request for a constraint, a user reply supplying one, and at least three possible venues. Of 265 remaining qualifying openings, 135 have a usable target and candidate set after filtering. The 36 selected families are useful only for checking transfer to fresh contexts with familiar entities. The [earlier intent audit](../../../pipeline/pretoken-steering/reclarification/followup_audit/multiwoz-audit.md) explains why a search for an acceptable venue does not by itself establish a private referent.

## How the separate test is built

Google's [Schema-Guided Dialogue dataset](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) has its own data collection process. [Rastogi et al.](https://arxiv.org/abs/1909.05855) describe simulated services, some entities and attributes drawn from Freebase, and crowd paraphrases. Ground truth here means the answer in the pinned service results. Present-day business facts may differ.

1. Read all 22,825 dialogues. Across Hotels 1, 3 and 4 and Restaurants 1 and 2 there are 7,100 search calls. Of these, 5,847 return at least three records. Stop just before the first search and require a single service, an explicit location and no identified venue. Keep 1,407 eligible openings.
2. Reject target properties that were mentioned or constrained and screen for delegation, booking, explicit name and property clues. Exclude 557 conflicting name–city–property combinations across the release. Screen against MultiWOZ using normalized names and near matches. This leaves 1,013 candidate dialogues and 62,124 possible triples.
3. For each triple, one anchor venue has the same value as a second venue and a different value from a third. Append a scripted singular property request to the final user turn. Hold this augmented history and the anchor fixed across the two states. Present only two records per state. Showing the entire triple could let the model deduce masked values by elimination.
4. Greedily prefer triples with few conflicts, breaking ties by a fixed hash. Across families enforce distinct dialogue IDs, normalized transcripts, augmented requests, target-specific constraint sets and venue names. Ignore incidental room count in the constraint key. Block repeated addresses within a city, phone numbers where present and obvious name aliases. The test checks selected names against all three previous MultiWOZ catalogues including attractions.

The final SGD families come from 205 official train, 65 development and 69 test dialogues. The new `test` designation refers to the experiment. It cannot rule out pretraining exposure. Of 339 families, 216 have three original turns, 77 have five and 46 have one. Treat each family as one unit across both states, intent choices, masks and renderings.

## Interpreting partial evidence

For 246 Boolean SGD families, each property has as many shared yes answers as shared no answers, 123 of each overall. The differing pairs have complementary orientations. Each intent position has identical yes/no margins across the two labels within each property. Analyze these separately when only one answer is visible. The other 93 families have numeric or categorical answers where rare values can be informative. Report these separately. Names, cities, related brands and learned world knowledge remain potential clues. Alcohol service alone accounts for 134 families.

In each base case, `keys`, `intents`, `answers` and `meta.venue_ids` align by index. `records` uses a separate deterministic shuffle and must be joined by key. `meta.raw_turns` preserves the original text. `history` already includes `question` as its final user turn. Keep labels, raw metadata, withheld answers and the other state of a family out of the prompt.

## Rebuild and verify

From the repository root, use Python 3.10 or newer with the standard library. The first run downloads approximately 98 MB to the ignored cache. The builder checks pinned MultiWOZ members and an aggregate digest of 181 SGD dialogue files before use. In Colab, `catalogue.py` and the adjacent `catalogue_sources.json` suffice to call `build(cache_dir)`.

```sh
python -B research/chapter-5/data/catalogue.py --cache research/chapter-5/cache --out research/chapter-5/cache/catalogue/cases.jsonl --audit research/chapter-5/data/catalogue-audit.json
python -B research/chapter-5/data/catalogue_verify.py --cache research/chapter-5/cache --cases research/chapter-5/cache/catalogue/cases.jsonl --out research/chapter-5/data/catalogue_verified.json
python -B -m unittest discover -s research/chapter-5/tests -p "test_catalogue.py" -v
```

Compare [selection counts](catalogue-audit.json) and [raw-record verification](catalogue_verified.json). Both use the SHA-256 of the canonical JSON array, `16b4b7c55e5b0b3164d0e7bd8db5f1c40ce3da06fae27f33d7a3ba99d6a46d9c`. The second implementation checked 1,500 answer lookups, 3,096 selection-parameter comparisons and 14 Boolean property-by-side margins. No two selected family transcripts reached 90% character similarity by Python's `SequenceMatcher` after normalization. These automated checks leave semantic intent and implicit cues open to human review.

## Attribution

The builder adapts dialogue openings and records from [MultiWOZ 2.2](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2) and its [entity databases](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/db), Budzianowski et al. (2018) and Zang et al. (2020), [MIT](https://github.com/budzianowski/multiwoz/blob/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/LICENSE). Google SGD is credited to Rastogi et al. (2020), [CC BY-SA 4.0](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/blob/e852981ae34990f4358979625854259302feaa78/LICENSE.txt). Reproduce locally from the pinned sources. Preserve attribution and the respective license terms when sharing derived records, including the SGD share-alike terms.
