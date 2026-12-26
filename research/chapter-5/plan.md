# E3 execution plan

Source of truth is the [Chapter 5 research plan](../chapter-5-research-plan.md) at `ef84f08`. Work in the existing notebook under [Follow up experiments and next actions](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=Swk0BQ3nk73O). Preserve earlier cells. No lexical baseline.

## First deliverable · dataset

Before running models build and test the actual split files. Keep answer keys separate. Audit the 465 exposed SituatedQA IDs, private referents and evidence masks in the catalogue, natural versus constructed dialogue, genuinely different readings in AmbigQA and previous exposure. Audit the original Dec 21 archive independently. Each family stays together. Visible, left only, right only and hidden evidence are controlled interventions. A positive outcome depends on a model and cannot be guaranteed from answer labels. Count effective families, structural zeros and upper bounds before allocating GPU time. Publish the data audit and freeze the split, exclusions, keys, templates and settings separately before test inference. Retain a retrospective analysis when a target cell is unattainable. Preserve source revisions and use only required public records.

## Execution sequence

1. Inventory and validation. Prepare data and independent checks locally, reproduce them under the notebook heading. Full readings and protocol decisions precede model runs.
2. Development. Use the 40 GB A100 one reader at a time. Measure memory, throughput and fidelity on 16 development families. Verify labels, outputs, hidden layers and no future information. Test two-intent calculations and the five-clarification, ten-answer SEA estimator, including cross-scoring and one shared semantic partition. Scale after measuring costs against available runtime. Maintain resumable shards, logs, errors and stable predictions.
3. Fit L2 E3, ambiguity, difference and SE probes plus equally labeled baseline combinations on temporal families. Use grouped outer and inner folds, fixed layer 16 and sensitivity layers. Log estimates separately by reader, sample seed, access and evidence. Run all four tiers from the source plan.
4. Lock before opening fresh predictions. Score independent transfer, ClariQ with a within-topic 50% budget and the historical 81-error check per reader. Report paired group intervals, fixability, harms, accuracy, effort and costs. Finish with an implementation report and explicit completion ledger, including unresolved historical files and limitations.
5. Never select test examples or settings for favorable results. Stop scaling at verified completion, loss of authorized compute or a measured resource limit. Keep diagnostics and partial results labeled.

## Data contract

Each builder returns JSON-compatible base cases, one per request and pair of candidate intents. Required fields are `id` (globally unique), `source` (situated, multiwoz, ambigqa or ambigdocs), `family` (group ID), `split` (development, diagnostic, test or audit), `question` (unresolved natural request), `intents` (two concise disambiguations without giving answers), `answers` (two lists of accepted strings), `same` (bool), `records` (list of objects with string key and value, at least both candidate keys for controlled cases, empty for closed-book), `keys` (two record keys for the intents or an empty list), and `meta` (source IDs, provenance and original context including any dialogue). An optional `history` is a list of role/content objects ending with a user turn before the two alternatives are stated. Attach provenance to each row. Condition rendering and outcome labels remain separate. Keep individual outputs and raw downloads under ignored build/ or cache/ directories. Track code, tests and aggregate metadata only.
