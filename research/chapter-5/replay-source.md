# ClariQ replay and the two historical probes

**The inputs are recovered. V2 still needs a frozen E3 run.** The [source audit](data/replay-audit.json) reproduces the 450 conversations, all 3,600 prompt variants before chat templating and both historical readers’ aggregate outcomes. It includes no new inference. The [loader](data/replay.py) uses the Python standard library.

## Rebuild from the original releases

From the repository root, these commands retrieve only the pinned public source files and check the inputs.

```sh
python -B research/chapter-5/data/replay.py --download --controls
python -B -m unittest discover -s research/chapter-5/tests -p test_replay.py
```

The two [ClariQ dialogue](https://raw.githubusercontent.com/aliannejadi/ClariQ/46885a544581a0af8aff0681d29e4971807e2912/data/multi_turn_human_generated_data.tsv) and [facet](https://raw.githubusercontent.com/aliannejadi/ClariQ/46885a544581a0af8aff0681d29e4971807e2912/data/test_with_labels.tsv) tables come from the authors’ [Stage 2 release](https://github.com/aliannejadi/ClariQ/blob/46885a544581a0af8aff0681d29e4971807e2912/README.md#stage-2-human-in-the-loop). The optional `--controls` flag fetches the [predecessor results ZIP](https://raw.githubusercontent.com/DorukBenli/uq_experiment_C_full/ef84f08462422025275be3d44fb746ab9b681e1c/pipeline/pretoken-steering/reclarification/followup/experiment-results.zip). Anonymous downloads matched all three file hashes. The loader verifies the ZIP, reads only the two synthetic table results and never executes downloaded code. Raw material stays in ignored `cache/replay/`. See [source and redistribution notes](../oracle-gap/data/source-terms.md).

Of 499 human dialogues, 19 had a single available facet and 30 duplicated an earlier topic, facet, initial request and first two exchanges. The first copy survives. The 450 retained IDs cover 51 topics with 2–8 options each. Topic and facet IDs join the 4,499 labeled rows, with exact agreement on trimmed facet descriptions. Ordering uses SHA-256 of `ask-again/option/{topic_id}/{facet_id}` and its reversal. The reassembled JSONL matches the historical input hash and [blinded reply-value hash](../reply-value/code/cohort.py). The assigned facet is an intent label. It does not measure user satisfaction.

## Separate policy inputs from outcomes

With `replay.py` on the Python path, a fresh runtime needs only the public downloads for prompt preparation.

```python
from pathlib import Path
import replay

cache = Path("cache")
replay.download(cache, controls=True)
inputs = replay.build(cache)                # id, topic_id, request, q1, a1, options
pre = replay.prompts(cache)                 # 450 × 2 orders
assert len(pre) == 900
messages = [{"role": "user", "content": pre[0]["text"]}]
```

Keep IDs, option keys and topic labels outside the model text. `prompts(cache, stage)` emits forward then reverse for each ID. The output includes the prompt text and its letter-to-ID order. No stage contains the assigned facet field or third exchange.

| Stage | Information shown | What reverses |
| --- | --- | --- |
| `pre` | Request, first question and reply, options | Facet list |
| `question_only` | Pre information plus second question | Facet list |
| `post` | Both questions and both replies, options | Facet list |
| `ask` | Pre information plus available second question | ASK and STOP labels only |

Use `pre` alone for E3. The old ASK baseline has extra access to the question. Average the frozen E3 predictions across orders. Rank within topic before joining outcomes. Allocate half of each topic, including fractional weight at the cutoff shared by tied rows. Twenty-four topics have odd sizes. Keep every ID in the budget, weight topics equally and resample topics for uncertainty intervals.

**Repeated histories need care.** There are 410 distinct pre histories. Twenty-seven repeated groups cover 67 IDs. Ten groups contain different assigned goals across 33 IDs. Each archived reader has 15 groups where identical pre text received different probabilities. These are precisely the groups with different maximum lengths among the eight prompt variants batched together. The ASK variant was longest in every batch. No repeated group changed the top choice. The largest spread in archived pre-probe margin was 0.074 for Llama and 0.136 for Qwen. This association does not establish a cause. Extract new pre features once per distinct prompt and order, then map them back to every ID. Keep the old controls unchanged for historical comparisons. Compare repeatable choices separately from numerical differences across hardware or padding strategies.

## Recreate the probe training inputs

The names in [evaluate.py](../../pipeline/pretoken-steering/reclarification/followup/evaluate.py) refer to two separate fits. Both labels indicate whether two surviving records have different answers. E3 instead targets whether clarification improves the reader’s answer.

| Use | Call | Calibration rows | Positive | Source |
| --- | --- | ---: | ---: | --- |
| Original Tier 4 comparator | `replay.calibration("original_mid")` | 48 | 24 | Parcel and course calibration scenes after [fresh and chat](../../pipeline/pretoken-steering/reclarification/replicate.py) transformations |
| Historical ClariQ control, saved as `probe_balanced_mid` | `replay.calibration("retrained_mid")` | 192 | 96 | [worlds.generate("calibration", 4)](../../pipeline/pretoken-steering/reclarification/followup/worlds.py), 128 balanced and 64 factorial cases |

The loader recreates both lists of `{messages, different}` in original order. Each matched the original generator byte for byte. The 192-row list additionally matched the calibration hash embedded in every ClariQ result. No fitted coefficients or cached training vectors were found in the original result archives. The exact prompts and labels support refitting.

Use each reader’s native chat template with a generation prompt, left padding to EOS and no additional special tokens. The historical reader used BF16, evaluation mode and the final prompt token immediately after transformer block `len(layers) // 2` in one-based numbering. That means Llama block 16 and Qwen block 14. Use the [original checkpoint revisions](data/replay.py) for each model. Center the calibration matrix by its column mean in float64, then divide by the single root mean square Euclidean norm of centered rows. Fit scikit-learn logistic regression with `C=10, max_iter=500` and its default intercept and L2 penalty. Retain the decision margin. The old ClariQ script averaged the two pre margins. Its original batch size was eight. The preceding table reader deduplicated inputs and used batches of 16.

After fixing the fit, `messages, scores = replay.probe_controls(model, cache)` provides a public check against 640 old synthetic table entries. Each score row holds both archived margins. There are 620 unique prompts with no exact training-message overlap. They are historical diagnostics, unsuitable for independent transfer claims.

## Verify the archived outcomes locally

The original continuation scripts and output JSONLs were recovered from the sibling workspace at `../research/ask-again-continuation/`, revision `777d795a9b9f6dff1ca43bccdeb3591d52679113`. Anonymous requests for those exact files returned HTTP 404. Copies in `research/reply-value/local-data/` and the two old Colab ZIPs had identical reader hashes. The archived script hash matches the LF-normalized local source. Historical checks require those results or matching `llama.jsonl` and `qwen.jsonl` in the replay cache. The public build works without them. A fresh checkout skips private archive tests when these files are absent.

```sh
python -B research/chapter-5/data/replay.py --history --controls --export-references
```

The optional numeric projection remains under ignored `cache/replay/references.json`. It contains no dialogue text or assigned goals. Keep it away from policy training and scoring. Once allocation is frozen, `replay.targets(cache)` gives the gold facet by ID and `replay.references(model, cache)` gives the earlier choices, prior goal entropy in nats, ASK probability, probe margins and token counts. Use `model="llama"` or `"qwen"`. For fresh results, `replay.compare_choices(model, observed, cache)` accepts `{id: {"pre": facet_id, "post": facet_id}}` and lists disagreements by stage. Keep mismatches visible. Never select examples by whether two runs agree.

The original scorer combined the bare and leading-space one-token variants of each letter with log-sum-exp. It normalized over the displayed letters, realigned both orders by facet ID and averaged probabilities. Exact ties went to the lexicographically first facet ID. The checks cover the hashes, model revisions, all 900 record joins and 7,200 orientation-specific outputs across both readers.

| Historical reader | Initial errors | Fixed | Still wrong | Correct to wrong | Goal entropy AUROC among errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama | 81 | 50 | 31 | 13 | 0.537 |
| Qwen | 81 | 51 | 30 | 12 | 0.562 |

These are checks on previously saved results. E3 transfer, the within-topic allocation comparison and the stratified randomization diagnostic are pending the frozen probe.
