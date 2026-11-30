# Transfer of the archived correctness score to forced binary answers on BoolQ

## Design fixed before scoring BoolQ

Use the validation split of `google/boolq`, revision `35b264d03638db9f4ce671b711558bf7ff0f80d5`. Shuffle validation indices once with Python seed 73403. Build a balanced sample of 128 true and 128 false items, excluding any overlap identified by the archive audit. Require nonempty unique normalized questions and distinct normalized passages across selected items. Neither passage nor question can repeat within or across pairs. Reject an item if either exact continuation (` yes`, ` no`) fails to append as a single token to the prompt in either context. Include a count for every exclusion. Pair the kth eligible true and kth eligible false item. All comparisons use the same 128 pairs. The BoolQ labels define which forced assignment is correct. [BoolQ dataset and validation task](https://huggingface.co/datasets/google/boolq)

The primary condition includes the intact passage, followed by the question and `Answer:`. A secondary condition removes only the passage. Both include the same two unambiguous yes/no demonstrations and the same instruction. The negative class has the same surface answer vocabulary and candidate frequencies as the positive class. The experiment measures forced-candidate compatibility. A generated-answer use case remains a separate claim.

Use the original Llama-3.1-8B base checkpoint and layer-24 post-block residual at the candidate token. For a one-token answer this equals its mean answer residual. Use the fixed TriviaQA leave-one-out AlignScore top-ten list, the archived training signs and recovered training means and standard deviations. Mirror the archive's fp16 cache round trip and bfloat16 SAE conversion. The primary readout is the signed sum of ten standardized activations. The exploratory two-feature score uses the same weights for features 22805 and 310. Keep the contribution of the remaining eight, one-token length, candidate log probability at the end of the question, and literal-LF log probability at the end of the answer as diagnostic baselines.

For each pair compute the mean score of the two correct question/answer assignments minus the mean for the two incorrect assignments. Credit a positive contrast with one, a tie with 0.5 and a negative contrast with zero. The primary decision requires the paired 95% percentile bootstrap interval for ten-feature assignment accuracy to exceed 0.5 in the passage condition. Draw 4,000 whole pairs with seed 73403, shared across methods and passage conditions. Report paired differences against token log probability, the no-passage interaction, and the per-string assignment rates. For the exploratory incremental-value comparison fit an L2 logistic ranker on mirrored contrast vectors using three training folds, holding all four assignments of each pair together. Fit training-only scaling and fixed C = 1, then compare held-out accuracy of the augmented versus token-only ranker. Bootstrap the fixed out-of-fold predictions conditional on these fits.

Selection of these ten features and their signs predates this dataset. Their training moments are reconstructed and can differ slightly from the historical environment. The audit checks agreement with the original correlations and PRR. Validation-set separation from the archive does not establish absence from language-model pretraining.

## Data and code checks

The audit reconstructed 16,504 original prompts and compared all 3,270 BoolQ validation questions with their normalized text. No complete normalized question occurred in an archived prompt, including its demonstrations and passages. A local preflight with the pinned tokenizer selected 256 questions and verified the same two single-token continuations in both prompt conditions. The longest encoded input was 764 tokens. Five inspected examples repeated a question or passage, and 80 were passed over after their label quota was filled. Known-outcome tests verified half-credit ties, the passage contrast and the four-fold pair ranker. [Overlap audit](../archive-audit/boolq-overlap.json) · [Frozen calibration](../archive-audit/trivia-calibration.json)

Run on a bfloat16-capable GPU from this directory.

```bash
python boolq_transfer.py --coefficients ../archive-audit/trivia-calibration.json --exclude-indices ../archive-audit/boolq-exclude-indices.json --n 128 --batch 8 --out boolq-transfer.json
```
