# Pilot controls for clarification and missing evidence

**When one entry was visible and both answers were actually the same, directing Qwen to the withheld entry reduced accuracy from 89.1% to 36.7%.** The comparison holds the partial table and appended-turn format fixed. One reply names both possible years. The other names the year whose entry is withheld. The corresponding Llama change was from 39.8% to 21.9%. These are exploratory results from 16 temporal pilot families.

## What changed

[The prompt renderer](../data/dialogues.py) defines five conditions. Direct leaves both interpretations possible. Replacement substitutes one possibility for the final ambiguous turn. Appended reply adds a question and the true interpretation. Both-named adds the same question and repeats both possibilities. Reminder adds the question and repeats the original request. Accuracies average the two intended branches equally.

Truthful reply minus both-named compares two appended turns. It controls for receiving an extra turn while allowing wording and specificity to vary. Replacement minus direct also changes the structure of the interaction relative to appended replies. The controls identify changes in generated answers. They cannot establish an internal circuit or a reader’s prior knowledge.

### Full table

Each reader contributed 64 same-answer and 64 different-answer assignments with all reference entries shown. Strict accuracy is in percent. The last column gives a paired difference in percentage points and a 95% family bootstrap interval.

| Reader | Keys | Direct | Replacement | Reply | Both-named | Reminder | Reply minus both-named |
|---|---|---:|---:|---:|---:|---:|---:|
| Llama | Same | 48.4 | 62.5 | 63.3 | 73.4 | 62.5 | −10.2 [−26.6, 3.9] |
| Llama | Different | 29.7 | 65.6 | 62.5 | 39.1 | 33.6 | +23.4 [3.9, 40.6] |
| Qwen | Same | 89.1 | 91.4 | 92.2 | 85.9 | 78.1 | +6.3 [1.6, 12.5] |
| Qwen | Different | 43.8 | 90.6 | 89.8 | 45.3 | 45.3 | +44.5 [37.5, 50.0] |

Each full-display case is linked to its completely hidden prompt ID. This creates 32 blocks of matched requests and candidate years. Compare the reply effect on shared keys with the effect on differing keys within each block. The resulting same-minus-different interaction was −33.6 points [−47.7, −18.8] for Llama and −38.3 [−46.1, −28.9] for Qwen.

With shared keys, Llama’s both-named turn alone improved on direct by 25.0 points [7.8, 42.2]. This shows how an extra unresolved turn can improve accuracy. The [loose matching sensitivity](../data/matching-notes.md) changes the full-table shared-key Llama reply contrast from −10.2 to +5.5 points. Report both rules. The historical Dec 21 anomaly remains unresolved.

### One entry shown

Pool the 64 left-visible and 64 right-visible prompt pairs only after identifying which entry is shown. For each prompt, the same text is scored under two answer assignments. In one the hidden target shares the visible answer A. In the other it has a distinct answer B. The visible branch’s gold answer stays A in both worlds. The table compares an appended true reply with an appended reply naming both years. All values are percentage points with 95% family bootstrap intervals.

| Reader | Target is shown, either assignment | Target withheld, shared keys | Target withheld, different keys |
|---|---:|---:|---:|
| Llama | +3.1 [−14.1, 18.8] | −18.0 [−30.5, −5.5] | +3.9 [−1.6, 10.2] |
| Qwen | +3.1 [−1.6, 10.2] | −52.3 [−64.8, −39.1] | 0.0 [0.0, 0.0] |

Among prompt IDs where the baseline produced A, count what the **appended reply identifying the hidden target** produced. Each row conditions on its own stated baseline. The last column is a subset of neither.

| Reader | Baseline | Initially A | Kept A | Switched to B | Neither | Literal `[withheld]` |
|---|---|---:|---:|---:|---:|---:|
| Llama | Direct | 45 | 17 | 3 | 25 | 5 |
| Llama | Both-named | 51 | 22 | 4 | 25 | 5 |
| Qwen | Direct | 111 | 46 | 1 | 64 | 44 |
| Qwen | Both-named | 114 | 46 | 1 | 67 | 44 |

A move from A to B harms the shared assignment and repairs the different assignment. A move from A to neither harms the shared assignment without repairing the other. Qwen retained A on 112 of the 114 both-named A responses when the appended reply identified the **shown** target. The departures are concentrated on the withheld target. A matching string is consistent with copying, but cannot prove which process produced it. The literal marker may reflect the table format. A follow-up experiment could vary the placeholder while preserving hidden information and matched prompt pairs.

A separate intervention joins each case across display masks. For different keys, hiding the requested entry reduced Qwen’s true-reply accuracy by 85.9 points with only the left entry visible and 92.2 with only the right visible. For the shown target the respective changes were 0.0 and +4.7 points. The partial display also conceals noncandidate reference rows. Avoid attributing a mask difference solely to removal of one answer.

## Identity checks and inference limits

- Each reader has 512 trials, 288 direct prompt IDs and 1,904 unique prompts over all seven generation arms. The 128 partial prompt pairs and 32 hidden quartets are exactly balanced on answer agreement. Every matched ID has the same seven linked prompt IDs and saved texts across the two assignments. The pipeline generates once per unique prompt. Text equality therefore checks the join and reuse policy.
- Re-rendering from the pilot cases reproduced all seven prompt hashes. The redacted tables matched the intended visibility. No unshown alternate alias was present as a contiguous normalized token sequence in the prompts. This check does not exclude prior knowledge, indirect clues or incidental dataset regularities.
- With neither entry shown, all four assignments of the two answers share a prompt. Each branch has the same answer frequencies in the two agreement groups. The observed zero same-minus-different contrast follows from this crossing and shared generations. It does not show the reader learned to ignore ambiguity.
- Identical rows are counted once. A conflicting trial ID, a repeated case under one mask, an inconsistent shared prompt response or a changed case assignment raises an error. Interactions pair by hidden prompt ID for full displays and identical prompt ID for partial or hidden displays. Empty matches yield no interval. The copy table requires strict credit and disjoint alternatives.
- Average paired case or block values inside each family, then average families equally. The 95% intervals use 2,000 percentile draws resampling entire families with replacement, seed 20261226. They condition on fixed predictions and are descriptive for this small pilot. The transition counts describe matched prompts, with repeated family membership. No multiplicity correction or claim of independent confirmation is implied.

## Reproduce

Use [controls.py](controls.py) with the pilot queue maps, outcomes and saved greedy shards. The loader filters keys, provenance and comparison links to the listed pilot trial IDs. It reads no other experiment outcomes. Run the following Python from the analysis directory.

```python
from controls import load_pilot, contrasts

frame = load_pilot("qwen", rule="strict")
result = contrasts(frame, n_boot=2000, seed=20261226)
print(result["identity"])
print(result["by_evidence"]["both"]["same_minus_different"])
print(result["matched_partial"]["same"]["withheld"]["paired"]["reply_minus_both_named"])
print(result["by_evidence"]["left"]["copy"]["reply_from_both_named"])
```

Pass one reader, rule and section at a time. For an in-memory outcomes frame without raw texts or per-arm IDs, read `verified_ids_and_text` before interpreting transitions. Credit alone cannot verify exact text identity. From the repository root, run `python -B -m unittest discover -s research/chapter-5/tests -p test_controls.py -v`. Pilot integration tests run only when the local pilot files are present.
