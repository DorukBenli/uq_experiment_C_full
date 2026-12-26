# D4a · Remove missing evidence rows

The original pilot sometimes returned the literal string `[withheld]`. This prompted a **post-pilot sensitivity check**. Keep the primary study, its exclusions, folds and fitted parameters fixed. Compare the same trials with a visibly missing record and with that record omitted. This contrast includes changes in prompt length, table shape and the visibility of entry names. It cannot isolate the effect of a single token.

## Build and verify

The [standalone module](data/omission.py) needs the three pinned primary files `inputs.jsonl`, `gold.jsonl` and `comparisons.jsonl`. It uses the standard library. Running the commands from the repository root creates and checks a separate derivative under ignored `research/chapter-5/build/omission/`.

```sh
python -B research/chapter-5/data/omission.py research/chapter-5/build
python -B -m unittest discover -s research/chapter-5/tests -p test_omission.py
```

On Colab, import the file as `omission`, call `report = omission.build(primary_dir)`, then `omission.verify(primary_dir / "omission")` with a `Path`. No source downloads, answer generation, model fitting or queue selection occur. A repeated build compares all existing bytes and refuses to replace a different derivative.

| Snapshot | Signature |
| --- | --- |
| Locked primary | `b8c07f66198248a53af69c2066badfc5915023025ca514fd5a693166b36aefaa` |
| Omission sensitivity | `029c4f878592bdcb4c62144d1c67a7641533233d1474b815b7a286c98cafdec1` |

The edit runs on the public input chats before parsing any answer keys. Within the request’s reference table, drop each whole row whose answer field equals `[withheld]`. Retain the header and ordering if a row remains. With zero surviving rows, remove the entire block including its leading separator. The system prompt, user wording, earlier conversation, assistant questions, displayed candidates and follow-up or control turns are unchanged. Every edited message list gets its own canonical SHA-256 ID. Identical messages are deduplicated within a family. The build rejects an ID shared by two families.

The [independent checks](tests/test_omission.py) reconstruct the edit on every primary prompt, verify its complete message digest and check every trial link. Gold remains byte-for-byte identical. Each partial view is checked against the original two- or four-record complete table, including all masked distractors. Closed questions and fully visible cases have the original IDs in all seven arms. The exact matched groups remain balanced between same and different gold answers and have identical language in every arm. These groups are the prespecified temporal and anonymous controls. Named trials and nonanchor partial triples do not acquire that guarantee.

## Verified data counts

| Quantity | Result |
| --- | ---: |
| Families | 1,911 |
| Cases | 10,880 |
| Trials | 42,572 |
| Changed trials across left, right and hidden | 31,692 |
| Unchanged full or closed trials | 10,880 |
| Distinct direct decisions in either build | 31,530 |
| Exact balanced groups across partial and hidden views | 8,442 |
| Original unique chats changed | 143,155 |
| Reference rows removed across unique chats | 244,851 |
| Entire tables removed across unique chats | 39,386 |
| Previously distinct prompt IDs merged | 4,902 |
| Unique chats remaining | 212,553 |

**No masked record binding survives.** A word can still coincide with a hidden answer for reasons inherent in the design. In 10,564 partial trials the retained value equals an accepted alias of a hidden answer. In the unchanged prose, a different hidden alias occurs as a case-insensitive whole word in 40 direct trials and 46 trials across any arm. Examples include “one” in the instruction and “no” in a prior turn. In eight additional flagged temporal trials, a different hidden alias occurs within the retained value. These are text overlaps. Erasing them would change the evidence or conversation. All remain in their original sections.

## Optional execution schedule

No real queue was selected during this data check. The runner can use `omission.build_queue(folder, name, ...)` and `messages, info = omission.requests(folder, name)`, with `folder` set to the derived directory. Keep a separate run name and the omission signature. The original queue loader enforces the original lock. Only public prompt text, prompt IDs and extraction levels reach the reader.

- For a paired rerun, pass `trials=locked_trial_ids` from an independently specified primary schedule. This retains exactly those IDs and masks.
- For complete family blocks, specify `view` with either `families=family_ids` or `n_families=count`. The latter orders eligible families by a fixed seeded hash, independent of answers and outcomes. The default masks are left, right and hidden. Set `evidence` explicitly to include the full condition.
- The `named_triple` view covers named GeoNames triads, SGD and MultiWOZ. The `anonymous` view covers the anonymous versions plus anonymous squares. The `paired_triples` view keeps both naming conditions for each selected triple. The `temporal` view restricts eligibility to screened temporal families. Preserve original development, test and diagnostic roles when reporting results.
- All seven arms are scheduled by default. Set `controls=False` for the direct and two single-intent arms only.

Pair results by trial ID, reader and arm. Use the frozen primary preprocessing, probe weights and policy settings. Report placeholder copies, other errors and answer gains by evidence view. Keep the same family weights in both conditions and resample whole families for paired uncertainty intervals. Count repeated IDs only once for generation costs, then restore all trial links for evaluation. This build verifies the inputs and leaves the model comparison pending.
