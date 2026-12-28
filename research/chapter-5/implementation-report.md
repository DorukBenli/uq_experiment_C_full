# Chapter 5 implementation at the pause

On December 26, 2026 the user stopped the study during Qwen scoring. All experiment workers exited. The [checkpoint guide](../../chapter-5-results/README.md) gives the exact restart point, offline archive location and recovery instructions. This is an interim report.

| Work | Status and evidence |
|---|---|
| Data | [Frozen](data-audit.md). 329 development requests and 1,621 held-out requests. Additional diagnostic cases remain separate. |
| Historical reproduction | [Blocked](historical-audit.md). The original generation file was unavailable. |
| Development | [Complete for the standard fits](evaluation.md). Both models generated answers, and five-fold grouped predictions, layer comparisons, controls and grading sensitivity are available. |
| Matched SEA comparison | Both models sampled the first development seed. Llama scored 344/344 batches. Qwen scored 195/391. Semantic grouping and the final decomposition are pending. No sparse autoencoder was trained. |
| Replication and transfer | No complete SEA seed. No inference on the frozen [transfer split](transfer-protocol.md). |
| ClariQ | [Historical prompts and outcomes verified](replay-source.md). New model replay and policy allocation are pending. |

The [checklist](../chapter-5-research-plan.md) distinguishes completed work from planned work. The [evidence ledger](evidence-ledger.md) identifies the files behind each claim.
