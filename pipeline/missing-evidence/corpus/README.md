# What remained in the library after removing the source?

For each of 1,536 questions, I removed every occurrence of its designated normalized source excerpt from its split's 512-passage library and retrieved again. The original cohort has 512 distinct source hashes in each split, so each query lost exactly one passage. I held the fitted TF–IDF vocabulary and document weights fixed for the main comparison, masked all matching hashes, and selected the highest-scoring admissible passage. Each question has its own availability intervention. The retrieval reads only questions and passage text. Neither answer aliases nor model outputs influence the ranking. The code reconstructs the original top passage, cosine and top-two margin for every question before applying the intervention. [Corpus construction](passages.py) · [Original retrieval method](../../error-detection/retrieval-protocol.md)

## Corpus-level results

| Split (512 questions each) | Top passage changed | Same article/group after removal | Alias in original source | Alias in full-library top passage | Alias in top passage after removal |
|---|---:|---:|---:|---:|---:|
| SciQ train | 457 | 0 | 459 | 431 | 71 |
| SciQ test | 472 | 0 | 457 | 440 | 67 |
| SQuAD validation | 392 | 270 | 500 | 395 | 21 |

The 120 SQuAD questions whose top passage stayed the same already retrieved a different passage from the full library. Across the full SQuAD split, 270 of 512 replacement passages share the source article, since the intervention retains other paragraphs on the same topic. SciQ groups correspond to individual source excerpts, so the same-group count there is zero by construction. Alias counts use the study's existing canonical, whole-token phrase comparison. A substring alone cannot establish that the text answers the question. Some designated sources do not contain any accepted alias in their displayed excerpt. [Split totals](audit.csv)

The SciQ replacement scores for all 1,024 question contexts were already computed in the different-group control. Of the 512 SQuAD contexts, 242 match that control and 71 match the previous full-library retrieval. The remaining 199 require fresh GPU scores for each answer model. The supplementary score request fixes the question and passage, leaving answer lookup to the checkpoint-specific frozen output. [SQuAD scoring requests](squad_val.requests.jsonl) · [Paired full texts](contexts.jsonl.gz)

## Could another passage still answer the question?

A single AI reviewer read a predetermined, split- and alias-stratified sample of 48 held-out replacements. The review packet gave the question, official references and replacement text. It withheld stratum, model answers, scores and source paragraphs. The sample deliberately overrepresents replacements containing an official alias.

| Split | Official alias in replacement | Sampled | Supports an official answer | Partial evidence | Insufficient | Conflicts |
|---|---|---:|---:|---:|---:|---:|
| SciQ test | Yes | 12 | 6 | 2 | 4 | 0 |
| SciQ test | No | 12 | 0 | 0 | 12 | 0 |
| SQuAD validation | Yes | 12 | 4 | 3 | 5 | 0 |
| SQuAD validation | No | 12 | 0 | 0 | 12 | 0 |

One replacement explained that Tesla moved to New York to work for Thomas Edison, directly supporting the reference. Another used “lower” in describing the location of Edison's workshop in Manhattan. It happened to match an accepted answer to an unrelated question about time bounds. The counts describe this sample and one reviewer's readings. Distinguishing actual unanswerability from missing designated sources requires a larger independently adjudicated sample. [Rating protocol](support-protocol.md) · [Review packet](support-sample.jsonl) · [Ratings and rationales](support-judgments.tsv) · [Stratum key](support-key.jsonl)

## Can the model recognize supporting replacements?

The two frozen checkpoints were separately asked whether each passage contained enough information to answer the question, without seeing a proposed answer or an official reference. I matched their Yes-minus-No logits to the ratings locked above. The prespecified comparison focuses on the 24 alias-containing passages. Every passage meets the same literal-match criterion, yet the reviewer judged only ten directly supportive. [Sufficiency audit protocol](sufficiency-protocol.md)

| Score | SciQ AUROC for direct support | SQuAD AUROC for direct support | Mean of the two AUROCs | Mean when partial also counts as support |
|---|---:|---:|---:|---:|
| Top-passage TF–IDF cosine | .611 | .719 | .665 | .624 |
| Qwen2.5-1.5B sufficiency | 1.000 | .859 | .930 | .884 |
| Llama-3.1-8B sufficiency | 1.000 | .859 | .930 | .785 |

The prompt's default decision rule uses a positive Yes-minus-No logit. On these 24 items it identified three of ten directly supportive passages for Qwen and six of ten for Llama. Both marked all fourteen remaining passages insufficient at this threshold. On the entire enriched 48-item audit, Qwen and Llama had pooled direct-support AUROC .930 and .908. Llama also labeled three of 38 negatives sufficient. This small audit describes how these checkpoints rank a single reader's judgments. The study provides no independent human validation or prevalence estimate for production traffic. [Results and confusion counts](sufficiency-audit.csv) · [Scores joined with judgments](sufficiency-audit-rows.csv)

## Rebuilding the index from scratch

The primary mask uses document frequencies from all 512 excerpts. To measure the impact, I also recomputed the vocabulary, inverse document frequencies, query norms and document norms after physically removing each question's source. Fresh ranking on these 511 documents retained the main comparison's top passage in 493/512 SciQ test cases and 502/512 SQuAD cases. Taken together, that is 995/1,024 held-out queries (97.2%). On the 512 SciQ training queries, rankings agreed for 494. Held-out alias coverage was 67 to 67 for SciQ and 21 to 20 for SQuAD. This sensitivity evaluates changes in passage selection. Continuous retrieval scores can change even when the same passage wins. [Refit code](passages.py) · [Results](refit.csv) · [Changed selections](refit-changes.csv)

## Reproduction

Use the same SciQ/SQuAD parquet files as the preceding study. The manifests include each source hash, removed and old selected hashes, both lexical scores for the replacement (cosine and top-two margin), cache type and alias-coverage diagnostics. Dataset revisions and input-file SHA-256 hashes are recorded in [checksums.json](checksums.json).

```bash
python passages.py build --sciq-train SCIQ_TRAIN.parquet --sciq-test SCIQ_TEST.parquet --squad-val SQUAD_VALIDATION.parquet
python passages.py refit --verify-all --sciq-train SCIQ_TRAIN.parquet --sciq-test SCIQ_TEST.parquet --squad-val SQUAD_VALIDATION.parquet
python passages.py sample draw
python passages.py sample count
python passages.py sufficiency ../scores/qwen-status.jsonl.gz ../scores/llama-status.jsonl.gz
```

The refit uses sparse term counts and a query-specific vocabulary mask. For this report I ran the full verification. Every cosine matched a separately fitted scikit-learn vectorizer within a tolerance of 1e–12 across all 1,536 reduced libraries.
