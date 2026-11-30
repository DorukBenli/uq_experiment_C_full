# Detecting reference mismatches with independent passage evidence

Rescoring a model's original answer against its benchmark support passage improved error detection across two checkpoints and two test sets. Even after controlling for whether the answer appeared in the passage and how many answer tokens overlapped, model-based verification and likelihood added .030 to .052 AUROC. The prespecified extension using a topical distractor added between −.0009 and +.0007 AUROC. All four distractor intervals included zero. [Paired results](outputs/evidence/contrasts.csv) · [Figure](outputs/evidence/paired-effects.png)

## What was measured

Llama-3.1-8B base and Qwen2.5-1.5B base each answered 512 SciQ training, 512 SciQ test and 512 SQuAD validation questions without a passage. The estimators then scored the *same answer* against its original question alone, with the supplied evidence, and with an independently selected topical distractor. A TF-IDF ranker selected the most similar question-to-passage match from another support group. The linear models used only 512 SciQ training rows per checkpoint and target label. Neither source calibration nor model selection used held-out labels. Each reported test metric retains all 512 original generations. SciQ test had 512 distinct support clusters; SQuAD had 48 articles. Pointwise percentile intervals resample these clusters jointly across candidate detectors, conditioning on fitted source calibrators and the fixed distractor pool. [Scoring protocol](evidence-protocol.md) · [Analysis protocol](evidence-evaluation.md)

## Exact-match error detection

| Test set and checkpoint | Exact matches | No evidence AUROC | With lexical overlap | With full actual support | With distractor contrasts | Full support Brier | Errors among 256 accepted with full support |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciQ, Llama | 299/512 | .786 | .852 | .903 | .904 | .1075 | 32 |
| SciQ, Qwen | 248/512 | .832 | .894 | .941 | .940 | .0844 | 35 |
| SQuAD, Llama | 78/512 | .827 | .936 | .977 | .977 | .0426 | 178 |
| SQuAD, Qwen | 41/512 | .841 | .948 | .978 | .979 | .0316 | 215 |

The lexical fit adds normalized answer containment and token overlap with the real passage to the no-evidence verifier. The full support fit also adds the model's real-passage self-verification log odds and two answer-token likelihoods. Each point below compares these models on the same answers, with 95% paired intervals. A negative Brier change favors the added measurement.

| Test set and checkpoint | Add real passage scoring above lexical, ΔAUROC | ΔBrier | Add distractor above full actual support, ΔAUROC | ΔBrier |
|---|---:|---:|---:|---:|
| SciQ, Llama | +.0518 [.0330, .0728] | −.0415 [−.0551, −.0276] | +.0006 [−.0061, .0072] | −.0010 [−.0038, .0019] |
| SciQ, Qwen | +.0470 [.0312, .0639] | −.0433 [−.0565, −.0306] | −.0007 [−.0055, .0037] | +.0013 [−.0002, .0030] |
| SQuAD, Llama | +.0415 [.0259, .0573] | −.0363 [−.0482, −.0252] | −.0009 [−.0065, .0037] | +.0000 [−.0040, .0045] |
| SQuAD, Qwen | +.0303 [.0134, .0532] | −.0145 [−.0229, −.0069] | +.0007 [−.0019, .0035] | +.0012 [−.0005, .0029] |

Changing the target to whole-alias containment preserved the pattern in every condition. All four actual-support improvements above lexical overlap had positive AUROC lower bounds and negative Brier upper bounds. All corresponding distractor intervals crossed zero. No source/test question or passage hashes passed the exact-overlap exclusion. One SciQ question per checkpoint met the prespecified .90 character similarity threshold; repeating the distractor comparison after excluding it retained the original interpretation. [Metrics](outputs/evidence/metrics.csv) · [Overlap audit](outputs/evidence/near_overlap.csv) · [Sensitivity](outputs/evidence/near_overlap_contrasts.csv)

## Reading the estimates

On SQuAD the evidence-aware detector accepted every exact match by 50% coverage on both models. Even perfect ranking at that coverage yields 178 or 215 mismatches among 256 accepted answers because only 78 or 41 responses matched at all. Some SQuAD questions depend on the withheld article for interpretation. Deciding whether to answer at a fixed coverage therefore depends on the prevalence of acceptable answers as well as on the score's discrimination. The true-support confidence estimates averaged .162 for Llama and .087 for Qwen on SQuAD, compared with actual match rates .152 and .080. Source training prevalences were .590 and .486. These probability averages leave finer-grained calibration within subgroups unresolved. [All item probabilities](outputs/evidence/predictions.csv.gz)

The positive result requires a relevant passage at verification time. A closer deployment test would index a corpus without guaranteed coverage, retrieve evidence independently, and set an acceptance policy using the estimated probability of an unacceptable answer. Retrieval quality and self-verification are separate error sources. The topical-distractor result applies to this retrieval rule, these prompts, and the fixed feature set. Genuinely conflicting evidence and human-adjudicated factuality remain separate experiments.
