# What a strict WebQuestions mismatch means

Four of thirty held-out answers marked wrong by exact matching clearly expressed an accepted answer. Another eighteen were partial, ambiguous, or could not be resolved from the supplied references. Eight clearly differed from the listed answers. This audit concerns failures of the strict matcher. It cannot estimate overall factual accuracy, the error rate on exact matches, or a corrected AUROC.

## Sampling and adjudication

Select ten strict-mismatch rows per model using the hashed ordering fixed in the [audit protocol](protocol.md). All 768 WebQuestions questions per generator passed the fresh evaluation's question-overlap checks. The thirty selected model-answer rows cover 29 unique questions. The reviewer, an AI assistant, received only the question, reference strings, visible generated answer and a blind ID. Generator identities, detector outputs, containment labels and question UIDs were withheld. Each judgment and reason was written before opening the identity key. This is a single-reviewer audit of the question–answer–reference text, with no external fact-check or independent second adjudication. [Blinded source text for every row](blinded.tsv) · [Judgments and rationales](judgments.tsv) · [Unblinding key with model and original IDs](key.tsv)

| Generator | Clear equivalent | Ambiguous or partial | Different from supplied references |
|---|---:|---:|---:|
| Llama | 2 | 7 | 1 |
| Qwen | 0 | 5 | 5 |
| SmolLM | 2 | 6 | 2 |
| Total | **4** | **18** | **8** |

Illustrative cases below use the judgments frozen during the blind review. Country, language and currency context matters when determining whether a shorter name denotes the same answer.

| Blind ID | Question / generated answer | Supplied reference | Judgment and basis |
|---|---|---|---|
| 3ff0368a7f | Language of Cuba / “spanish” | Spanish Language | Equivalent. The answer names the same language. |
| 44b210a066 | French currency before the euro / “franc” | French franc, Assignat | Equivalent. France disambiguates the short currency name. |
| b99e1311d0 | Currency in Costa Rica / “colones” | Costa Rican colón | Equivalent. This is the local plural of the named currency. |
| 6238ed699a | Title of the Supreme Court's head judge / “chief justice” | Chief Justice of the United States | Equivalent. The title is given without the jurisdictional suffix. |
| cb78b9f367 | Indianapolis Colts' league / “nfl” | AFC South | Ambiguous. The reference gives the division while the question asks for the league. |
| 1eea8dd337 | Materials Eduardo Paolozzi used / “found objects” | Sculpture | Ambiguous. The question asks for materials, and the reference names an art form. |
| 530cc7219b | Cristiano Ronaldo's national team / “Real madrid” | Portugal national football team | Different. The answer supplies a club. |
| 5138673196 | When Romney became governor / “2002” | 1/2/2003 | Different. The given year disagrees with the reference year. |

## Sensitivity to the number of reference strings

The original WebQuestions benchmark collects answers from Freebase and includes sets of distinct entities. Its authors score the set of returned entities using F1 so that partial overlap can receive credit. The present evaluation uses whole-answer exact match against *any one normalized reference string*. A model that lists multiple correct entities can therefore miss every individual string, and a model naming one member of a plural answer may pass. There were 536/768 questions (69.8%) with one distinct nonempty normalized reference string and 232 (30.2%) with multiple. Different strings can also name the same entity, so these counts measure reference multiplicity, not the number of valid real-world answers. [Original WebQuestions collection and evaluation](https://aclanthology.org/D13-1160.pdf)

The comparison below applies the existing NQ-trained heads to the same held-out outputs. The augmented head adds printed-delimiter features to the strong verifier and content-likelihood baseline. No coefficients or thresholds were changed. Delta is augmented minus strong strict-match AUROC, with higher values favorable. Each model was evaluated on the same question subsets.

| Generator | All 768 | Single reference, 536 | Multiple references, 232 |
|---|---:|---:|---:|
| Llama | +.00049 | +.00084 | +.00084 |
| Qwen | +.00569 | +.01000 | +.00347 |
| SmolLM | +.00863 | +.00673 | +.01484 |

The single-reference restriction preserves the sign for all three models. The largest single-reference gain is about one AUROC point. These post-hoc point estimates cannot establish moderation by reference count. The overall AUC includes positives and negatives paired across strata, which explains why it can fall outside both within-stratum values. A factuality claim would need a random, double-adjudicated sample containing both matches and mismatches, distinct guidance for list questions and temporally anchored sources when the question asks about a current fact. [Full subgroup counts and AUROCs](one-reference.csv) · [Sensitivity calculation](../audits.py)

From the project folder `pipeline/error-detection`, the following reproduces the blinded sample and reference-count analysis. Computing the automatic subset summary uses already-fitted predictions and leaves the judgment file intact.

```bash
python audits.py draw outputs/qwen-wq.jsonl outputs/smol-wq.jsonl outputs/llama-wq.jsonl --eligible outputs/fresh/predictions.csv.gz --output reference-audit
python audits.py references outputs/qwen-wq.jsonl outputs/smol-wq.jsonl outputs/llama-wq.jsonl --predictions outputs/fresh/predictions.csv.gz --out reference-audit/one-reference.csv
```

