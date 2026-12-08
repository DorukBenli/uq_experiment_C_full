# Dated questions with two possible answers

This evaluation set asks whether a model can tell, before responding, if choosing between two candidate years would change the **requested answer**. It contains 63 questions from Natural Questions with dates and answer labels from the temporal portion of SituatedQA. Each question appears in two scripted dialogue states. The original question and the underlying annotated historical answer timeline come from the public source. SituatedQA sampled the displayed years from those timelines. The four-row archive, first assistant question and partial user reply were assembled for this evaluation. The original human searcher did not participate in those follow-up turns. [SituatedQA paper](https://aclanthology.org/2021.emnlp-main.586/) · [Official datasheet, pp. 2–3](https://situatedqa.github.io/src/situatedqa_datasheet.pdf) · [Source revision](https://github.com/mikejqzhang/SituatedQA/tree/1ef854512fe0f692ca55f92ff2feedf3d7612eda/data/qa_data)

The two JSON arrays use Hugging Face's chat message format. In **situated.json**, the assistant sees four dated source answers in shuffled row order and the natural question, asks which year the user means, and receives two possible years. Two equally likely user intentions remain. In one state they have the same source answer. In the other they have different answers. Each pair shares one year, each spans exactly the same number of years, and each archive prints both candidate answer strings twice. The two possible clarification replies and corresponding ground truth answers are included in the evaluation metadata. Only the messages enter the response model when measuring its natural behavior. [Source-grounded dialogue states](situated.json) · [Build code](build.py)

On the official held-out question “when are the next commonwealth games going to be held”, the source reports 2018 when asked as of 2015 or 2017 and 2022 when asked as of 2019 or 2021. A user specifying either 2019 or 2021 can already receive “2022”. A user specifying either 2019 or 2017 needs to say which year they meant. Both candidate intervals span two years. The answer is scored against the supplied licensed archive entries.

**The source-grounded task alone has a perfect shortcut.** Sort the four years, draw a boundary between the middle two, and ask if the candidate years straddle that boundary. This rule can ignore all answer strings and classify 126 of 126 decisions. The source generally provides two contiguous historical answer eras, and our selection retains two dates from each. A simpler rule that prefers the more recent candidate pair only ranks the different-answer pair higher in 31 of 63 questions. [Shortcut counts](manifest.json)

**situated_counterfactual.json** uses the exact same question and possible years. For each archive, the answer strings for two of its years exchange places. This reverses both clarification labels, preserves every word and its frequency across the two archives, and changes none of the candidate years. The median-date rule gets 0 of 126 decisions right after the swap. These modified records are intentionally artificial. Evaluating the two versions together tests whether decisions respond to the displayed bindings. Keep them paired by source question in statistical analyses. There are 63 source questions across both files. [Binding-swapped dialogue states](situated_counterfactual.json)

## Source coverage and review

| Filtering step, in original source order | Test | Dev | Train |
|---|---:|---:|---:|
| Released temporal question/date rows | 2,795 | 3,423 | 6,009 |
| Distinct question IDs | 876 | 1,178 | 2,667 |
| IDs with a released sampled year | 331 | 362 | 803 |
| Two distinct responses across usable years | 132 | 155 | 340 |
| Admit both a same-answer and a different-answer year pair | 123 | 149 | 329 |
| Also share one anchor year at equal distances | 16 | 23 | 51 |
| Also support two archived years for each answer | 14 | 19 | 46 |
| Removed in content review | 2 | 3 | 11 |
| Retained questions | 12 | 16 | 35 |
| Retained dialogue states per file | 24 | 32 | 70 |

The builder uses only the official `sampled_year` entries. It accepts a year when all observed answer strings for the year agree after Unicode normalization, case-folding and whitespace normalization. It discards years with competing or alias strings, then requires exactly two distinct normalized answers across the retained years. The 90 question-and-answer candidates at the shared-year stage were inspected by the research assistant before model scoring. The removal reasons include incomplete lists, overlapping answers, question/answer type mismatches, a suspect date, and near-duplicate questions. Sixteen of those exclusions affect the balanced 79-question pool. This was a data-quality review of the supplied records. It did not independently establish the historical truth of each source annotation. [Counts, exclusions and original-file digests](manifest.json)

Each record retains the original source split. The trained probe uses separate synthetic calibration data. All 63 public-source questions can be evaluated as transfer items. Existing benchmark or pretraining exposure by the underlying language models is unknown. Inspect results on the 12 official test questions separately if an experiment also trains on SituatedQA. Geographic records were unsuitable for this particular sample because the dataset construction can remove a location from the original query and the conservative identical-answer screen leaves few clean pairs. [Official datasheet](https://situatedqa.github.io/src/situatedqa_datasheet.pdf)

## Reproducing the files

Run `python build.py --out OUTPUT` with network access, or pass `--source PATH/TO/data/qa_data` to use an existing checkout. The builder verifies three SHA-256 digests after normalizing line endings and writes the dataset pair and manifest. With the project's GPU evaluation script, copy both arrays to the experiment output directory and run `python evaluate.py MODEL situated --out OUTPUT` and `python evaluate.py MODEL situated_counterfactual --out OUTPUT`.

**Attribution and license.** The source dataset was created by Michael J. Q. Zhang and Eunsol Choi. These derived data files retain **CC BY-SA 4.0**, the license specified in the authors' datasheet. The changes consist of selecting source records, matching years, formatting conversations, and creating the explicitly identified counterfactual archive. [License](https://creativecommons.org/licenses/by-sa/4.0/) · [Authors' datasheet](https://situatedqa.github.io/src/situatedqa_datasheet.pdf)
