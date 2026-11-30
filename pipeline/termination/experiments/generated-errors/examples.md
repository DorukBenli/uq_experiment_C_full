# What can five agreeing answers mean?

Two NQ-Open validation questions illustrate why a repeated answer that fails string matching needs factual review. Both examples come from the 768-question runs. Each checkpoint supplied one greedy answer and four stochastic draws per question. The stop probability below was measured after the greedy answer, immediately before its newline.

| Validation row | Question | Qwen2.5-1.5B | SmolLM2-1.7B |
|---:|---|---|---|
| 2373 | When did the movie *The Breakfast Club* come out? | All five answered **1975**. Greedy stop probability 0.977. | All five answered **1985**. Greedy stop probability 0.957. |
| 430 | What is the group that officially elects the president of the United States called? | All five answered **electoral college** after normalization. Two draws included the article “the.” Greedy stop probability 0.993. | All five answered **electoral college** verbatim. Greedy stop probability 0.977. |

**Row 2373 is a repeated factual error for Qwen.** Universal Pictures lists the film's release year as 1985. NQ-Open accepts both the year and the full February 1985 date. Both checkpoints consistently ended their answer with high probability, while only SmolLM2 supplied the right year. [Universal Pictures film record](https://www.universalpicturesathome.com/movies/the-breakfast-club)

**Row 430 is a scoring miss for both checkpoints.** The U.S. government calls the institution the Electoral College. The question itself supplies its national context. The two reference aliases both contain “U.S.”, so even the forgiving containment rule scores the shorter answer as wrong. It checks whether the prediction contains an entire reference alias. [U.S. government explanation](https://www.usa.gov/electoral-college) · [National Archives](https://www.archives.gov/electoral-college/about)

These examples were selected after reviewing mismatches in the agreement subgroup. Estimating their relative frequency would require an independently reviewed sample. The reported benchmark metrics retain the original automatic labels. Rechecking all 7,680 generated strings reproduced the stored exact-match, containment and agreement labels. Independent positive/negative pair counts reproduced the reported AUROC points, and resampling question multiplicities reproduced the paired stop-minus-content AUROC intervals for both labels and both evaluation groups. The 192-question pilot is contained in the 768-question cohort. [Qwen raw responses](outputs/qwen-generated768.json) · [SmolLM2 raw responses](outputs/smol-generated768.json) · [Overall estimates](outputs/analysis.json)
