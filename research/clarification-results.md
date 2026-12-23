# When does another question help identify the user's goal?

ClariQ results · 19 December 2026 · Follow-up to [When Should a Language Model Ask Again?](../technical-report/when-should-a-language-model-ask-again.pdf)

**Use prior intent entropy to decide where to ask, and keep the full reply when interpreting the answer.** With a budget of one follow-up per two conversations, none of the tested alternatives consistently improved on entropy across both models and both turns. The biggest observed benefit came after the reply arrived. On 324 eligible third exchanges, reading the whole reply instead of just its leading yes or no improved assigned-goal accuracy by **6.46 percentage points for Qwen and 6.31 for Llama**.

| Question | Main result |
| --- | --- |
| Can a forecast of yes, no or other identify useful questions? | On the second exchange, predicted decision gain ranked 1.85 points below entropy for Qwen and 2.31 below for Llama. It assigned zero to 397 and 425 of 450 cases. |
| Does a learned estimate of repairs minus new errors help? | Held-out differences ranged from −0.56 to +0.13 points. All four intervals included zero. |
| Can a second model or an evidence check improve selection? | The equal blend gained 0.76 points for Llama on turn two. Six topics improved, one declined and 44 were unchanged. The gain did not replicate on Qwen. |

[Study design](#study-design) · [Reply forecasts](#reply-forecasts) · [Reply wording and calibration](#reply-wording-and-calibration) · [Expected accuracy gain](#expected-accuracy-gain) · [Second opinions](#second-opinions) · [Interpretation](#interpretation) · [Code and reproduction](#code-and-reproduction)

## Study design

Consider a request with several plausible meanings. The assistant assigns a probability to each candidate goal and picks the most likely one. We call the model performing that task the **reader**. A follow-up can repair an incorrect choice or turn a correct choice into an error. Its net value depends on both events.

**Data and outcome.** [ClariQ crowdworkers](https://aclanthology.org/2021.emnlp-main.367.pdf) answered in an assigned role. Different workers could contribute to successive turns. We removed 19 single-goal records and 30 repeated exchanges from 499 records, retaining 450 second exchanges across 51 topics with two to eight goals each. They have 427 distinct visible histories through the second question. We retained separate recorded outcomes with their episode weights. The 449 complete third exchanges have distinct visible histories through the third question. Correctness means selecting the assigned goal. A harmful change means losing a previously correct choice on that key.

**Models and information.** We used Qwen2.5-7B-Instruct as the primary reader and Llama-3.1-8B-Instruct for replication. We reused the original second-turn reader predictions and ran new inference on an NVIDIA RTX PRO 6000 Blackwell Server Edition in Colab. Forecast prompts included the proposed question and one hypothetical goal at a time. They excluded the observed reply and the answer key. We normalized probabilities across offered letters, reversed the menus, aligned them and averaged probabilities before scoring. For each record, the prior comes from the reader after the preceding exchange. Each model required 4,932 forecast prompts on turn two and 4,920 on turn three. Entropy reuses the prior and costs no additional forecast passes.

**Budget and metric.** Within each topic we selected half the exchanges in expectation. A tie at the cutoff shared the remaining budget uniformly. For initial correctness $a$, full-exchange correctness $f$ and selection probability $w$, the outcome is $a+w(f-a)$. We averaged within topics, then gave each topic equal weight. The budget matches the number of exchanges. Inference costs vary across methods. Counts refer to individual records. Paired 95% percentile intervals use 10,000 topic resamples with seed 9421. We compute differences before rounding. Secondary comparisons have no multiplicity adjustment.

**Timing.** The first protocol preceded joining the new forecasts to known second-turn outcomes. We chose the third-turn test after inspecting turn two and before obtaining the new third-turn outcomes. Every third-turn case starts with both earlier exchanges regardless of prior selection. The reader comparison followed discovery of the second-turn wording effect. We specified it before scoring the third-turn literals, when the full-text outcomes were already known. These exploratory tests reuse topics and histories.

We used the same conversations and scoring rule for the second-opinion study. Each model completed a 12-prompt pilot and 1,798 full-run prompts for the evidence check. These experiments compare separate decisions at each turn. They do not simulate a policy that asks two questions in sequence.

## Reply forecasts

Let $p_i$ be the reader's probability of goal $i$ before the proposed question. Let $k$ be its current top choice. The baseline ranks conversations by entropy $H(p)=-\sum_i p_i\log p_i$, using natural logarithms. A second baseline uses the estimated chance of error $U=1-p_k$. Neither uses the proposed question.

For each possible goal, we ask the model how likely the answer is to fall into each of three categories, **yes**, **no** and **other**. Write $C_{ir}$ for the probability of category $r$ under goal $i$, and $J_{ir}=p_iC_{ir}$ for their joint probability. Each column $x_r=J_{\cdot r}$ contains the probability mass available to each goal after that reply.

### Expected gain in top-choice accuracy

An ideal reader chooses the largest entry in each column. Its expected improvement is

$$
B=\sum_r\max_i J_{ir}-p_k
 =\sum_r\big(\max_i J_{ir}-J_{kr}\big).
$$

The second equality holds because the entries in row $k$ sum to $p_k$. Every term is nonnegative. Therefore $0\le B\le U$, and **$B=0$ exactly when the original choice remains among the best choices for every possible reply**. A tie with the leader earns no improvement.

Suppose the reader gives two goals probabilities of 90% and 10%. The chance of a yes is 60% under the first goal and 40% under the second. A no lowers the probability of the first goal to $0.36/(0.36+0.06)=85.7\%$. A yes raises it to 93.1%. The decision stays the same either way, so $B=0$. With equal priors and the same reply probabilities, $B=0.10$.

The categories matter. Merging replies cannot increase $B$, because the maximum of a sum cannot exceed the sum of the maxima. If we split only **other** into finer replies, let $m_o$ be its total mass and $M_o$ its largest entry. The refined gain lies in

$$
[B,\ B+m_o-M_o].
$$

An uninformative split attains the lower bound. A split revealing the goal within that category attains the upper bound. These are sharp bounds for an ideal reader under a specified probability model. A language model reading actual text can also make new mistakes.

### Rewarding changes in confidence

We next used the expected improvement in a [pseudospherical scoring rule](https://www.eecs.harvard.edu/cs286r/courses/fall10/papers/Gneiting07.pdf). [Borgonovo et al., Eq. 28](https://dec.unibocconi.eu/sites/default/files/files/media/attachments/Plischke%2520Paper20180202104631.pdf) give the corresponding value of information. For $1<q<\infty$, its finite form is

$$
S_q=\sum_r\lVert x_r\rVert_q-\lVert p\rVert_q .
$$

The triangle inequality makes this nonnegative. Equality requires all nonzero columns to be proportional, which means all goals with positive prior probability predict the same reply distribution. Any difference between those distributions earns some credit. As $q$ grows without bound, $S_q$ approaches $B$. As $q$ approaches one from above, $S_q/(q-1)$ approaches the mutual information between goal and reply, measured in nats.

We fixed $q=2$ for the third exchange. In the 90/10 example, $S_2$ is 0.00091 and mutual information is 0.00728 nats. Both detect the distinction. Neither number guarantees a correction. The [implementation](reply-value/code/spherical.py) uses squared terms to avoid subtracting nearly equal norms. Tiny positive values can still reflect uncertainty in the model probabilities.

### Allowing the reader to make mistakes

We also measured how the reader would decide after the literal answers Yes and No. Let $d_r$ be the resulting choice, with $d_{\mathrm{other}}=k$ as a fallback. Its modeled gain is $G=\sum_r J_{d_r r}-p_k$. Since each chosen entry is at most the column maximum, $G\le B$. It can be negative. This tests whether anticipating errors by this particular reader improves selection.

### Accuracy at the half budget

The table gives topic-average accuracy in percent at the same half budget. The second-turn spherical and tie-breaking analyses were retrospective. The column headed $B\to H$ keeps all positive ranks and uses entropy to order only the zero scores. Random selection gives each case a 50% chance.

| Exchange and reader | Random | Entropy | Error risk | $B$ | $B\to H$ | Mutual information | $S_2$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Second · Qwen | 87.31 | 90.58 | 90.58 | 88.72 | 90.58 | 90.67 | 90.51 |
| Second · Llama | 86.77 | 89.47 | 89.65 | 87.15 | 89.71 | 88.20 | 88.69 |
| Third · Qwen | 91.97 | 92.83 | 92.83 | 92.60 | 92.83 | 92.71 | 92.42 |
| Third · Llama | 92.47 | 94.71 | 94.55 | 92.93 | 94.55 | 94.18 | 94.32 |

**The first hypothesis failed.** On turn two, $B$ trailed entropy by 1.85 percentage points for Qwen (95% interval for the difference −3.46 to −0.26) and 2.31 for Llama (−4.25 to −0.53). Both readers started with 81 errors. Entropy selected 79.5% and 79.0% of them, versus 64.5% and 54.6% for $B$. Modeling the reader's own decisions with $G$ also fell short of entropy by 2.87 and 3.25 points.

| Second-exchange diagnostic | Qwen | Llama |
|---|---:|---:|
| Exactly zero predicted gain | 397 / 450 | 425 / 450 |
| Expected questions spent among zeros | 172 / 225 | 201 / 225 |
| Actual repairs among zeros | 32 / 51 | 44 / 50 |
| Accuracy recovered by ordering zeros with entropy, points | +1.85 [0.26, 3.46] | +2.56 [0.91, 4.43] |

Removing the numerical cutoff left the zero counts and allocations unchanged. Breaking zero ties by entropy reproduced entropy's weights exactly for Qwen and changed only two Llama weights. This explains how the selection rule lost accuracy at this budget. It leaves the source of the forecast errors unresolved.

The question itself can move the reader. Let $b$ be correctness after seeing the second question alone. Applying the same selection-weight difference to $b-a$ and $f-b$ splits the $B$ versus entropy comparison into question and reply components. These were +0.47 and −2.32 points for Qwen, and +0.91 and −3.23 for Llama. The main outcome covers the full exchange. We lack a question-only measurement on turn three.

**The smoother score gave mixed results.** On the third exchange $S_2-B$ was −0.18 points [−1.17, +0.69] for Qwen and +1.39 [+0.35, +2.51] for Llama. Relative to entropy the differences were −0.41 [−1.06, 0.00] and −0.39 [−1.11, 0.00]. Only four Qwen and three Llama changes in correctness received different weights under $S_2$ and entropy. These sparse differences leave little precision for comparing close rules.

In additional controls, ranking by $1-\lVert p\rVert_2$ alone matched or exceeded the $S_2$ point estimate in all four comparisons. Shuffling which goal received each forecast 1,000 times within conversations gave no clear benefit to the original alignment. We found little evidence that these goal-specific forecasts added useful information for selection.

## Reply wording and calibration

### The reader uses more than the first word

We held the reader, question, history and candidate goals fixed. We replaced each qualifying answer with the matching single word Yes or No. The rule required a leading yes or no and excluded replies containing both standalone words. This left 275 second replies and 324 third replies, each spanning 50 topics. The comparison uses every qualifying case, with no allocation budget.

| Exchange and reader | Correct with full text | Correct with one word | Only full correct / only literal correct | Full minus literal, points |
|---|---:|---:|---:|---:|
| Third · Qwen | 300 / 324 | 280 / 324 | 25 / 5 | **+6.46 [3.28, 9.81]** |
| Third · Llama | 307 / 324 | 285 / 324 | 24 / 2 | **+6.31 [3.15, 9.72]** |
| Second · Qwen, discovery | 250 / 275 | 213 / 275 | 38 / 1 | +10.61 [6.21, 15.41] |
| Second · Llama, discovery | 248 / 275 | 215 / 275 | 35 / 2 | +10.71 [6.55, 15.18] |

On turn three, each reader started with 30 errors in this subset. Qwen repaired 19 with the full reply and four with the literal. Llama repaired 18 and four. Full replies also introduced fewer errors, 13 versus 18 for Qwen and five versus 13 for Llama.

Among cases with $B=0$, full text gained **4.33 points [1.67, 7.29]** for Qwen and **6.00 [3.18, 9.06]** for Llama. Only full text repaired eight of 17 initial errors and 11 of 21, respectively. The zero group already contained 298 and 307 of the 324 cases. Outside it, full text alone repaired seven of 13 and four of nine errors. These counts establish that some zero cases were recoverable. They give no evidence of an unusual concentration there.

**What changed in the input?** The substitution can change punctuation, emphasis, negation and specificity together. Among nine third replies without another letter or digit after the leading word, one Llama prediction changed. Exact-string matches produced no disagreements. Repeating both second-turn conditions together on Blackwell gave gains of +10.61 and +10.94 points, close to the original comparison across L4 and Blackwell runs.

### Prior confidence determines when the score becomes positive

The original readers' mean estimated error rates on turn two were 5.1% and 7.0%. Both actually missed 18% of records. To isolate sensitivity to prior confidence we softened the prior to $p_i(T)\propto p_i^{1/T}$, holding the forecast and observed reader choices fixed. A challenger wins if its reply likelihood ratio exceeds the softened prior odds. For positive probabilities, the first possible switch occurs strictly above

$$
T_*=\min_{i,r:\ p_i>0,\ C_{ir}>C_{kr}}
\frac{\log(p_k/p_i)}{\log(C_{ir}/C_{kr})}.
$$

At equality the challenger ties. An empty minimum gives infinity. A qualifying challenger with a tied prior or zero incumbent likelihood gives threshold zero. In the 90/10 example the threshold is $\log 9/\log 1.5\approx5.419$. The [implementation](reply-value/code/temperature.py) checks the switch condition against the computed gains.

We fitted a temperature between 1 and 100 on the other 50 topics for each held-out topic, minimizing the average negative log probability of the assigned goal. This uses supervision. The intervals condition on the fitted temperatures.

| Exchange and reader | Mean log loss in nats, original → fitted | Zero scores, original → fitted | Fitted $B$ minus original entropy, points |
|---|---:|---:|---:|
| Second · Qwen | 2.555 → 0.623 | 397 → 103 | −2.12 [−3.61, −0.82] |
| Second · Llama | 0.979 → 0.625 | 425 → 388 | −1.80 [−3.45, −0.31] |
| Third · Qwen | 0.982 → 0.317 | 412 → 155 | +0.44 [−0.29, +1.31] |
| Third · Llama | 0.378 → 0.316 | 428 → 418 | −1.58 [−2.63, −0.61] |

For Qwen, softening the prior removed 294 second-turn zeros and greatly improved log loss. The allocation still trailed entropy. Here, reducing the number of ties did little to identify which exchanges would help.

## Expected accuracy gain

The original decision gain $B$ assumes a reader who chooses the most probable goal after each reply. We also fitted a score that allows the actual reader to make new errors. For the conversation so far $x$ and the proposed question $q$, the predicted gain per 100 similar conversations is

$$
S(x,q)=100\left[\widehat P(\text{wrong}\to\text{right}\mid x,q)
-\widehat P(\text{right}\to\text{wrong}\mid x,q)\right].
$$

If we expect 12 corrections and three new errors per 100 conversations, the score is **+9 points**. An unchanged outcome contributes zero, including a switch between two incorrect choices. A helpful detail counts through its effect on correctness. Counting the detail separately could reward information that never changes the answer.

Let $A$ and $F$ be binary indicators of correctness before and after the exchange. The difference $F-A$ takes values $+1$, $0$ and $-1$. Taking its conditional expectation gives the formula above, equivalently the predicted decrease in error probability in percentage points. Its range is $[-100,100]$.

With a fixed budget of equal-cost, independent exchanges, choose the highest scores. Swapping a selected lower score for an unselected higher one increases predicted total accuracy. With optional questions and a cost expressed in accuracy points, ask when the score exceeds that cost if the estimates are well calibrated. The data below support caution with absolute thresholds.

The estimator uses one three-outcome logistic regression with two pre-reply inputs. The first is log entropy of the prior, using an entropy floor of $10^{-12}$. The second is the total variation distance between the reply forecasts for the two leading goals, half the sum of absolute differences between their three probabilities. That distance is zero when the goals predict identical replies and one when their predicted reply categories never overlap. It measures how well the categories separate the goals. It cannot directly measure elaboration within a category.

We held out all records of one topic at a time. Each evaluation fit used the other 50 topics for the same reader and turn. The [scoring function](reply-value/code/expected_gain.py) uses a separate all-topic fit for future predictions. The table uses only held-out predictions and the original half budget within each topic. Accuracy averages topics equally. Differences use 10,000 paired topic resamples conditional on the fits.

| Exchange and reader | Gain ranking | Entropy ranking | Difference in points, 95% interval |
|---|---:|---:|---:|
| Second · Qwen | 90.71% | 90.58% | +0.13 [−1.30, +1.57] |
| Second · Llama | 89.23% | 89.47% | −0.24 [−1.07, +0.37] |
| Third · Qwen | 92.27% | 92.83% | −0.56 [−1.27, 0.00] |
| Third · Llama | 94.27% | 94.71% | −0.45 [−1.05, 0.00] |

The fitted score showed no reliable ranking improvement. Absolute values also need calibration. For example, on 94 second-turn Qwen cases scored at least +15, the model predicted +32.03 points on average. The recorded exchanges yielded 29 repairs and seven new errors, or +23.40 points. The model overestimated that group's gain by 8.63 points.

<details>
<summary>Using the fitted score in Python</summary>

After running the reply-value analysis, run this example in the replay’s `reply-value/` directory. The scoring function reads `experiments/results/expected-gain-models.json` and needs only the Python standard library for prediction.

```python
import sys
sys.path.insert(0, "code")
from expected_gain import score

value = score(
    prior=[0.90, 0.10],
    replies=[[0.60, 0.40, 0.00], [0.40, 0.60, 0.00]],
    model="qwen",
    turn=2,
)
print(round(value, 2))  # 30.38
```

The inputs here are illustrative. Provide one prior probability and one row of predicted yes, no and other probabilities per candidate goal, in matching order. Use the reader and turn that produced the forecasts. The available fits are Qwen and Llama for turns two and three. Give the model name in lowercase.

</details>

## Second opinions

Can a second reader catch confident mistakes? We tested two signals that use only the history, the candidate goals and the reader's current choice. Neither sees the proposed question, the user's next reply or the answer key.

**Two-reader support.** Let $s_i$ be the other model's probability for goal $i$. Score the original reader's own choice by $R=1-(p_k+s_k)/2$. This rises when either model withholds support. It can stay small if both models confidently make the same mistake. The second reader never takes over the decision.

**Direct evidence check.** Show the model the completed conversation, the menu of goals and its current choice as a hypothesis. Ask whether the user's words distinguish that choice from every alternative. The insufficient label covers ambiguity and evidence for a different goal. Let $D$ be the mean log odds of insufficient versus sufficient evidence across two presentations. We reversed the menu and swapped the judgment letters together. This required two extra model evaluations per case.

The single combined score we investigated was

$$
S_a=(1-a)\,\mathrm{rank}(H)+a\,\mathrm{rank}(D),\qquad 0\leq a\leq1.
$$

Ranks increase within a topic. Tied cases get their average rank. The calculation needs a batch of conversations from the same topic. Equal weights give $a=1/2$. At $a=0$ the score ranks cases exactly as entropy does. This construction makes the units of the two inputs irrelevant. It does not yield a probability of improvement.

The primary comparison was two-reader support versus entropy on Qwen's second exchange. The evidence check was secondary. The blend experiment followed inspection of both results. To fit the weight for each topic we searched only the other 50 topics, separately for each reader and turn. Each candidate weight was evaluated at the same half budget. In a tie we chose the smallest candidate weight. The fixed equal blend provides an unfitted comparison.

### How each score compared with entropy

Entropy achieved 90.58% and 89.47% accuracy on the second exchange for Qwen and Llama, respectively, and 92.83% and 94.71% on the third. On the primary test, two-reader support trailed entropy by 0.27 points, with a paired 95% interval from −0.91 to +0.31. It beat random selection by 2.99 points. The readers disagreed on the initial goal in 38 of 450 second exchanges.

Entries give **percentage-point differences from entropy** with 95% paired intervals. A positive value favors the alternative. The fitted blend holds out one topic at a time.

| Exchange and reader | Two-reader support | Direct check | Equal blend | Fitted blend |
| --- | ---: | ---: | ---: | ---: |
| Second · Qwen | −0.27 [−0.91, +0.31] | −0.54 [−1.94, +0.71] | −0.42 [−1.18, +0.19] | −0.62 [−1.49, 0.00] |
| Second · Llama | +0.19 [−0.16, +0.65] | −0.10 [−1.24, +1.01] | +0.76 [+0.12, +1.52] | +0.42 [−0.29, +1.21] |
| Third · Qwen | −0.04 [−1.18, +1.15] | +0.64 [−0.68, +2.21] | +0.03 [−0.65, +0.69] | +0.59 [−0.58, +1.94] |
| Third · Llama | −0.27 [−0.71, 0.00] | +0.39 [0.00, +0.96] | +0.04 [−0.20, +0.33] | +0.33 [0.00, +0.87] |

Each cell below counts **improved / worse / unchanged topics** relative to entropy, out of 51.

| Exchange and reader | Two-reader support | Direct check | Equal blend | Fitted blend |
| --- | ---: | ---: | ---: | ---: |
| Second · Qwen | 3 / 5 / 43 | 2 / 6 / 43 | 2 / 4 / 45 | 0 / 3 / 48 |
| Second · Llama | 2 / 1 / 48 | 5 / 5 / 41 | 6 / 1 / 44 | 5 / 3 / 43 |
| Third · Qwen | 5 / 4 / 42 | 4 / 3 / 44 | 3 / 2 / 46 | 4 / 3 / 44 |
| Third · Llama | 0 / 2 / 49 | 3 / 0 / 48 | 1 / 1 / 49 | 2 / 0 / 49 |

Across these 16 comparisons, only two to ten topics changed in net value. A bootstrap resample can miss every contributing topic. The intervals condition on the recorded outputs and fitted weights. Training folds overlap, and the intervals omit variation from refitting.

The direct check beat the earlier explicit ask-or-stop prompt by 2.41 points on Qwen and 2.07 on Llama at turn two. The action prompt also saw the upcoming question. The comparison cannot isolate the effect of wording. Other controls included the peer's support alone, pooled entropy, top-choice risk, disagreement, full-vocabulary entropy and random selection.

### Most compared mistakes never compete

Among Qwen's 81 initial mistakes at turn two, the next recorded exchange corrected 51 and left 30 wrong. Comparing every repaired case with every persistent error creates $51\times30=1{,}530$ pairs. We count a win when the repaired case has a higher score and give a tie half credit. This is the area under the receiver operating characteristic curve for identifying repairs among mistakes.

| Reader and exchange | All pairs, direct check | Same-topic pairs | Topics with such pairs | Same-topic direct check | Same-topic entropy |
|---|---:|---:|---:|---:|---:|
| Qwen · second | 66.8% | 35 | 15 | 51.4% | 45.7% |
| Llama · second | 51.6% | 40 | 15 | 51.3% | 47.5% |
| Qwen · third | 60.4% | 11 | 5 | 72.7% | 81.8% |
| Llama · third | 64.9% | 12 | 7 | 79.2% | 66.7% |

For Qwen's second exchange, 1,495 pairs compared different topics. Among the 35 remaining pairs the direct check won 16, tied four and lost 15. These pairs reuse mistakes, so even the small counts overstate the number of independent observations. A better ordering only matters to the allocation if it moves a case across the cutoff. Switching from entropy to the direct check changed 176 selection probabilities. Just 18 of those cases changed correctness after the exchange. Eight topics changed in net value.

### Separating error detection from selecting repairs

Let $x_i$ be the change in selection probability relative to entropy and $d_i=F_i-A_i$. Within each topic, average $x_i$ separately for initially correct and initially incorrect cases, giving $m_i$. The accuracy difference splits exactly into two terms.

$$
\Delta V=\langle m_i d_i\rangle+\langle(x_i-m_i)d_i\rangle.
$$

The brackets denote the same topic-balanced average used for accuracy. The first term measures the effect of moving more or fewer questions to initial errors while treating cases of the same starting correctness alike. The residual measures which cases receive those questions within each group. It includes both repairs and errors avoided. This diagnostic requires labels and is available only after evaluation.

| Second exchange | Total change | From reallocating questions to errors | Residual within groups, 95% interval |
|---|---:|---:|---:|
| Qwen · direct check | −0.535 | −0.609 | +0.074 [−0.901, +1.011] |
| Qwen · equal blend | −0.419 | −0.158 | −0.261 [−0.723, +0.136] |
| Llama · direct check | −0.098 | +0.168 | −0.267 [−0.881, +0.274] |
| Llama · equal blend | +0.760 | +0.829 | −0.069 [−0.442, +0.323] |

All entries are percentage points. Rounding can affect the sums. On Llama the equal blend selected 4.43 more repairs in expectation across the 450 episodes, with no net increase in selected harmful exchanges. The topic-balanced gain had an unadjusted interval of +0.123 to +1.519 points. Six topics improved and one declined. A separate two-sided sign-flip test assuming symmetric independent topic differences yielded $p=0.03125$. Holm adjustment over the four equal-blend comparisons gave $p=0.125$. This post hoc check does not account for every research choice. The complete decomposition shows that all eight direct-check and equal-blend residual intervals across both turns include zero.

### Searching all blend weights

For a fixed pair of conversations the difference between their blended scores is linear in $a$. Their order can change only where the lines cross. We evaluated the endpoints, every crossing and one point between each consecutive pair of crossings. Exact ties matter because the remaining budget is shared. The [exact search](intent-consensus/code/blend.py) covered 281 representatives on the combined grid. Related methods appear in [work on linear ranker optimization](https://doi.org/10.1007/s10791-009-9112-1) and [Yan's analysis of ranking bounds](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/yan-rong-thesis.pdf).

**On Qwen's second exchange, entropy alone attained the maximum under the original averaged judgments and tie rule.** For any evidence weight between zero and one tenth, 19 allocation weights changed. The nine affected correctness transitions were all repairs in groups tied on entropy with identical visible histories. The resulting loss was 0.065 points. Averaging predictions for identical inputs removed that small jump. Weights from zero up to but excluding one quarter then tied entropy.

The finding is sensitive to presentation. Using each judgment orientation separately allowed hindsight gains of 0.20 and 0.07 points on Qwen's second exchange. Both fitted comparisons still favored entropy. The menu and action letters changed together, so their individual effects are unknown. On Llama's second exchange, averaging repeated histories gave a fitted gain of **1.08 points [0.35, 1.93]** across seven improved topics and 44 unchanged. This favorable sensitivity result was examined after seeing the data and did not replicate on Qwen. All presentation checks retain the original average as the main comparison.

We also calculated an optimistic ceiling for rules that never lower a case's priority when both scores rise. In each topic we allowed any selection probabilities satisfying this ordering and the quota, then used the known outcomes to maximize accuracy. The resulting [linear program](intent-consensus/audit/bounds.py) permits fractional allocations that a single scoring rule might never produce. For Qwen at turn two its ceiling was 92.29%, 1.72 points above entropy. Thus the result for linear rank blends leaves open the possibility of a better nonlinear rule.

## Interpretation

The practical choice here is to use prior uncertainty for allocating a fixed budget and preserve the full reply for interpretation. A zero forecast warrants caution whenever the model restricts replies to a few categories. The paired result establishes sensitivity to wording after a reply arrives. It cannot identify how much of the selection shortfall came from coarse categories, biased forecasts, overconfident priors or reader behavior.

The Llama result shows why a score can help by finding more initial mistakes even if it struggles to distinguish which mistakes a reply will repair. The next test should freeze the score and evaluate on unseen topics with the same inference budget. Compare against entropy and a prior-only error predictor, and count both repairs and new errors.

Only one historical reply is available for each question. We cannot infer how people would answer alternative questions or respond to a forced one-word format. A blinded AI audit of 40 selected disagreements flagged three possible tensions with the assigned role and four pragmatic ambiguities. This targeted sample cannot estimate their prevalence. Assigned-goal accuracy also leaves user satisfaction and burden unmeasured. Public training exposure, prompt order and numerical variation remain possible influences. The intervals condition on the recorded outputs and omit uncertainty from model and analysis selection.

Both main studies received two rounds of internal review. The first study added the matched wording and calibration checks. The second added the within-topic comparisons, presentation checks and counts of topics driving each result. The expected accuracy gain analysis was exploratory and followed the reply-value reviews. The internal reviews do not establish external validation.

### Related work

[Suri et al., Eq. 3](https://aclanthology.org/2026.findings-acl.2028.pdf) use expected improvement in the largest probability for clarification in a tool domain. [Zhang and Choi, §5](https://aclanthology.org/2025.findings-naacl.306.pdf) evaluate asking under budgets using simulated answer clusters. Here the question is fixed by the historical record. We rank conversations and make no performance comparison with free-text simulation.

[Conf-Gen, §6.3 and Appendix E.3](https://arxiv.org/html/2605.28920) use the same collection to study a constructed stopping target. [Sekulić et al., §3.3](https://arxiv.org/html/2401.11463v1) show how elaborations can make a negative reply useful for retrieval. [Krasakis et al.](https://arxiv.org/pdf/2008.03717) compare answer length and polarity groups, while [Rahmani et al.](https://aclanthology.org/2024.findings-eacl.84.pdf) study usefulness in relation to search satisfaction. Our contribution is a paired comparison within each recorded exchange. We locate corrections among cases the forecast assigns zero value and test prior confidence separately.

Fixed-answer verification and model ensembles have precedents. [Kadavath et al.](https://arxiv.org/abs/2207.05221) study a model's assessment of a proposed answer. [Sun et al.](https://openreview.net/pdf?id=LpBlkATV24M) examine ensemble support for an answer, and [Gorbett and Jana](https://arxiv.org/html/2603.25450) use a second model to assess a fixed output. Our second-opinion comparison holds the question and the original reader's decision rule fixed.

## Code and reproduction

| Analysis | Source |
| --- | --- |
| Forecasts and budget allocation | [Scoring rules](reply-value/code/scores.py), [second exchange](reply-value/code/analyze.py), [third exchange](reply-value/code/extension.py) |
| Reply wording and learned gain | [Literal replies](reply-value/code/literal.py), [expected gain](reply-value/code/expected_gain.py), [independent checks](reply-value/audit/gain_check.py) |
| Second opinions and evidence | [Reader consensus](intent-consensus/code/consensus.py), [prompt](intent-consensus/gpu/evidence.py), [evidence score](intent-consensus/code/insufficient.py) |
| Allocation and sensitivity | [Changes in selection](intent-consensus/code/leverage.py), [sensitivity](intent-consensus/code/sensitivity.py), [topic checks](intent-consensus/audit/independent-t12.py) |

The tested CPU environment used Python 3.12.1, NumPy 1.26.4, SciPy 1.17.0, scikit-learn 1.8.0, pandas 3.0.0 and Matplotlib 3.10.8. Run these score and allocation tests from the repository root without model checkpoints or saved predictions.

```sh
python research/reply-value/code/test_scores.py
python research/intent-consensus/code/tests.py
```

Full reproduction requires saved model predictions and audit inputs, which are excluded from Git. The [forecast notebook](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=6GGbS16gfZpF), [third-turn comparison](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=Q_y9bwoGmRY_) and [evidence notebook section](https://colab.research.google.com/drive/1uMjGjFVxTQiIM9G-Zp7xksFf2q6pDh5A#scrollTo=atcnKHviv_MT) document the original runs. Fresh inference requires checkpoint access and a compatible GPU. Numerical results can vary with hardware and batching.

Extract the original combined replay archive (`intent-consensus.zip`) in a separate directory. From the parent of the two extracted folders, run the commands below in order. The second study uses the case tables from the first.

```sh
python reply-value/reproduce.py
python intent-consensus/reproduce.py
```

The [reply-value replay](reply-value/reproduce.py) and [intent-consensus replay](intent-consensus/reproduce.py) verify the saved predictions and compare estimates with independent calculations. They retrieve two [pinned ClariQ tables](https://github.com/aliannejadi/ClariQ/tree/46885a544581a0af8aff0681d29e4971807e2912/data) if absent. For an offline run, place `test_with_labels.tsv` and `multi_turn_human_generated_data.tsv` in the extracted `reply-value/local-data/` first. The studies exclude source dialogue and TREC text from distribution. Review the upstream terms before reuse.
