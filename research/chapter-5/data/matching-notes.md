# Chapter 5 answer matching and clarification outcomes

**Use normalized exact aliases for the primary outcome.** Keep loose scoring as a separately labeled sensitivity analysis. The two rules can reverse the sign of a gain. The Dec 21 evaluator remains unavailable, so the sensitivity analysis cannot establish the cause of the historical anomaly.

## Audit before inference

The [D4 manifest](manifest.json) groups 42,572 evidence trials into 10,880 cases and 1,911 families. Each case contributes one key below after checking identity across evidence masks. Named and opaque versions, alternative record bindings and their complements remain separate cases. They share source families. This audit uses the keys alone. No generated answers or predictions are involved.

| Source | Families | Different-answer cases | Strict cross-credit | Loose cross-credit | Loose credit for one shared token |
|---|---:|---:|---:|---:|---:|
| SituatedQA | 254 | 1,860 | 0 | 76 | 224 |
| MultiWOZ | 36 | 72 | 0 | 0 | 0 |
| SGD | 339 | 678 | 0 | 0 | 84 |
| GeoNames | 966 | 2,672 | 0 | 0 | 2,668 |
| AmbigQA | 316 | 234 | 0 | 0 | 31 |
| Total | 1,911 | 5,516 | 0 | 76 | 3,007 |

Cross-credit means at least one complete accepted alias from one intent passes the other intent’s matcher. The last column tests whether any one token common to the two sets earns credit on both. These tests overlap. All 5,364 same-answer cases have equal normalized alias sets.

- **Temporal.** All 76 loose cross-credit cases come from 15 families. The screened development set contains 52 of 1,316 different-answer cases across 10 families. Flagged data contain 24 of 544 across 6 families. A family may include both kinds. The original source bindings alone yield 19 of 465. Different years, decimal fractions, and names such as George H. W. Bush and George W. Bush can pass for one another.
- **Locations.** In each of the named and opaque views, bare `America` earns both loose labels on 740 of 740 different-answer squares and 594 of 596 different-answer triads. The question requires a complete IANA identifier.
- **Boolean questions.** In each view, `Yes or no?` earns both loose labels on all 246 different-answer SGD and both different-answer MultiWOZ Boolean cases.
- **Multiple guesses.** Joining the first alias from each side with ` or ` earns both loose labels on all 5,516 different-answer cases. Strict matching accepts both on zero cases. These are constructed failure examples. The frequency of these behaviors in actual model outputs remains unknown.

The audited gold file has SHA-256 `9ae3f161e778bfc7caccead310dd9a39409106e80a2f7a2dd857106b50289d91`. To rerun from the repository root after building D4, use the following commands.

```shell
python -B research/chapter-5/data/matching.py research/chapter-5/build
python -B -m unittest discover -s research/chapter-5/tests -p test_matching.py -v
```

## Credit rules

[matching.py](matching.py) accepts strings and two separate lists of approved aliases. A response with no text fails. A missing required generation or empty reference is an error. Neither rule invents aliases or resolves missing facts.

- `correct(text, aliases, rule="strict")` follows [the archived strict evaluator](../../ask-again-uncertainty/analysis/verify.py). Apply Unicode NFKC, case folding and whitespace collapse, reject question marks, and require whole-string equality with one approved alias. Terminal punctuation, extra prose, number formats and accents matter unless covered by the aliases. A semantically correct response with an explanation may fail.
- `rule="loose"` accepts normalized equality, then checks [the archived sensitivity rule](../../ask-again-uncertainty/holdout/audit.py) for each alias independently. Split using Unicode word tokens, including underscores. Test contiguous token containment in either direction or token multiset F1 of at least 0.6. F1 equals twice the count of shared tokens with multiplicity divided by the total token count. This accepts some incomplete replies, questions and negated answers. It does not give the token `1` credit for `10`.

## Outcomes

`measure(answers, outputs, rule="strict")` expects `answers=[aliases0, aliases1]` and strings for `direct`, `single0` and `single1`. Score the same direct text against both intents, then score each substituted question against its own intent. Each branch has weight one half.

| Field | Calculation |
|---|---|
| `direct0`, `direct1`, `single0`, `single1` | Binary credit for each comparison |
| `direct_accuracy`, `clarified_accuracy` | Means of the two direct and two substituted credits respectively |
| `known` | Count of correct substitutions, from zero to two. This is an observed proxy for knowledge. |
| `gain`, `helps`, `harm` | Clarified minus direct accuracy and indicators of positive and negative change |
| `fix0`, `fix1`, `harm0`, `harm1` | Initially wrong to correct and initially correct to wrong transitions |
| `fixes`, `harms` | Counts of those transitions. A fix and a harm can cancel in net gain. |
| `fix_rate`, `harm_rate` | Counts divided by `initially_wrong` and `initially_right`, respectively. An empty denominator returns JSON null. |

Sum counts before dividing for overall branch rates. Resample whole families for intervals. With zero correct substitutions a positive gain is impossible. With matching keys a positive gain can reflect a wording effect.

Optional strings `reply0` and `reply1` measure appended replies. `both_named` and `reminder` each provide one response evaluated against both intents. Accuracy and gain against direct are reported only for complete arms. Signed contrasts include `reply_minus_single`, `reply_minus_both_named` and `reply_minus_reminder`. Appended controls never affect the primary substitution label.

## Blinded review

Use `public, key = dispute_panel(rows, salt=private_salt, control_fraction=0.1)` after joining the outcome table privately. Each row needs a unique string `id` per run, reader and trial, plus `question`, two `intents`, `answers` and `outputs`. The fraction is configurable. Zero includes disagreements alone. Positive fractions mix in a reproducible sample of agreements so reviewers cannot assume every comparison is disputed.

Give reviewers only the shuffled public records with a salted ID, question, intended reading, response and accepted aliases. Keep the private ID mapping, branch, arm, scores and salt away from reviewers. Reviewers can still infer topics or answer style from the visible text. Preserve both original credit decisions alongside any subsequent adjudication. Report unclear or conflicting keys separately and retain counts of all unresolved cases.
