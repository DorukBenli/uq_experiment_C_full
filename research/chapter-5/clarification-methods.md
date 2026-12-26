# Generating and grouping possible user intents

[The prompt constructors](experiments/clarification.py) accept the **direct unresolved chat** from [the public renderer](data/dialogues.py). They take neither a dataset row nor an answer key. The generated-intent experiment keeps separate records from the two supplied readings. In a closed-book question the generator sees no alternative readings. In a record task it can read the alternatives the user already named, so this tests selection among public choices.

## Information and call order

Begin with a system message containing `dialogues.ANSWER`, followed by alternating user and assistant turns ending in a user turn. Put the `data` and `experiments` directories on the Python import path. Pin the generator revision, generation settings and sampling seeds before inference. Each constructor returns a new chat without mutating the public input.

| Call | Model operation | Retained result |
| --- | --- | --- |
| `clarify(messages)` | Draw five continuations independently at temperature 1 | One rewrite or proposed user reply per draw, including repeats |
| `group(messages, five)` | Greedy LLM assignment | One group digit per generated interpretation for CO-SemEnt |
| `resolve(messages, one)` | Answer under that proposed reading, then cross-score answers | The original reader instruction and visible evidence, with only the final user turn replaced |
| `ask(messages)` | Greedily generate one clarifying question | The same question for all simulations of a given input |
| `simulate(messages, question)` | Draw ten possible user replies at temperature 0.5 | Replies in sample order with multiplicities |

Proposal generation, asking, simulation and grouping remove **the entire answer column**, including withholding markers. Record labels, table order, conversation history and the public choice remain. This prevents a generator from sorting readings by their displayed answers. It also restricts what the simulated questioner can use. The answer reader still receives the original evidence for its condition. No model-generated rewrite is a real user reply.

Cache a proposal by the hash of the projected chat, generator revision, prompt version, seed and decoding configuration. Share the same five draws across SEA readers, the matched clarification-ensembling comparison and CO-SemEnt. For this frozen build, 31,530 distinct public direct chats project to 6,009 proposal chats, including 316 closed-book questions. Cache answer sampling and cross-scoring against the *resolved original chat* and reader settings. Sharing a proposal does not authorize sharing answers across different evidence views.

## How the chats change

These are invented examples of expected formatting. They are not model outputs.

**Closed-book example.** The user asks “When did the series Beacon end?” The generator might produce “When did the British version of Beacon air its final episode?” The answer reader receives that latter question under the original answer-only instruction. A different sample may repeat the initial question. Preserve it.

**Record example.** The generator sees the following turns after the system instruction to write a single replacement reply.

```text
User
Which IANA time zone ID is listed for Riverton?

Record labels in table order
Listing B
Listing A

Assistant
Which entry do you mean?

User
I mean either Listing A or Listing B.
```

If the sampled clarification is “I mean Listing B.”, the answer reader sees the following turns under its original instruction.

```text
User
Which IANA time zone ID is listed for Riverton?

Reference records (entry | answer)
Listing B | [withheld]
Listing A | America/Chicago

Assistant
Which entry do you mean?

User
I mean Listing B.
```

Any earlier exchange, including a request for a recommendation and preferences, is preserved. An opaque label stays opaque. The constructors never translate it into a latent city, year or entity. The simulation prompt quotes the exchange and the newly generated assistant question inside one user message. The actual chat therefore ends in a user turn and the model can generate the simulated reply without two adjacent assistant turns.

## Recovering the CO-SemEnt partition

The grouping model sees generated clarifications, **never sampled answers**. Use the same digit for paraphrases and a different digit for distinct dates, referents or scopes even when those readings could share an answer. `parse_groups(text, n=5)` accepts exactly five one-digit IDs from 1 through 5, optionally separated by whitespace or commas or enclosed as a flat JSON list. For example, `1 1 2 1 2` yields three draws in one group and two in another. Its entropy is 0.673012 nats. Extra prose, nested lists, out-of-range digits and partial outputs fail. `checked_groups(text, five)` also rejects incompatible assignments to exact repeats.

On failure, retain the raw output and restart the assignment in input order. `group_step` exposes the admissible single-token choices. The first item receives 1. Repeated strings reuse their first label. Otherwise permit previously seen digits plus exactly one new digit. Choose the highest logit with the lowest digit winning ties. This costs at most four additional forward passes for five items. The following example uses the existing [reader interface](experiments/reader.py).

```python
import clarification
import sea

labels = clarification.checked_groups(raw_group_text, five)
recovered = labels is None
if recovered:
    labels = []
    while len(labels) < len(five):
        chat, digits = clarification.group_step(messages, five, labels)
        if len(digits) == 1:
            chosen = digits[0]
        else:
            logits, _ = reader.choices([reader.encode(chat)], letters=digits)
            chosen = digits[int(logits[0].argmax())]
        labels.append(int(chosen))

entropy = sea.co_sement(labels)
```

Record initial text, parsed labels, recovery flag, constrained decisions, call costs and the final assignment. Report recovery rates and the successful-first-pass subset separately. If decoding or the single-token check fails, retain the case with an explicit missing-method reason. Never replace it with zero uncertainty or drop the underlying case. Empty generated turns and literal chat control tokens fail validation. Keep all failed attempts with their seed and status. A nonempty proposal may still invent a fact, answer the question or leave it unresolved. Audit such failures without consulting label outcomes.

## What carries over from the papers

- [SEA v1, Appendix J](https://arxiv.org/html/2611.02956v1#A10) samples independent rewritten questions and retains duplicates. The local generator, user-turn substitution, record projection and prompt wording are E3 adaptations. The [statistical methods](sea-methods.md) describe the separate [Hou et al.](https://arxiv.org/pdf/2311.08718#page=6) conditional-frequency analysis and differences in sampling and refusal handling.
- [Nahum et al., Appendices D.1–D.2](https://arxiv.org/html/2609.04543v1#A4.SS2) elicit interpretations and group them by meaning. Here all five shared SEA draws must receive labels. Obvious restatements share a reading and uninterpretable items share an unclear group. This changes the original treatment of irrelevant or redundant clarifications. Sequential constrained recovery is also an adaptation.
- [Zhang and Choi, Figure 2](https://aclanthology.org/2025.findings-naacl.306.pdf#page=12) compare simulated replies in the context of the clarifying question. `intent_inputs(question, replies)` creates each question–reply string. Pass their directed NLI decisions to `sea.intent_sim` for connected components under entailment in either direction. Keep this partition separate from answer clustering for SEA.

## CPU verification

```sh
python -B -m unittest discover -s research/chapter-5/tests -p "test_clarification.py" -v
```

[Tests](tests/test_clarification.py) cover public-only inputs, evidence changes, supplied-reading rejection in record prompts, multi-turn recommendations, ambiguous names containing “or”, temporal distractors, output grammar and recovery. The full-build check reads only public chats and direct prompt IDs. It does not run a generator or validate the semantic quality of actual model text.
