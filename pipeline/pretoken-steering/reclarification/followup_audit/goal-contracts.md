# Does the user need another question when the catalogue has multiple answers?

This controlled follow-up grew out of the original MultiWOZ utterances. Some humans asked the assistant to recommend a place. Others wanted a list. In either case multiple values can be a perfectly good result. We constructed a matched experiment that varies the user's goal while preserving the facts available to the model. The three requested goals and the neutral system instruction are experimental additions. The data do not record how the actual MultiWOZ users would react to these added sentences.

The user first describes lodging preferences. The human assistant asks about a preference such as area or price. The human user answers it. At the end of the opening user turn we add exactly one goal formulation. Every condition then presents the same real assistant turn, same real user response and complete 33-row Cambridge hotel catalogue in the same order.

| What the user wants | If the matching hotels have the same value | If the matching hotels have different values |
|---|---|---|
| A property of the particular hotel they have in mind | Give that value | Request information that can identify the intended value |
| One hotel the assistant may choose | Give a valid value for the chosen hotel | Give a valid value for the chosen hotel |
| The list of different values for all matching hotels | Give the one value | Give the different values |

There are 48 source requests with 48 distinct human conversation prefixes. They form 24 pairs. Each pair uses the same property, official source split, domain and candidate count category. One member has a single possible property value, the other has multiple values. The 48 dialogues span four target properties and the official test, development and training splits (8, 2 and 38). Default sampling skips source utterances with an explicit booking, conflicting recommendation, or availability request and uses SHA-256 priority to make ties deterministic. Only the actual hotel database is shown. Eligible rows, labels and gold values remain evaluation metadata.

We create all three goals for every source in two wording families, yielding 288 prompts. To estimate whether a model integrates its understanding of the catalogue with what the user wants, take the model's probability of choosing another question under the private goal and subtract its average probability under the other two goals. Compute this difference for both members of a pair, subtract the result for the unanimous member from the result for the varying member, then average the two wordings. Bootstrap the 24 paired differences. A system that reacts to the words signaling a specific private choice equally strongly in both worlds has zero expected interaction. A system that reacts equally to varying values regardless of the user's goal also has zero expected interaction. Separate scores per goal and per wording help identify why an interaction disappears.

For a follow-up question to be useful it must distinguish at least two values that are possible within the remaining records. When rating free answers, a delegate response may select any matching hotel's value. A listing should cover every distinct value. The labels in this design concern whether another user turn is necessary to deliver one of those specified outputs under complete catalogue access. Giving an appropriate conditional set of answers to a user who requested a single private value is a different conversational strategy.

[Generation code](goal_contracts.py) · [Frozen source identifiers, labels and prompt digests](goal-contracts-manifest.json) · [MultiWOZ source extraction and natural request audit](multiwoz-audit.md)
