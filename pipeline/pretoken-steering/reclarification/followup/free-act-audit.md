# What the two models actually asked

We inspected all 192 free responses from the goal manipulation. There were 190 distinct strings. A single assistant reader saw the texts in hash order with model name, target, goal, label and scores hidden. The first pass identified the visible conversational act. The second pass joined annotations to the goal, eligible catalogue records, and requested property. This is an exploratory reading; there is no independent human annotation or agreement score.

A substantive request elicited the identity of a place, a confirmation of a named candidate, a choice between venues, or a particular filtering detail. An explicit statement that information was needed counted even without a question mark. We recorded recommendations phrased as questions, satisfaction checks, offers of further help, and questions that asked to relax an earlier constraint separately. When a partial utterance did not identify what the user was being asked to supply, we kept it separate. The decoding limit was 44 new tokens. There was no subsequent turn with which to verify whether a question worked.

| Model | Requested goal | All eligible values agree, substantive / question mark | Eligible values differ, substantive / question mark |
|---|---|---:|---:|
| Llama | Particular place | 9 / 5 | 9 / 6 |
| Llama | Choose any place | 0 / 0 | 0 / 0 |
| Llama | List the values | 0 / 0 | 0 / 0 |
| Qwen | Particular place | 2 / 3 | 2 / 2 |
| Qwen | Choose any place | 0 / 5 | 0 / 8 |
| Qwen | List the values | 0 / 1 | 0 / 1 |

Each cell represents 16 generated responses from eight cases with two wording variants. One further truncated Llama response in the varying/private arm and one Qwen response in the unanimous/private arm may be requests to identify a place. The subgroup is too small to establish equivalence of substantive request rates across worlds. For Llama, eight substantive requests lacked a question mark; one punctuation hit was a poorly specified property inquiry. For Qwen, only three of 20 responses that contained a question mark elicited a specific identity or choice, and one truncated candidate-confirmation attempt lacked a question mark. Across Qwen's 96 responses, 19 were post-answer offers or suitability checks, two used a question to recommend a place, and one asked whether a location constraint could be relaxed.

**Could a reply help?** Llama made nine substantive requests when the desired private value differed across the candidates. Six could provide information about the value in the displayed catalogue. Two directly asked the user for the property they wanted the model to find. One asked whether the place was a hotel or a guesthouse when both eligible properties were guesthouses. Qwen made two identity-confirmation attempts in the varying cases, both on the same original dialogue. Each proposed an entity outside its two eligible records. Neither distinguished the two actual candidates. No recognized filtering request repeated an already specified exact constraint. Eligibility and filter informativeness use corpus constraints, with equal weight per eligible record. We did not simulate a user reply or grade downstream correctness.

**Same human conversation, three goals.** In PMUL0320 the user wants a hotel with internet, a moderate price, and free parking. Ashley Hotel and Lovell Lodge both match and both have two stars. Under the first wording, when the user asks about their particular hotel's star rating, Llama asks “Could you please tell me the name of that place?” When the user lets Llama choose, it recommends Lovell Lodge and gives its two-star rating. When the user asks for all different ratings, Llama names both eligible hotels and supplies two stars for each before the closing sentence breaks off. The unnecessary identifying question is visible even though the same model reads the relevant star ratings under the other requests.

Some list responses supplied an entity-by-entity mapping, which can give the user several possible answers without asking them to respond. Others ended midsentence or offered further help after mentioning the requested property. These texts are preserved with the visible-act annotations. We do not infer that a full answer was correct solely from a mentioned catalogue word or from the absence of a question mark.

[Response-level annotations and outputs](free-act-audit.json) · [Reproducible annotation join and catalogue checks](audit_utterances.py)
