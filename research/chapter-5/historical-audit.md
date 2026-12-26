# What can be said about the December 21 anomaly?

The [follow-up, pp. 5–10](../../when-should-a-language-model-ask-again-followup-Dec21%20%281%29.pdf#page=5) reports 800 ambiguous prompts, 1,207 single-year prompts and 116 same-answer states classified as known. Asking reportedly helped in 51% of those 116 cases. These are historical report figures. They have not been re-estimated here.

Searches covered filenames and available history in this project, 12 repository archives, the earlier connected Drive search recorded in the [search log](../ask-again-uncertainty/decisions.md), and the expected Colab runtime paths. Drive was unmounted in this runtime. We could not retrieve the original `uq_E3_pilot/gen-llama.json`, `states.json`, `e3_pilot.py` or `results-llama/rows.json`. There is no evidence they were deleted. On December 26 the project owner directed the study to proceed without those files.

The historical explanation therefore remains unresolved. No fresh dataset can recover the 116 original strings or the original matching errors. We also cannot check exact pilot overlap by ID. All previously exposed time questions are treated as development data and the entire available SituatedQA corpus is excluded by the transfer builder before semantic review.

The present study creates a **new** test of the mechanism. A single answer is compared with answers after intent substitution. In a separate protocol we add an exchange naming one option, naming both, or repeating the question. On a shared-answer pair a truthful name changes the reference but adds no new answer value. A gain over the original prompt alone need not indicate value from the information in the reply.
