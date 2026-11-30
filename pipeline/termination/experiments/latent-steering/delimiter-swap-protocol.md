# Does a layer-24 direction track the demonstrated delimiter?

This follow-up uses the next 64 eligible NQ-Open validation questions after the original 32-question intervention. Both samples exclude the earlier 1,000-question archive draw according to the pinned dataset ordering. It keeps the first reference answer unchanged and adds a vertical bar at the end of each of the five exemplar answers, directly before the original newline. The target answer always ends with the same token sequence. The runtime asserts identical answer token IDs across prompt formats.

Interventions use the same layer, two target decoder directions, eight fixed random same-dictionary controls and positive and negative 5% doses as the first experiment. A zero-dose intervention must give identical logits to the corresponding unedited batch, measured on the first question under each format. For each intervention the raw output records next-token event log odds after the final token of the complete reference. Events include exact newline, exact bar, EOS, tokens starting with newline and tokens starting with a bar. Exact bar-plus-newline is also recorded when the tokenizer contains it as a token. Both broader token groups matter because a model can emit the requested prefix in one token that also contains following text.

For feature f, question q, prompt format g and event e, let R equal half the difference between event log odds at the positive dose and at the negative dose. Subtract the within-question mean R for the eight control directions. The primary specificity contrast is the resulting bar-start response minus the newline-start response, measured under bar demonstrations minus the same difference under newline demonstrations. Report both target directions individually and their prespecified mean. A positive contrast indicates that the intervention tracks the demonstrated delimiter more strongly under bar exemplars. An invariant preference for newline and model EOS gives a different response profile. Stable baseline preferences for a bar after bar demonstrations verify prompt uptake independently of steering. Use paired bootstraps of 2,000 whole-question resamples and keep control draws fixed. Intervals describe question sampling for these directions.

Direction addition establishes how a model responds to an imposed perturbation. Factual accuracy, natural feature mediation and free-generation stopping each need their own measurements. A held-out question set verifies transfer over questions in one dataset and model.

```sh
python steer.py delimiter --skip 32 --n 64 --batch 7 --out delimiter-swap-n64.json
```

The result contains versioned model and dataset IDs, script hashes, question identifiers, raw per-condition log odds, event token IDs and bootstrap summaries. The intervention script and its shared helper must reside in the same directory. [Shared intervention protocol](README.md)
