# Reproducing the re-clarification experiments

The [live notebook section](https://colab.research.google.com/drive/1zlaZzlmTyd2YotZNhONEI7Mi5EjtmlRf#scrollTo=wHVRyrvSLJ1b) contains the inputs, frozen checkpoint identifiers, GPU inference and analysis. The [study report](../../../../../research/when-should-a-model-ask-again.md) gives the estimands and distinguishes the constructed controls from the public source data.

The [results archive](experiment-results.zip) contains the model's responses and scores per history. Its `run/` directory is a standalone copy of the Colab experiment. The `provenance/` directory contains source selection, corpus checks, and license information. Package versions and the GPU are recorded in `run/environment.json`. No API credentials are required.

## Reanalyze saved model runs on CPU

From the archive's `run/` directory, with NumPy, SciPy and scikit-learn installed, run the following commands.

```sh
python summarize.py .
python interaction.py . --output interact-summary.json
python external_summary.py --out .
python goal_summary.py --out .
python temporal_summary.py --out .
python calibration.py .
python interaction_checks.py .
python audit_utterances.py . free-act-audit.json
```

The causal experiment stores corresponding summary intervals and row-level counterfactuals in each model's causal JSON. For every prompt format and arm, the file records the model's output scores, the requested displacement and measured norm after casting to the model's precision. Each arm also includes the selected subset's free-text generations.

## Repeat model inference

The saved checkpoints require a compatible accelerator. From `run/`, substitute `llama` or `qwen` for `MODEL`. The archived input JSONs can be reused directly.

```sh
python evaluate.py MODEL tables --out .
python evaluate.py MODEL prose --out .
python causal.py MODEL --out . --batch 12
python external.py MODEL hybrid-balanced-cases.json --out .
python external.py MODEL supplement-hybrid.json --out .
python goals.py MODEL --out .
python confirm.py MODEL --out .
python evaluate.py MODEL temporal --out .
```

All measurements use the indicated model's own forward pass or generated answer. The probability of asking in the explicit action test is conditional on an A/B menu and averaged across both letter orders. It is separate from the fraction of free responses that contain a question. A high direction score on paired examples measures responsiveness to a change. It is a different quantity from the accuracy of a decision on a single conversation.

The `situated` entries retain the source-grounded answers. The `situated_counterfactual` entries intentionally change them. The MultiWOZ records retain human turns and add a property or goal request. The new prose dialogues are research-assistant-authored fixtures. No new human participants were recruited.
