### Evaluation fixed before the full runs

Qwen3-4B is primary. We hold the original expected-gain and entropy rankings and the logged-reply outcome fixed. We test whether repeating the visible request in the no-ask prompt changes which ranking wins at a 50% budget within each topic. A reversal requires opposite signs, with both margins and their difference supported by simultaneous intervals. We use 10,000 paired resamples of 51 topics, seed 9421. Each topic is equally weighted.

Secondary analyses use leave-one-topic-out ridge to estimate gains from a reply. Inputs are pre-reply confidence, menu and cue sensitivity, hypothetical replies, or the direct middle-layer representation. Compare these with linear and lexical controls. We also average direct probability vectors from three cues, recompute the oracle and separate changes in accuracy from changes in regret. These are new outputs on previously studied topics. Six readers share these topics.

Protocol SHA-256 `d80d35f000387b3dfb0461693f6cd4764bcd1e61219cf8fa9334d4fd80f5b5ac`  
Primary analysis SHA-256 `3e2c08a11ec17475d6df75f04a38f668246c8dbe044f73929b1350ac11b286a5`  
Runner SHA-256 `5392076571ba2faf4c81e7b681b8c44975a6bac38325589d11ea0fe7ab1783a4`

Pinned models

```
{
  "q3_4": "1cfa9a7208912126459214e8b04321603b3df60c",
  "q3_06": "c1899de289a04d12100db370d81485cdf75e47ca",
  "q3_17": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
  "q3_8": "b968826d9c46dd6066d109eabc6255188de91218",
  "q25_7": "a09a35458c702b33eeacc393d103063234e8bc28",
  "llama_8": "a2856192dd7c25b842431f39c179a6c2c2f627d1"
}
```

Pinned source digests with LF line endings

```
{
  "plan.md": "d80d35f000387b3dfb0461693f6cd4764bcd1e61219cf8fa9334d4fd80f5b5ac",
  "analysis/allocation.py": "3e2c08a11ec17475d6df75f04a38f668246c8dbe044f73929b1350ac11b286a5",
  "analysis/core.py": "6cdcb82e79eb489f87bde59db48e5b8e1a482fc008a704a70242f17fe71ac733",
  "experiments/runner.py": "5392076571ba2faf4c81e7b681b8c44975a6bac38325589d11ea0fe7ab1783a4",
  "literature-review.md": "9bac961b4f8c44d6e325c98f0c50264df28e8aa9de71a51ffc57a4b81f2024b3"
}
```

Full prompt batch 112. Input SHA-256 0f0d3d72034e6716885d7d64f4cb3a60f8eaa07a1ee47c6832fa4798da9891b7. The two synthetic cases contain no study dialogue. Study runs add Qwen2.5-7B-Instruct as a historical comparison. Inference uses no target identifiers. The outcome scoring code will be sealed before looking at study accuracy.
