# Worker 01: literature handoff

**Deliverable:** `research/ask-again-uncertainty/literature-review.md`, updated after reading local `tmp/pdfs/sea_v1.html` and `sea_v1.txt` and checking the EMNLP Anthology. No experiments or code modified.

**Key findings.** SEA Table 5 includes log, Brier and zero-one scoring rules. Single-model log-score specification is MI / weighted Jensen–Shannon across clarified answer distributions; zero-one specification corresponds to predicted Bayes accuracy improvement, still distinct from the observed signed reward of the same prompted model. Appendix I already reports single-model SEA, using ten answer draws per clarification and semantic clusters retained from the ensemble; do not claim single-model SEA as new or that it requires a model ensemble. No probe/amortized estimator found in full v1 text, a bounded search only.

SEA Table 7 specification AUROC is 0.77–0.78 on CoQAR-U and 0.55–0.64 on AmbigQA, four heterogeneous models; these detect underspecification, not utility. Table 2's unclarified BALD aleatoric outperforms the SEA residual term for error detection in every text cell. Generated intent distribution, shared clustering and model calibration limit its relevance to actual decision value.

**Nearest reply-ablation:** CIGAsk, Findings EMNLP 2026, contrasts gold-answer likelihood with vs without the observed response, leaving prompt/turn effects in that comparison. Zhang–Choi compare clarification exchanges, rewrites and direct answers; REVOIR optimizes expected downstream reward. A targeted search did not verify an exact format-matched neutral/shuffled-reply QA control; this is not an absence or novelty proof. Random wrong-intent responses can mislead and should be reported separately from neutral responses.

**Suggested next step:** Evaluate truthful versus neutral and truthful versus no-reply contrasts with matched prompts; compare the single-model log-score and zero-one SEA estimators alongside supervised equal-label baselines, score signed gain and costs, and test answer clustering sensitivity. Existing pilot alone does not establish an information-specific result.

**Limits:** Semantic Scholar/arXiv APIs not separately searched, bibliography not exhaustive; citation counts not ranked. Conclusions refer to SEA v1 and the retrieved versions of other papers. No claim of absent prior work is warranted.
