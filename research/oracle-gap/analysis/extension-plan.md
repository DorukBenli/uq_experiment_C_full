# Additional exploratory comparisons

Defined while the scheduled inference jobs were running, before comparing any new study scores. The original protocol and decisions remain in force. These extra calculations cannot rescue a failed primary test. Report all six readers. No one selected model or transformation will stand in for a prospectively independent result.

## Can more information from the same history help allocate questions?

Measure the uncertainty of a particular reader's chosen action under predictions from other models. An inexpensive version uses the 0.6B reader, or 1.7B for 0.6B itself. A larger version averages the five other readers. The scores in [consensus.py](consensus.py) have access to their current answers and hypothetical reply channels, never the true user reply, gold label or observed endpoint. Compute target-choice error under each auxiliary distribution, disagreement, JS, reply value with peer beliefs, cue sensitivity and the pre-reply entropy of the averaged direct probabilities.

Run the following additional exploratory linear forecasts, with the same topic folds and ridge penalty as in the protocol. Compare the target reader's error-forecast baseline, trained scalar predictors and the joint approach. Add a scalar block for peer features only, an equal-weight joint kernel plus peer kernel, and an inexpensive version combining pre-reply entropy, error, margin, the direct menu-order discrepancy and confidence from one small helper. The latter needs no category simulations or Q2. Condition on scores fitted with the topic withheld. Report comparisons to entropy and random with the same oracle, conditional on the fits.

## Can a better answer change the upper bound?

For each reader, evaluate arithmetic averaging of the three direct cue distributions (E) with the original logged-reply action unchanged. In addition report E for both actions. Evaluate the uniform average of all six readers at both actions, first with U, then across all three cues. Include each reader's two orientations with equal weight and align options first. Evaluate entropy of the resulting direct distribution, random, both oracles and the original Qwen3-4B entropy allocation held fixed. Compare each endpoint pair with the 4B U baseline for the ceiling and achieved accuracy. The six-reader actions require all six models and the cue ensemble triples the menu passes. Qwen readers share a model family. Measurements characterize these specific mixtures. Never use the best answer per test example or select a model from the test numbers and represent that choice as independent.

All exploration uses only new files. Label Q under no-reply question-only, simulated replies, auxiliary forecasts, altered actions and label-trained predictors separately. All outcome-arm selectors remain pre-reply, with the two hindsight oracles excluded from any feasible method claim.
