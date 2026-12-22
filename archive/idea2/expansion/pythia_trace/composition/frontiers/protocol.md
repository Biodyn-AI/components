# Prospective study of joint interventions

## Questions and units

How accurately do changes measured separately add up, when should we distrust the answer, and can the same edit select a specified answer when its letter changes? Both models run locally in float32, with raw tokenization and no chat template. We intervene at the last input position only. We measure the top next token, irrespective of the reference continuation. No weights are changed. See [checkpoints](backend.py), [text](passages.json), and [questions](behavior.md).

Use SmolLM2-360M-Instruct and Qwen3-0.6B. Draw eight distinct block indices uniformly without replacement, sorted, separately per checkpoint and passage or underlying question. Reuse these depths across component types and question orders. Random streams depend only on model name, unique ID and the fixed study seed. Each elementary intervention is one of the following.

* Remove two random query-head outputs at one depth before projection.
* Remove the one gated MLP channel with largest absolute activation on this clean passage at that depth.
* Remove a uniform sample of one eighth of the gated MLP channels at that depth.
* Bypass an entire block at that position, including both attention and MLP.

All later computation responds to the changed input. Joint removals reuse exactly the single-edit indices, including for the active channel. Compare types separately. These interventions have very different magnitudes. Draws differ across texts, so text variation and component variation are not disentangled.

## Predicting behavior on natural passages

Evaluate all 28 pairs of elementary edits, eight randomly drawn distinct sets of four, and the set of all eight. Each prediction adds the measured changes in token scores to the ordinary scores, once per included edit. The original two-pair attention setting is the main replication. Record exact recoveries conditional on a true switch and false alarms conditional on stability. Controls keep the clean choice or copy the changed singleton winner with largest winning margin, defaulting to clean if none switched. Check separately when no single edit moved the top token. Report net improvement over copying with 95% paired bootstrap intervals resampling held-out documents within genre, and sensitivity to excluding near ties with actual margin below 0.01. Analyze sizes separately. All combinations of a given size on one passage are dependent.

The 16 development books are used for fitting a forecast error detector. Hold out 16 whole books from fitting, with fresh draws. Only pre-joint features can enter the predictor, including predicted margin, individual edit sizes and their products, layer distances, component type, and forecast change. The primary metric is the fraction of failures among the half ranked safest on the test books versus the forecast margin alone. Also measure ranking and probability calibration. Fit once before scoring the held-out joints. [Risk protocol](risk_protocol.md).

## Control test

For the 96 questions use the same head, random MLP group or layer draw for both orders. Do not use prompt-dependent neuron identities here. Choose one joint edit out of the 28 doubles using only eight measured elementary edits per order. Maximize the worse of the two predicted target leads. Test both the correct content and the distractor, with both orders required. Primary metric is reaching the correct answer on both orderings among items that failed this test originally, constrained to A and B. Also test unrestricted winners, damage, and reverse targets. Compare with search over nine joint edits at the same count of interventions, as well as a single random choice. No pooling with the general-text test. [Control protocol](control_protocol.md).

## Separation

Save all held-out natural predictions, fitted detector scores and question choices before measuring any corresponding joint outcomes. Hash inputs and predictions locally. These records establish computation order in this workflow and are not an externally timestamped preregistration. Audit native full-sequence CPU evaluations independently of the batched backend. Primary comparisons are descriptive, with no claims of significance across many subgroups.

## Additional prospective transfer checks

Before any held-out scoring, refit the identical regression separately on each checkpoint's development books, then score only the other checkpoint on new books. Pool these out-of-model predictions in the original row order. Compare all risk rankings holding coverage fixed at 50% separately within each model, type and edit count, so a method cannot win simply by accepting mostly small edits. Report errors on these matched subsets and on predicted switches. Also check the absolute rule of accepting predicted error probability at most 10% without tuning it to the held-out outcomes. [Transfer code](transfer.py)

## Secondary magnitude test

The primary risk model predicts a wrong token. A separate question is whether we can estimate the size of the score error even if the answer stays fixed. After inspecting development results and before measuring any held-out joint outcome, we added three simple predictors. Each predicts the vocabulary standard deviation of the difference between the true and additive token scores. One uses a constant, one multiplies the root sum of squared individual effects by a constant and one multiplies the [pairwise product proxy](risk_protocol.md) by a constant. For two removals the last proxy is the product of their individual effect sizes.

Fit one constant per rule as the geometric mean of observed error divided by proxy on development doubles across the two models and all intervention types. Test unchanged at two, four and eight edits. Compare the geometric mean of the larger of forecast/observed and observed/forecast, the fraction within a factor of two, and geometric mean observed/forecast. This checks empirical scaling without asserting a mechanistic law. [Code](scaling.py)
