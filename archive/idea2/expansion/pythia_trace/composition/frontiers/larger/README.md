# When does the forecast of a combined removal transfer?

**A reliability rule learned on two smaller models identified safer predictions on both larger checkpoints without refitting.** Some of the benefit came from avoiding the hardest edit types. When each edit type and size had to keep the same fraction of predictions, the advantage remained clear on SmolLM2-1.7B. On Qwen3-4B the estimate was smaller and its interval included zero.

The most reproducible mathematical finding was that **doubling weak removal strength multiplied the error by about four**. Pair interactions explain that result locally. At full strength the same correction that worked well for attention heads sometimes amplified errors for entire blocks.

[Study protocol](protocol.md) · [Derivation](theory.md) · [Finite intervention test](finite_effects.md) · [Reproduction](reproduction.md) · [PDF figure](results/transfer.pdf)

[Literature review and additional controls](novelty.md) place the scaling result in prior work. The product rule predicted the size of the logit error better than a fitted power of total edit strength. Its advantage over squared strength for selecting exact token predictions remains uncertain when coverage is matched by edit type and count.

![Transfer, scale comparison, measured growth and pair correction](results/transfer.png)

## What was held out

We used one passage from each of [32 new books](passages.md), half fiction and half nonfiction. We reran the original two checkpoints on these texts alongside their larger relatives. Each model saw 4,736 physical combinations drawn from those 32 contexts. The 18,944 combinations reuse documents and components. We resampled whole books within genre for uncertainty.

For each passage and model we sampled eight depths. Each test removed pairs of heads, individual high-activity MLP channels, random groups covering one eighth of each MLP, or whole blocks. Every edit affected only the final position. We measured the eight individual removals anew for each type on the same passage. We added their token score changes to the ordinary scores to forecast every two-way combination, eight four-way combinations and one eight-way combination. This predicts the model's preferred next token after an edit, regardless of the actual continuation.

We kept the [original fitted risk model](../results/risk_predictions.json), its preprocessing and the [original scale estimates](../results/scale_predictions.json). Predictions were sealed separately on each checkpoint before running its joint interventions. This tests transfer across sizes within two families. Relative edit magnitude, depth, width and the actual sites differ. Model size alone cannot be credited with the observed differences.

## 1. Which predicted changes can we trust?

Of 706 forecast changes on the larger SmolLM2, 446 named the exact new token. For the larger Qwen3, 449 of 566 did. We then ranked those forecasts using only information available before each joint intervention. Every method below keeps half.

| Larger checkpoint | Kept | Margin only | Type and size only | Product divided by margin | Frozen regression |
|---|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | 353 | 60.9% | 79.0% | 88.4% | **90.4%** |
| Qwen3-4B | 283 | 82.0% | 91.6% | 95.1% | **98.9%** |

The margin is the lead over the closest competing token in the forecast. The type-and-size control assigns the same average predicted risk to every example of a particular type and edit count. The product rule estimates the scale of missing interactions from the sizes of the individual changes. The regression also uses location, model family and other properties of the unedited and forecast scores. The first table ranks freely across types and counts.

**Harder comparison.** Keep half independently within each edit type and count. This prevents a method from improving just by skipping whole-block edits. Gains below are percentage points over margin ranking, with paired 95% book-bootstrap intervals.

| Model on the new passages | Pooled gain | Gain at equal coverage per type and size |
|---|---:|---:|
| SmolLM2-360M | +21.7 [15.0, 28.2] | +5.6 [0.5, 10.2] |
| SmolLM2-1.7B | +29.5 [21.2, 34.5] | **+9.6 [5.0, 14.2]** |
| Qwen3-0.6B | +28.7 [18.9, 39.1] | +9.8 [6.7, 12.9] |
| Qwen3-4B | +17.0 [10.4, 22.1] | **+2.5 [−2.1, 7.3]** |

Under this restriction the product rule and the full regression were quite close. The regression achieved 79.5% versus 76.3% on SmolLM2-1.7B and 89.9% versus 89.6% on Qwen3-4B. In an exploratory bootstrap, the regression's advantage over the product rule was 3.1 points [0.7, 6.5] and 0.4 points [−3.6, 3.8], respectively. [SmolLM2 check](results/smol_large/increment.json) · [Qwen3 check](results/qwen_large/increment.json)

**Calibration differed across checkpoints.** For predicted switches with modeled risk at most 10%, the model expected about eight errors on each larger checkpoint. We saw 4 in 206 accepted SmolLM2 switches and 22 in 370 Qwen3 switches. Across all forecasts at that cutoff, including unchanged winners, Qwen3 had 75 errors where the predicted probabilities summed to 21.3. Treat these scores as rankings until probabilities have been checked on the target distribution.

## 2. When did the model really switch?

Here the denominator changes. We count all actual switches, including switches the forecast missed. Each cell below gives exact destinations recovered for a two-way removal, with 896 trials per cell.

| What was removed | SmolLM2-1.7B | Qwen3-4B |
|---|---:|---:|
| Two pairs of heads | 17/17 | 24/25 |
| Two active neurons | 53/55 | 44/44 |
| Two neuron groups | 59/63 | 67/68 |
| Two blocks | 201/322 | 184/246 |

The head result has only 42 switches across the two models. A shortcut that copies the strongest changed single winner already gets 34 of those 42. A broader check across all edit sizes and types found 79 joint switches on SmolLM2 and 138 on Qwen3 where none of the individual interventions changed the winner. Addition recovered 40 and 83, respectively.

Across all 4,736 trials per model, addition recovered 446 of 701 actual switches on SmolLM2 and 449 of 586 on Qwen3, with 53 and 54 false alarms on stable cases. The copying shortcut recovered 402 and 371, with 165 and 153 false alarms.

## 3. What determines how badly addition fails?

All nonlinear responses to one removal in isolation are already measured. The remaining error consists of effects that depend on multiple removals. For smooth gates of common strength $t$, the first terms that can remain involve two distinct gates, each supplying a factor of $t$. Measuring every pair and adding its interaction removes those terms. The remaining terms involve at least three gates. [Exact identity, assumptions, bounds and counterexamples](theory.md)

We tested the prediction on the same four sites at ⅛, ¼, ½ and full strength. Each of the first eight books contributed four intervention types. These 32 trajectories share eight documents. For each transition we report the median base-two log slope among trajectories with both endpoints above the numerical floor, then translate the slope into a multiplier.

| Strength doubled | SmolLM2-1.7B, original error | Qwen3-4B, original error | SmolLM2-1.7B, after pairs | Qwen3-4B, after pairs |
|---|---:|---:|---:|---:|
| ⅛ → ¼ | 4.02× (29) | 4.03× (28) | 8.82× (8) | 8.13× (8) |
| ¼ → ½ | 4.09× (32) | 4.09× (30) | 8.68× (17) | 8.48× (13) |
| ½ → 1 | 4.23× (32) | 4.14× (32) | 8.89× (26) | 8.18× (21) |

Counts in parentheses are out of 32 per column. Evidence for the quadratic term is stronger than for the cubic remainder. At the weakest step, only eight trajectories per larger model cleared the floor after subtracting pair effects. Including noisy trajectories gave apparent multipliers of just 1.68× and 1.34× there. The exact local result gives orders of vanishing under smoothness. It does not force any particular finite-strength ratio.

### Predicting the error from separate measurements

For two edits multiply the standard deviations of their individual vocabulary score changes. For more edits take the root sum of squares of those pair products. This has the correct local order. Turning it into a size estimate also requires comparable interaction strength and limited alignment across pairs.

The archived multiplier of 0.948 was fit to the original development doubles. Typical error factors below are the exponential of mean absolute log error. One is perfect.

| Predictor of error magnitude | SmolLM2-1.7B | Qwen3-4B |
|---|---:|---:|
| Constant | 6.21× | 5.86× |
| Total size of the edits | 3.02× | 2.88× |
| Square of total size | 2.49× | 2.53× |
| Fitted power of total size | 2.43× | 2.42× |
| **Pair products** | **2.00×** | **2.06×** |

The product retained an advantage over simply learning an exponent for total size. In an exploratory book bootstrap, the fitted-power error factor divided by the product factor was 1.22 [1.18, 1.25] on SmolLM2 and 1.18 [1.14, 1.21] on Qwen3. The remaining roughly twofold error and dependence on logit scale limit any claim of universality.

## 4. Why adding pair interactions sometimes backfires

We also measured each two-way interaction, then added all of them to the forecast for a larger set. This costs extra joint runs and was kept separate from the blind predictions above. The table shows the root mean square score error remaining after the correction, divided by the original error. A value of 0.14 means about 14% remains. Values above one mean the correction made the pooled error worse.

| Checkpoint and edit count | Head pairs | Active neurons | Neuron groups | Whole blocks |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B, four edits | 0.11 | 0.47 | 0.17 | 0.95 |
| SmolLM2-1.7B, eight edits | 0.14 | 1.52 | 0.33 | **1.51** |
| Qwen3-4B, four edits | 0.15 | 0.33 | 0.23 | 0.62 |
| Qwen3-4B, eight edits | 0.21 | 0.88 | 0.43 | **1.07** |

Eight head-pair edits remove 16 heads. Each eight-edit cell has 32 trials, with just one actual switch for the SmolLM2 head cell and two for Qwen3. The continuous errors here use every token score and are distinct from switch accuracy.

Two observations help explain the reversal.

- **Interactions align.** With eight edits, the sum of the measured pair effects was 1.46 times the size expected from adding their squared magnitudes on SmolLM2 and 1.40 times on Qwen3, pooling all edit types. Components of the error point in similar directions. Uncorrelated pairs would give an energy ratio near one in expectation.
- **Higher orders matter.** After subtracting all pair interactions, what remains contains effects involving at least three sites. In large block removals these terms can offset part of the pair correction. Pooling emphasizes the largest disturbances. Across all types the correction still reduced the error in 106 of 128 eight-edit trials on SmolLM2 and 118 of 128 on Qwen3. A minority of large failures outweighed those gains in squared error.

The [fixed-write intervention](finite_effects.md) tested a different distinction. For each of 224 head-pair combinations on eight passages per model, we ran an extra experiment that subtracted the later site's original contribution even after the earlier edit changed its input. The first component of the error measures how much it matters that the removed contribution itself changes. The other measures how differently later computations respond to the same subtraction.

| Two-site test | Changed contribution, relative RMS | Remaining nonlinear response, relative RMS | Cosine between components |
|---|---:|---:|---:|
| SmolLM2-1.7B, head pairs | 0.54 | 0.88 | −0.06 |
| Qwen3-4B, head pairs | 0.53 | 0.85 | −0.01 |
| SmolLM2-1.7B, blocks | 1.16 | 1.01 | −0.58 |
| Qwen3-4B, blocks | 0.89 | 0.63 | −0.17 |

In both larger models, the remaining nonlinear response was larger in pooled magnitude for head edits. For block edits, changing what gets removed was larger. The two effects can partially cancel, especially for SmolLM2 blocks. Each magnitude is normalized by the total, so the columns need not sum to one. The split depends on where we place the intervention boundary.

## Scope, checks and artifacts

This is evidence for a local explanation and for ranking intervention risks across sizes in two families. It does not establish a general law for all models or a calibrated guarantee for an individual edit. The experiment concerns the final position and the exact next token in historical English prose. The earlier label-guided steering experiment was outside this extension.

All 100 spot-checked decisions agreed with independent native CPU evaluations. Across the four checkpoints the largest audited margin difference was below 0.00018. All recorded full-strength quadruple endpoints agreed with the corresponding ordinary joint measurement at the precision of the centered RMS diagnostic. The theory probes use only eight independent books per model. The uncertainty intervals are descriptive and unadjusted for multiple comparisons.

| Model | Frozen inputs and forecasts | Results | Native replay |
|---|---|---|---|
| SmolLM2-360M | [Commitment](results/smol_small/commitment.json) | [Summary](results/smol_small/summary.json) | [Audit](results/smol_small/audit.json) |
| SmolLM2-1.7B | [Commitment](results/smol_large/commitment.json) | [Summary](results/smol_large/summary.json) | [Audit](results/smol_large/audit.json) |
| Qwen3-0.6B | [Commitment](results/qwen_small/commitment.json) | [Summary](results/qwen_small/summary.json) | [Audit](results/qwen_small/audit.json) |
| Qwen3-4B | [Commitment](results/qwen_large/commitment.json) | [Summary](results/qwen_large/summary.json) | [Audit](results/qwen_large/audit.json) |
