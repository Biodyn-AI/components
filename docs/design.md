# When do individual removals predict a joint removal?

An **ablation** removes a component’s contribution during a model run. We measure how each ablation changes the scores for the next token, then add those changes to forecast what happens when we make several removals together. Two questions guide the study.

1. Can the individual runs tell us how far that forecast will miss?
2. If we also measure every pair, how much of the observed interaction should we add to the forecast?

## What counts as one observation?

For each passage and model we sample eight distinct decoder blocks. We intervene at the last input position only. Later computations respond to the modified state. At each depth we test four kinds of edit separately.

| Record label | One edit |
|---|---|
| `head` | Zero the outputs of two randomly selected attention heads. |
| `neuron` | Zero the feed-forward channel with the largest absolute activation in the intact run. |
| `group` | Zero a random eighth of the feed-forward channels. |
| `layer` | Bypass the whole decoder block. |

We [fix the sites and draw combinations](../archive/idea2/expansion/pythia_trace/composition/frontiers/design.py) before combining edits. Each joint run uses one kind of edit. For each kind we test all 28 pairs, eight of the 70 possible sets of four, and the set of all eight. This gives **148 joint runs per passage and model**. Eight head edits remove 16 heads.

| Phase | Documents | Passages | Checkpoints | Joint runs |
|---|---|---:|---:|---:|
| [Fitting](../archive/idea2/expansion/pythia_trace/composition/frontiers/passages.md) | 16 books | 64 | 2 | 18,944 |
| [Exploratory analysis](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/protocol.md) | 32 other books | 32 | 4 | 18,944 |
| [Wikipedia test](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external_protocol.md) | 64 articles | 64 | 4 | 37,888 |

We fitted predictors on SmolLM2-360M-Instruct and Qwen3-0.6B. The exploratory book analysis added SmolLM2-1.7B-Instruct and Qwen3-4B. An older 16-book evaluation in the archive contributes no rows to these totals.

The book results motivated the stronger controls and the half correction. The Wikipedia test used the two fitting checkpoints plus GPT-2 small and Pythia-410M, both from families unseen during fitting. We saved all four sets of additive forecasts before measuring joint outcomes. The [checksums](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external/commitment.json) document file versions without providing independent preregistration.

## Predicting the size of the miss

Let $F_S$ be the vector of next-token scores before softmax, with its mean subtracted, after removing set $S$. Write $F_0$ for the intact scores and $d_i$ for the change under edit $i$ alone. The norm is the root mean square (RMS) across all output scores. The additive forecast and its observed error size are

$$
\widehat F_S = F_0 + \sum_{i\in S} d_i,\qquad r_S = \lVert F_S-\widehat F_S\rVert.
$$

For individual sizes $s_i=\lVert d_i\rVert$, define total strength $E$ and balance $b$ by

$$
E^2 = \sum_i s_i^2,\qquad b = \sqrt{\frac{1-\sum_i(s_i^2/E^2)^2}{2}}.
$$

For instance, sizes 3 and 4 give the same total strength as 0 and 5. The first pair has greater balance. All inputs to these summaries come from individual runs on the same passage.

The [Wikipedia regressions](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/replicate_fit.py) pool the two fitting checkpoints. For each edit kind and count, the control predicts log error from $\log E$, its square, cancellation among changes, and edit locations. The comparison adds only $\log b$. Coefficients stay fixed on Wikipedia. A separate simple rule, $0.948176 E^2 b$, uses a multiplier fitted on development pairs alone.

## Reading the results

The [Wikipedia report](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external_report.json) separates three outcomes.

- **Score error.** The error factor is $\exp(\mathrm{mean}(|\log(\widehat r/r)|))$, where $\widehat r$ predicts the error size $r$. One is perfect. Adding balance lowered this factor on all four checkpoints. Root mean squared error in raw score units increased on three, so the improvement depends on how large misses are weighted. Other measures of concentration performed similarly.
- **Probability error.** Total variation is half the sum of absolute differences between forecast and observed token probabilities. Checking the highest predicted quarter within each article, kind and count captured 44–54% of total variation with balance. This simulation selects seven pairs and two sets of four per kind. It excludes the sole eight-edit candidate.
- **Token choice.** A switch changes the intact model’s highest-scoring token. A hit requires predicting the exact new winner. Improved score estimates gave inconsistent gains in [finding incorrect winners](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/decision_checks.json). These tests measure agreement with the edited model, regardless of the actual continuation.

## Using measured pairs

For each pair, subtract its additive forecast from its observed scores. Sum these difference vectors and add either the full sum or half of it to the larger set’s forecast. This costs 28 extra pair runs for eight edits. For one target, a direct measurement costs less.

For eight whole blocks, the half correction reduced pooled RMS error by 33–44% relative to the full correction across Wikipedia checkpoints. On Pythia it raised correct winners from 21 to 30 of 64. On GPT-2 both versions got 13 right. For head edits the full correction had lower pooled error on three checkpoints. Block edits were much stronger than head edits at the same depths, so this comparison cannot separate component identity from edit strength.

The [analysis](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external_report.py) resamples whole articles 2,000 times for paired 95% intervals because many trials reuse each text. Results concern short English passages and a single prediction position. The [training-book resampling](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/training_sensitivity.json) and [random forest comparison](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/tree_check.json) were added after seeing GPT-2 results.
