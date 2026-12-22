# When can we trust predictions about joint removals?

**We can flag many mistakes before running the combined edit.** On new books, we forecast 3,002 changes to the next token. Among the 1,501 changes rated most reliable, the fitted rule got 1,489 exact replacements right. A rule trained entirely on the other checkpoint got 1,485 right. Ranking by the forecast winner's lead alone got 1,241 right. The benefit shrinks when the comparison fixes how often we accept each kind of edit.

![Held-out forecast recovery, selection errors and matched questions](results/comparison.png)

## How far does the earlier result carry?

We tested new passages from 32 books, four passages per book, on SmolLM2-360M-Instruct and Qwen3-0.6B. Sixteen books supplied development examples. All numbers below use the other 16 unless stated otherwise. Each passage and model got a fresh draw of eight depths. The 256 independent draws across the text experiment include 128 held-out draws. Combinations within a draw are dependent.

For each elementary edit we measured how much every token score moved on that passage. Then we added those movements to the original scores to predict the exact new winner. For heads, a single edit removes two head outputs. An active neuron is one MLP channel with the largest absolute gated activation in that block. A neuron group is a random eighth of the MLP. A block edit skips the full block. Every edit affects only the last position.

| Elementary edit | Two edits | Four edits | Eight edits |
|---|---:|---:|---:|
| Pair of attention heads | **192/197** (97.5%) | 83/94 (88%) | 15/19 (79%) |
| Active neuron | **312/328** (95%) | 132/143 (92%) | 21/25 (84%) |
| Neuron group | **329/346** (95%) | 132/142 (93%) | 21/26 (81%) |
| Whole block | **898/1,134** (79%) | 274/467 (59%) | 23/89 (26%) |

The denominator is the number of real switches. Each row has 3,584 two-edit tests, 1,024 four-edit tests and 128 eight-edit tests. The last column is especially uncertain. The sets differ in identity as well as size. [Counts by checkpoint and edit type](results/generalization.json)

For the original four-head test, copying the strongest changed single winner recovered 167 of 197 changes and spoiled 49 stable predictions. Adding the score changes recovered 192 and spoiled just two. Both separate edits left the winner unchanged in 25 of those switches, and addition recovered 21. For example, on a SmolLM2 passage ending “the Athenians did not fight for the”, each individual removal left “liberty” first. The combination made “sake” win, as forecast. This example was selected after scoring. [Passage pg7142/867926](passages.json) · [forecast](results/smol_test_forecast.json) · [measurement](results/smol_test_score.json)

## Knowing when the forecast will fail

The key distinction is between a large lead and a lead large enough to survive errors in the prediction. We measured the size of each separate edit by the standard deviation of its score changes across the vocabulary. For two edits, the simple interaction score multiplies their sizes and divides by the forecast winner's lead. For larger sets, it combines the pairwise products by their root sum of squares. A fitted logistic regression also uses the model, type, location and number of edits, the initial lead and whether a switch was forecast. No joint test outcome enters either score.

| Ranking from lower to higher risk | Errors in safest half of all 18,944 cases | Errors in safest half of 3,002 predicted changes | Errors in safest half of 1,720 predicted block changes |
|---|---:|---:|---:|
| Winner's lead alone | 140 | 260 | 191 |
| Product score divided by lead | 0 | 53 | 117 |
| Fit on the other model's development books | 0 | 16 | 85 |
| Fit on both models' development books | 0 | 12 | 80 |

Each column ranks its own subset. The zero in the first column needs context. Only **75 of 9,472** cases accepted by the joint fit predicted any change. The second column asks a harder question by requiring every accepted prediction to name a replacement. Here the jointly fitted rule increased accuracy by 16.5 percentage points over the lead alone, with an exploratory 95% document bootstrap interval of 14.0 to 19.5 points.

Whole blocks accounted for 525 of 570 mistaken switch predictions. Requiring 50% coverage **separately within every model, edit type and edit count** reduced the advantage. Among the same total of 1,501 switch predictions, expected errors fell from 176.5 to 116.5, or 120.5 using the fit from the other model. Fractional counts reflect groups with odd sizes. Thus part of the strong pooled result comes from spotting which classes of edits are harder. The rule also helps within classes.

With a fixed predicted-error cutoff of 10%, the joint fit accepted 16,881 of 18,944 cases with 96 mistakes. Coverage and error rates depend on the mixture of interventions. [Risk protocol](risk_protocol.md) · [risk metrics](results/risk_results.json) · [selection checks](results/sensitivity.json)

### How large is the unpredicted part?

As a separate test, we fitted one multiplier on development doubles to predict the size of the unexplained shift across vocabulary scores. Multiplying the two effect sizes and scaling by 0.948 gave a typical multiplicative error of 1.85× on the held-out set. A rule using only the combined magnitude of the single edits gave 2.55×, and a fixed guess gave 4.50×. The product rule landed within a factor of two in 64% of cases. This is an empirical approximation. It leaves substantial variation unexplained. [Definition and timing](protocol.md) · [scaling results](results/scale_results.json)

## Can we steer what the answer means?

We wrote 32 capital questions, 32 arithmetic problems and 32 word-meaning questions. Each appeared twice with the options reversed. The selector knew the intended answer. It chose one of the 28 joint edits for both orderings. Success required the right content to win under **both letters**. The principal comparison is between A and B. The stricter comparison requires the letter to beat every vocabulary token.

| Model and edit | Initially incorrect on at least one order | Any joint edit worked | Newly solved by our choice | Expected from 9 random tries | Learned list of 9 | Initially solved items lost |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 heads | 91 | 19 | **18** | 13.1 | 12 | 0 |
| SmolLM2 neuron groups | 91 | 21 | **18** | 15.1 | 13 | 0 |
| SmolLM2 blocks | 91 | 34 | 14 | 15.4 | 26 | 2 |
| Qwen3 heads | 26 | 3 | 3 | 2.5 | 2 | 0 |
| Qwen3 neuron groups | 26 | 3 | 3 | 2.5 | 3 | 0 |
| Qwen3 blocks | 26 | 9 | 6 | 7.7 | 7 | 1 |

The selector gets eight elementary trials and one joint trial on both prompts. Random search gets nine distinct joint attempts. The learned list uses outcomes on the other items and then gets nine attempts. Budgets count interventions, with no claim of equal runtime. On SmolLM2, head selection improved on random search by 5.4 percentage points among eligible items (paired item bootstrap interval 2.2–9.1 points). Trying the eight individual edits alone solved 12 items. On Qwen3 all three head successes were already possible with individual edits. Block search was often more effective than the additive strategy.

**The gains are largely about answer order.** On the unedited questions SmolLM2 chose the same letter in 85 of 96 pairs, Qwen3 in 18 of 96. When both orders informed the head selection, SmolLM2 improved from 5 to 23 items correct in both orders. Of the 18 newly solved items, 12 were arithmetic, five word meanings and one capital. Qwen3 improved from 70 to 73, all three gains in arithmetic. The same head counts held with unrestricted vocabulary scoring. Yet Qwen3's total correct responses across the 192 prompts remained 158. For SmolLM2 the total rose from 95 to 101.

Only six SmolLM2 items and eight Qwen3 items were wrong in both orders initially. No chosen intervention corrected both orders for any of them. Across all candidate edits, only a block edit on one SmolLM2 item could do so. Steering toward the distractor also worked on some initially inconsistent pairs, making both orders prefer it on 14 additional SmolLM2 and four additional Qwen3 items with head edits. This is limited evidence for changing preferences. It offers little evidence for repairing knowledge.

### What happens if the selector sees only one ordering?

| Model, head edits | Order used for selection | Unseen reversed order | Both orders correct |
|---|---:|---:|---:|
| SmolLM2 | 48 → 71 | 47 → 27 | 5 → 4 |
| Qwen3 | 79 → 85 | 79 → 76 | 70 → 70 |

Each cell shows correct answers out of 96 before and after the edit. The reversal check exposes a risk of measuring apparent improvements on only one wording. In the primary two-order test, the gap between the two orders narrowed for 17 of the 18 SmolLM2 head successes and all three Qwen3 successes. We assessed this last pattern after seeing results by separating the average correct-answer lead from the absolute half-difference across orders. The arithmetic alone cannot identify the internal mechanism. [Question controls](control_protocol.md) · [all choices, target directions and families](results/control_results.json) · [exploratory decomposition](results/bias.json)

## Reliability and limits

- All 18,944 held-out token forecasts and all question choices were saved before measuring the corresponding joint edits. Both the [main commitment](results/commitment.json) and [cross-model commitment](results/cross_commitment.json) are local hash records. Repeating the single edits in the scoring batch reproduced all 18,944 predicted winners.
- The [independent CPU audit](results/native_audit.json) ran 128 native full-sequence forwards and reconstructed 28 predictions. All 156 checked decisions agreed with the archive. The largest difference in audited natural-text winning margins was below 0.00009. Removing the 26 four-head cases with actual winning margins under 0.01 left an advantage of 65 correct predictions over copying in 3,558 cases.
- Uncertainty estimates treat the document or underlying question as the sampling unit. They exclude refitting variation and do not adjust for multiple comparisons. All text experiments use the same two small checkpoints and historical English books. The study tests next-token effects at one position. It does not demonstrate persistent changes to a model or behavior across longer answers.

The most promising paper direction is a test of **when a model's responses to separate removals can predict its response to a combination**. The risk detector transferred between these two checkpoints. Harder interventions and the order-reversal failures give important limits on the claim.

[Study protocol](protocol.md) · [Reproduce the results](reproduction.md) · [Vector figure](results/comparison.pdf) · Previous Pythia and GPT-2 study (outside this archive)
