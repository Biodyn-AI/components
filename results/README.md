# Results and supporting records

Each Wikipedia row represents 9,472 joint interventions on the same 64 articles. Interventions on one article share both text and components. The 95% intervals below resample articles 2,000 times and keep the two methods paired on each draw.

## How well can individual removals predict the size of a miss?

[Download the four-row CSV](wikipedia.csv) · [Full evaluation report](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external_report.json)

| Checkpoint | Control factor / balance factor [95% interval] | Raw RMSE, control → balance | Exact destinations / actual switches |
|---|---:|---:|---:|
| GPT-2 small | 1.143 [1.124, 1.168] | 0.377 → 0.449 | 960 / 1,543 |
| Pythia-410M | 1.130 [1.106, 1.160] | 0.154 → 0.171 | 929 / 1,321 |
| SmolLM2-360M | 1.225 [1.187, 1.267] | 0.187 → 0.162 | 1,085 / 1,373 |
| Qwen3-0.6B | 1.129 [1.110, 1.147] | 0.128 → 0.140 | 734 / 1,015 |

A factor ratio above one favors the regression with balance. Raw root mean squared error (RMSE) puts more weight on large misses. The last column tests the additive forecast of the winner itself. The target is the edited model’s choice, regardless of which word actually followed in the text.

![Factor ratios by number of removals, with most estimates above one and the largest benefits at two edits](Figure_1.png)

The [cross-platform check](reference/README.md) compares optional random forest refits on Apple Silicon and Linux x86-64. All four point ratios agree to the three decimals shown in the paper.

The three series compare two, four and eight edits. Pairs account for 28 of the 37 sets within each edit kind. The [refitting analysis](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/training_sensitivity.json) also weights the three counts equally and resamples the 16 training books.

## What should be checked directly?

We simulated checking 2,304 of 9,216 two- and four-edit candidates per checkpoint. The control captured 41.7–50.4% of total variation between forecast and observed next-token probability distributions. Adding balance captured 43.7–54.0%. The sole eight-edit candidate in each group is excluded from this ranking.

For wrong winners, the gap between the leading forecast and its closest rival matters. After dividing both error estimates by the adjusted gap, including balance yielded −4, +2, +10 and +1 additional wrong winners found in table order. Only the SmolLM2 interval excluded zero. [Decision checks](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/decision_checks.json)

## How much of the pair correction helps?

![Half-to-full correction error ratios for eight removals, by component kind and checkpoint](Figure_2.png)

Here a ratio below one favors adding half the measured pair correction. For eight whole blocks, a full correction increased pooled error relative to simple addition on every Wikipedia checkpoint. A half correction improved on both. All 28 measured pairs cost extra runs. A researcher interested in just one combination can evaluate it directly more cheaply.

## Files

| Question | Editable table | Source analysis |
|---|---|---|
| Does the split of strength matter? | [Error factors](table_scale.tex) | [Wikipedia evaluation](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external_report.py) |
| What does the top quarter capture? | [Verification budget](table_budget.tex) | [Ranking and tie handling](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/external_report.py) |
| Which switches are recovered? | [Token decisions](table_switch.tex) | [Additional checks](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/decision_checks.py) |
| Should the correction be halved? | [Eight edits](table_eight.tex) | [Pair diagnostics on books](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/review_pairs.py) |
| Does refitting change the result? | [Sensitivity](table_refit.tex) | [Book bootstrap](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/training_sensitivity.py) and [random forests](../archive/idea2/expansion/pythia_trace/composition/frontiers/larger/tree_check.py) |

Vector figures are available for [balance](Figure_1.pdf) and [pair correction](Figure_2.pdf). The [plot script](../archive/idea2/nlpj/replication/figures.py) and [table script](../archive/idea2/nlpj/replication/tables.py) consume the numerical reports directly.

### CSV columns

- `model` and `joint_sets` identify the checkpoint and number of evaluated sets.
- `control_factor`, `balance_factor`, `factor_ratio`, `ratio_lower` and `ratio_upper` give the two error factors, their ratio and the paired 95% interval.
- `control_rmse` and `balance_rmse` are prediction errors in raw score units.
- `candidates` and `checks` give the eligible pool and selected count. `control_tv_share` and `balance_tv_share` are fractions of summed total variation captured, each between zero and one.
- `exact_switch_hits` and `actual_switches` are the numerator and denominator for exact switch recovery across all edit counts.
- `blocks_half_over_full` and `heads_half_over_full` compare pooled root mean squared errors after half and full corrections for eight edits.
