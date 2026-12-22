# Choosing one edit for both answer orders

This protocol applies separately to each checkpoint and intervention kind. [The panel](behavior.md) contains 96 items, each tested twice with the options reversed. Both prompts for one item receive the same eight elementary edits. A candidate is a pair of those edits. We number the 28 candidates from zero in lexicographic order over pairs of indices 0 through 7.

## Choice before observing joint outcomes

[choose](control.py) accepts the ordered prompt records, predicted scores for A and B on each candidate, and the predicted maximum score of all other tokens. It returns one arm index per item, scoring mode and target. Save these choices before testing the joint edits. Neither the observed joint scores nor the best achievable outcome enter selection.

- For the **correct** target, favor the letter encoding the right answer on each order. For the **foil** target, favor the letter encoding the distractor. The targeted letter always reverses with option order.
- In the primary **ab** comparison, use the target letter's score minus the other letter's score. In the stricter **full** comparison, subtract the highest score among all rivals in the vocabulary. The two comparisons may choose different edits.
- Give each edit the smaller of its two predicted margins. Choose the largest such value, using the first arm in a tie. Make a choice even when every value is negative. Apply the same edit to both orders.

## Outcomes and controls

[score](control.py) expects 37 observed conditions in order, starting with the ordinary run, then eight elementary edits, then 28 joint edits. A win requires a strictly positive margin. A tie or a higher outside token in full scoring counts as neither answer. Scores measure next-token preferences, with no claims about persistence or changes to stored knowledge.

The primary count, **successes**, covers items where the same selected edit makes the target win in both orders, among **eligible** items where that was initially false. Report both target directions separately. **Reachable** counts eligible items where any one joint edit wins both orders. An eligible item can already satisfy one order. The stronger reversals **wrong_to_right** and **right_to_wrong** require both orders to move from one answer to the other.

The following controls also count only eligible items. A trial means testing the same edit on both prompts. The additive selector uses eight elementary trials and one joint trial beyond the ordinary run. Budget matching counts trials, without assuming equal wall time.

- **random1** and **random9** give the exact expected counts for uniform search over one or nine distinct joint edits. For an item with s winning arms, nine trials succeed with probability 1 − C(28 − s, 9) / C(28, 9).
- **greedy9** tests a list learned independently for every held-out item. Across all other eligible items in the same model, intervention kind, target and scoring mode, repeatedly choose the unused arm covering the most items still unsolved. Stop at nine arms, breaking ties by smallest index even if no items remain. Count a hit if any of the nine works on the held-out item. The list shares relative edit indices across items. Actual components may differ. The evaluation treats training outcomes on other items as free and uses no outcome from the held-out item for list construction.
- **best_single** counts an item when any one of the eight elementary interventions wins both orders. This comparison allows stopping after observing those trials.

For **delta_vs_random9_pp**, subtract each eligible item's nine-trial success probability from the selected arm's hit indicator, average and multiply by 100. **delta_vs_random9_ci95_pp** uses the 2.5th and 97.5th percentiles of 10,000 bootstrap means from those paired differences, resampling eligible items with replacement using NumPy default_rng seed 5017. Both orders stay together. The interval is conditional on eligibility and the tested setup. Empty strata return null. These descriptive intervals have no multiplicity correction.

## Other reported fields

The report includes **overall**, **by_family**, and **items**. Each summary has scoring mode then target keys. The per-item records preserve the chosen arm, each order's outcome before and after the edit, all winning elementary and joint indices, and the held-out list. **all_hits** includes initial target wins that survive the edit (**preserved**) as well as successes. **lost** tracks initial target wins that fail afterwards.

Every selected edit also receives an accuracy assessment against the correct answer, including when targeting the foil. **fixes** and **harms** are gains and losses of both-order correctness across all items. **net_accuracy_pp** is their difference divided by the number of items, multiplied by 100. **net_order_accuracy_pp** counts changes in individual prompt accuracy across both orders. Null estimates, small eligible groups, and failures of the full-vocabulary criterion should remain visible.

## Secondary transfer check

Use only the first ordering when selecting an edit, maximizing its predicted lead. Apply the same edit to the second ordering without consulting any score from that ordering for the choice. Count target wins before and after the edit separately for the original and the reversed order, and report losses as well as fixes. These are matched paraphrases with letters swapped. Training on a new set of questions is outside this check.
