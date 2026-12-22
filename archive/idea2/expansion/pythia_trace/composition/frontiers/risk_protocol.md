# Can we flag a bad prediction before testing a combined removal?

An error means that the forecast names a different top token than the model with the combined removal. The unedited token may win in either run. The score for each example must be available after measuring the individual edits and before observing any combined test outcome.

## Fit and freeze

Pool all development rows with equal weights. Use their means and population standard deviations to standardize predictors. Divide by one for deviations below 10⁻¹⁰. Freeze both logistic regressions and the four scores on every held-out row before measuring joint outcomes. Training and evaluation documents are disjoint. The regressions predict errors on new texts in the two tested models. This design does not establish whether the same fitted parameters transfer to an unseen model.

- **Margin** ranks risk by the negative gap between the two highest forecast token scores.
- **Interaction** divides the interaction proxy by the forecast gap plus 10⁻⁶. If the centered score shift of each separate removal has vocabulary RMS \(s_i\), the proxy is \(\sqrt{\sum_{i<j}s_i^2s_j^2}\). It is large when multiple edits have large effects. It uses no measured joint effect.
- **Calibrated margin** fits logistic regression using only the log forecast gap.
- **Full** fits logistic regression using both the clean and forecast gaps, the RMS of the centered sum of predicted score shifts, the root sum of squared individual RMS values, the interaction proxy, and the number of edits. These six inputs use natural logs after adding 10⁻⁶. Additional predictors are whether the forecast changes the winner, first edited layer, span and smallest distance between edited layers, a Qwen model indicator, and indicators for group, neuron and layer edits with head edits as the reference.

Both fits minimize summed logistic loss plus half the sum of squared slopes. One extra observation at the mean with error label 0.5 keeps the intercept finite under complete separation. There is no tuning on held-out outcomes. Higher scores indicate greater predicted risk. Only the two logistic models produce probabilities.

## Evaluation

The main comparison is the accuracy gain from retaining the half ranked safest by the full model versus the half ranked safest by raw margin. We also compare probability quality using the reduction in Brier score, computed as the mean squared probability error of calibrated margin minus that of the full model. Positive differences favor the full model in both comparisons.

All four methods report failure AUROC, errors and accuracy in the retained half. Equal scores count as half a win for AUROC. When only one class is present AUROC is undefined. Retention uses the expected error count from uniform selection among tied scores at the cutoff, giving exactly 50% coverage in expectation. Each subset gets its own ranking.

Report pooled results and descriptive breakdowns by model, edit kind and edit count. Also evaluate among rows where the forecast itself predicts a switch. This last subset tests the reliability of predicted changes. It excludes cases in which the forecast missed a switch entirely.

For both pooled differences, resample entire test documents with replacement 2,000 times using NumPy seed 59128. All passages, edits and models for the same document receive the same multiplicity. Recompute the safest half within each replicate. Report percentile 95% intervals conditional on the fitted regressions and study design. The intervals exclude training and model sampling uncertainty.
