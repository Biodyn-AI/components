# What can we claim about predicting joint ablations?

**Literature review and exploratory checks · 21 December 2026**

**The best-supported contribution is an empirical finding about forecast error.** On new passages and larger checkpoints in two model families, the sizes of individual edits at the output predict how far an additive forecast will miss. How the total effect is distributed across edits carries information. The evidence is much weaker for using that extra information to decide which exact replacement tokens to trust.

I found direct precedents for the decomposition, its weak-intervention orders, the two mechanisms, the polynomial used as an error scale and the comparison of perturbation size with the winning margin. **I would withdraw any priority claim for these mathematical ingredients.** I found no paper in the sources reviewed that tests this particular estimate of joint error from same-prompt single-edit output norms across checkpoint sizes, then checks its value for unrestricted token selection under matched coverage. This is a bounded search result. It cannot establish priority.

[Original study](README.md) · [Frozen theory](theory.md) · [Finite experiment](finite_effects.md) · [31 references in BibTeX](related_work.bib) · [New analysis](novelty_checks.py) · [Numerical results](novelty_checks.json)

## The contribution I would put in the abstract

> We ask whether individual ablations on a prompt predict the error of adding their effects on the full vector of next-token logits. We use centered logit changes to estimate the size of the missing interactions before running the combined ablation. A scale fitted on two-edit cases from smaller models transfers to larger SmolLM2 and Qwen3 checkpoints, including combinations of four and eight edits. It improves on a fitted function of total edit strength. At equal coverage within intervention type and count, its advantage over a simpler strength-based rule for selecting exact token predictions remains uncertain. Measuring every pair reveals a further limit. Adding the measured interactions sharply reduces pooled error for attention-head removals but can increase it for whole-block removals.

Use **centered logit error** as the primary endpoint. The exact replacement token is a separate decision endpoint. All accuracy here concerns the edited model's choice, irrespective of the next word in the book.

## The test that separates the two claims

For a fixed passage let $F$ be the vocabulary logits with their mean subtracted. Let $d_i$ be the change under edit $i$ alone and $s_i=\|d_i\|$ its root mean square across the vocabulary. The additive forecast is $\widehat F=F_0+\sum_i d_i$ and its error is $R=F_{\mathrm{joint}}-\widehat F$. Before a joint run we know

$$
E^2=\sum_i s_i^2,\qquad
U=\sqrt{\sum_{i<j}s_i^2s_j^2},\qquad
g=\text{lead of the forecast winner over its closest rival}.
$$

For $E>0$, set $p_i=s_i^2/E^2$. Expanding the square gives

$$
U=E^2\sqrt{\frac{1-\sum_i p_i^2}{2}}.
$$

This shows exactly what the product score adds to squared strength. At fixed total strength it discounts sets dominated by a single edit. Two edits with equal nonzero strength give $U=E^2/2$. If one has zero effect, $U=0$. Such a zero can miss a real interaction, for instance when one removal exposes a backup. This identity motivates a direct control that keeps the same exponent and the same forecast gap.

### 1. Predicting how large the error will be

The [original protocol](protocol.md) froze an estimate of $\|R\|$ equal to approximately $0.948U$, fit on development doubles from SmolLM2-360M-Instruct and Qwen3-0.6B. A competing power law $aE^b$ used the same development split. Each larger checkpoint had 4,736 joint runs on 32 new books. The error factor is the exponential of the mean absolute log ratio of predicted to observed magnitude. One is perfect.

| Held-out model | Product | Fitted power | Squared strength | Power / product error factor, 95% interval |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B-Instruct | **2.00×** | 2.43× | 2.49× | 1.22 [1.18, 1.25] |
| Qwen3-4B | **2.06×** | 2.42× | 2.53× | 1.18 [1.14, 1.21] |

[SmolLM2 factors](results/smol_large/summary.json) and [paired comparison](results/smol_large/increment.json) · [Qwen3 factors](results/qwen_large/summary.json) and [paired comparison](results/qwen_large/increment.json). These intervals are exploratory. Errors of about a factor of two still leave substantial uncertainty on a particular prompt.

**New comparison of aggregation rules.** Of the 4,736 cases, 3,584 contain only two edits. On these, every way of combining pair products agrees. To test the aggregation itself, take the frozen predictions $0.948s_i s_j$ for each constituent pair and compare their root sum of squares (RSS), sum and maximum. All use identical calibration on doubles. They use no observed joint outcomes to construct predictions.

| Model | Edits | Trials | RSS | Sum | Maximum | Fitted power | Power / RSS, 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2 | 4 | 1,024 | **1.74×** | 2.31× | 1.87× | 2.16× | 1.24 [1.15, 1.33] |
| SmolLM2 | 8 | 128 | **1.64×** | 4.36× | 1.86× | 2.30× | 1.40 [1.23, 1.58] |
| Qwen3 | 4 | 1,024 | **1.82×** | 1.96× | 2.16× | 2.26× | 1.24 [1.18, 1.31] |
| Qwen3 | 8 | 128 | **1.58×** | 3.25× | 2.31× | 2.60× | 1.65 [1.51, 1.79] |

The advantage over the power law survives at both larger edit counts. RSS had the lowest point estimate in all four rows. [Paired intervals](novelty_checks.json) still allow a tie with the maximum for eight edits on SmolLM2 and with the sum for four edits on Qwen3. This compares extrapolation from doubles. A rule refitted separately at each count could behave differently.

### 2. Selecting the correct replacement token

**New control.** Among predicted changes only, keep the half ranked safest within each intervention type and count. Compare ranking by largest gap with ranking by smallest $E^2/(g+10^{-6})$ or $U/(g+10^{-6})$. The last two differ only by the concentration factor above. Odd counts and cutoff ties receive fractional weight.

| Model | Predicted switches | Kept | Gap | Squared strength / gap | Product / gap | Product gain over squared strength, points |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 | 706 | 353 | 69.8% | 76.3% | 76.3% | **0.0 [−3.0, 2.1]** |
| Qwen3 | 566 | 283 | 87.5% | 88.2% | 89.6% | **+1.4 [−1.4, 3.5]** |

Against gap alone, the product gains 6.5 points [2.3, 10.1] and 2.1 points [−2.1, 7.2]. Against squared strength, neither interval excludes zero. Equal accuracy can come from different selections. The original multivariable regression uses additional features. Its [pooled 90.4% and 98.9%](README.md) concern a different ranking and allow changes in the mix of edit types. They cannot establish the value of the product term in isolation.

A vocabulary-wide error can be large while its values at the two leading tokens are similar. The whole-vector magnitude and the error along a particular winner–rival difference answer different questions. This explains why a better magnitude forecast need not give a better decision, a distinction also made in [ObserverBench, §4](https://arxiv.org/html/2609.03026v1#S4).

**Status and reproducibility.** These extra controls were chosen after inspecting the original results. They reuse the same books and supply no independent replication. From this directory run `python novelty_checks.py` to print the [saved tables and intervals](novelty_checks.json) and `python -m unittest discover -s tests` for the tests. The script verifies the committed inputs via [cases](summarize.py), checks that constituent forecasts reproduce the archived RSS rule, and uses 2,000 paired book resamples within genre. Selection cutoffs are recomputed per draw. Intervals are descriptive, without multiple-comparison adjustment. No model weights or new forward passes are needed.

## Where the theory comes from

### Exact interaction terms and their orders

**Direct overlap.** For a set $S$, write $v(S)$ for the centered logits when precisely those gates are active at their chosen removal strengths. With $\Delta_i v(S)=v(S\cup\{i\})-v(S)$ for $i$ outside $S$, the measured pair term is $D_{ij}=\Delta_i\Delta_jv(\varnothing)$. Centering is linear. Applying the scalar identities coordinatewise gives the vector statements.

- [Gong et al., CoAx v3, §2.2, Eqs. 4–6](https://arxiv.org/html/2607.01940v3#S2.SS2) already decompose vector logit changes under joint ablation into all orders. Their change convention is clean minus edited, so our pair term is the negative of their centered pair interaction for the same masks. [Vaidyanathan et al., Theorem 4.1](https://arxiv.org/html/2606.27510v2#S4) give the counterpart for multi-component activation patching. [Kim and Lim, §3, Eqs. 4–5](https://arxiv.org/html/2611.27911v1#S3) apply inclusion–exclusion to retained layer subpaths with other layers replaced by identity. Their anchor and readout differ.
- In [Sundararajan et al., Eq. 4](https://proceedings.mlr.press/v119/sundararajan20a/sundararajan20a.pdf#page=3), fix the permutation to depth order. At order two the highest-order terms are $\Delta_i\Delta_jv(P_i)$ for $i<j$, with $P_i$ the prefix before $i$. They sum to $R$. At order three the lower orders are the anchored singles and pairs, and the prefix triples sum to $T=R-\sum_{i<j}D_{ij}$. This is the fixed-order construction before averaging permutations. Integrating derivatives along the actual continuous gates gives our rectangular integrals and sup bounds. [Khemais, Remark 3 and Proposition 2](https://arxiv.org/html/2608.03629v2#S5) gives the two-layer integral explicitly for weight-space ablation.
- [Deng et al., Theorem 1](https://arxiv.org/html/2303.01506v2#S3.SS2) relate interactions to Taylor terms grouped by distinct variables. A term with powers $a_i^2 a_j$ is already in the finite pair difference. Our finite-order bounds need only the stated smoothness. They do not require a convergent infinite Taylor expansion.

**Closest recent result.** [Xu, 17 December 2026, Proposition 2.2 and Theorem 2.5](https://arxiv.org/html/2612.29462v1#S2) separates changes in a later update from nonlinear readout and proves the earliest order for interactions among distinct targets in sequential systems. To see the connection, put the state boundary at each edit and write its local map as $B_i(h)-t y_i W_i(h)$, with $y_i$ in $[0,1]$ and $W_i$ the removable write. All intervening maps may depend on the state, while each selected $y_i$ enters directly only once. Under Xu's uniform smoothness and fixed-length assumptions, take $\eta=t$ and apply the result to each output coordinate. Integrating over the $r$ target variables gives a finite $r$-site difference of order $O(t^r)$. The leading coefficient may vanish.

[Xu, Table 3](https://arxiv.org/html/2612.29462v1#S4) already reports slopes of 1.99 and 2.87–2.91 for second- and third-order fast-state terms in pretrained test-time-training models. Our sweep concerns aggregate residuals on text after passing through the rest of a decoder. [Olivieri and Pérez Rodríguez, Fig. 2](https://arxiv.org/html/2605.25225v2#S8) also sweep superposition error for two injected directions at one site. [Zhang and Wang, §3](https://arxiv.org/html/2606.09899v2#S3) study quadratic error, cubic remainder and reliability for a gradient approximation to patching a single component.

**Decision-level overlap.** [Xu, Appendix T.3, Tables 14–15](https://arxiv.org/html/2612.29462v1#A20.SS3) also recomputes the argmax of five centered logits after dropping or truncating interaction orders for retained operations. Its outcome is task-label accuracy. Our target is the edited model’s exact choice across the vocabulary, including cases where that choice changes. Reconstructing an argmax from truncated interactions is already in the literature.

**What our sweep supports.** From strength ⅛ to ¼, residuals grew 4.02× and 4.03× on 29 and 28 of 32 trajectories clearing the numerical floor. After subtracting pairs only eight trajectories per model cleared it. Their multipliers were 8.82× and 8.13×, falling to 1.68× and 1.34× with all trajectories included. Each model used eight independent books for this test. [Baligar, §§1–3](https://www.mdpi.com/2079-3197/14/9/212) demonstrates how cancellation in four-point differences can obscure scaling in float32. Our no-edit floor is a sensitivity check. Strong evidence for cubic behavior would require higher-precision replication.

### What the fifth run isolates

**Exact precedent in causal mediation.** In [the finite experiment](finite_effects.md), let $a$ indicate the earlier edit, $x_0=x$, $x_1=x'$, $M_0=w$, $M_1=w'$, and $Y(a,m)=L(x_a-m)$. The mediator is the vector subtracted at the later site. Choose reference vector zero. The [four-way decomposition of VanderWeele, Appendix Proposition 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4220271/) then gives, coordinatewise,

$$
\begin{aligned}
R_{ij} &= (z_{ij}-z_j)-(z_i-z_0)=\mathrm{TE}-\mathrm{CDE}(0),\\
C &= (z_*-z_j)-(z_i-z_0)=\mathrm{INT}_{\mathrm{ref}}(0),\\
A &= z_{ij}-z_*=\mathrm{INT}_{\mathrm{med}}+\mathrm{PIE}.
\end{aligned}
$$

The first line subtracts the controlled direct effect from the total effect of the early edit. $C$ is the reference interaction and $A$ groups the mediated interaction with the pure indirect effect. This is algebra on executable interventions. It needs no observational identification claim. [Vaidyanathan et al., Proposition 3.2](https://arxiv.org/html/2606.27510v2#S3) gives the corresponding curvature formula for a parallelogram of hidden displacements. For $C$ those displacements are $x'-x$ and $-w$.

The distinctive implementation is the extra evaluation $z_*=L(x'-w)$ with the suffix recomputed. It subtracts the original contribution from the altered state, leaving $w'-w$ in the selected contribution. Forcing a head to output its original level would instead give $L(x'-w'+w)$. [Kadu et al., §5](https://arxiv.org/html/2611.39166v1#S5) use a four-point test with the downstream head forced. [Bal, 15 December 2026, §§3 and 9](https://arxiv.org/html/2612.25014v1#S9) studies downstream compensation across ablation doses and Pythia sizes. Neither a fixed-output control nor the general idea of separating downstream responses warrants a first claim.

Our [measurements](README.md) place more pooled magnitude in $C$ for heads and in $A$ for blocks on both larger checkpoints. The boundary and intervention define this allocation. The terms may cancel. A sixth evaluation $L(x-w')$ would split $A$ into the two remaining mediation components. This is a proposed follow-up only.

### Why the pair-product forecast is an empirical hypothesis

- [Blondel et al., Eq. 3](https://proceedings.mlr.press/v48/blondel16.pdf#page=2) define the ANOVA kernel on distinct coordinates. Its degree-two diagonal is exactly $A_2(s,s)=U^2$. [Duvenaud et al., Eq. 2](https://proceedings.neurips.cc/paper_files/paper/2011/file/4c5bde74a8f110656874902f07378009-Paper.pdf#page=2) give the same diagonal up to scale with linear base kernels. [Agrawal et al., Eq. 11](https://proceedings.mlr.press/v97/agrawal19a/agrawal19a.pdf#page=6) put a product of two latent squared scales in the variance of an interaction coefficient.
- Our input to this polynomial is the **observed, same-prompt, centered logit RMS** under each individual edit. A bound on curvature times **internal** displacement norms cannot be converted into a bound using these output norms without further assumptions. A downstream map can hide an internal shift. Even a smooth response $F(a)=F_0+a_1a_2v$ has zero single effects and a nonzero pair effect for centered $v\ne0$.
- The [conditional model](theory.md) assumes expected pair energies proportional to $s_i^2s_j^2$ and zero expected cross-pair inner products given the measured sizes. Under these assumptions $cU$ describes conditional RMS of the pair sum. Extending it to $R$ requires a small higher-order contribution. The empirical coefficient 0.948 is a geometric calibration on doubles. It estimates a different quantity. If logits are multiplied by $\lambda>0$, $R$ scales by $\lambda$ and $U$ by $\lambda^2$. The numerical coefficient is scale-dependent.
- With eight edits, pooled pair-sum RMS divided by the root sum of pair energies was 1.46 and 1.40. Alignment matters. Adding all *measured* pairs left 0.136 and 0.214 of the original pooled RMS error for head edits, versus 1.515 and 1.067 for blocks. [SmolLM2 diagnostics](results/smol_large/summary.json) · [Qwen3 diagnostics](results/qwen_large/summary.json). The useful estimate of magnitude coexists with strong departures from the simplest conditional model. Measured corrections require extra runs and never entered blind selection.

## The closest experiments and the remaining distinctions

| Prior evidence | Implication for the paper |
|---|---|
| [Shah et al., COAR, §4 and Appendix B](https://arxiv.org/html/2404.11534v1#S4) learn component models and include a leave-one-out additive baseline. [CoCurve v2, Appendix B.2](https://arxiv.org/html/2607.17568v2#A2.SS2) tests summed finite logit changes on held-out text and varies single-unit strength. | Predicting combined ablations from singles is established. CoCurve compares predicted and measured Fisher quadratic risks. Equal squared lengths can conceal opposite directions. We forecast the norm of the **difference** between vectors. |
| [ProxySPEX, Fig. 10](https://arxiv.org/html/2505.17495v2) estimates interactions among attention heads for pruning. [Espalier, §2](https://arxiv.org/html/2612.00450v1#S2) uses joint first-order geometry for estimating how well a subset transmits a counterfactual change. | Specify the observable and the measurements purchased. Estimating the error left after adding complete single edits differs from selecting a circuit or a pruning mask. |
| [Erramilli, Mechanistic Tomography, §§5.5–5.6](https://arxiv.org/html/2608.19338v1#S5.SS5) tests fitted interactions on unseen interventions. Results improve on GPT-2 IOI and show no clear MAE gain on a Qwen2.5-7B refusal task. [Ma et al., §§3–4](https://arxiv.org/html/2610.21261v2#S3) relate SAE coalition residuals to higher orders and ranking mistakes. | There is precedent for context-dependent returns to pair modeling. Our measured finite differences are anchored at the unedited state. Unlike a best fit over a fixed mask distribution with nested function classes, adding anchored pairs can increase even the population squared error. |
| [Du et al., §7.1, Proposition 1 and Appendix I.3](https://arxiv.org/pdf/2609.26621#page=11) compare vocabulary RMS disturbance with the top-two gap and derive the exact rival-crossing condition. [Kalitaa and Singh, Eq. 7](https://arxiv.org/html/2610.36640v1#S3.SS3) give the $\sqrt{2}$ Euclidean bound. | Our $\sqrt{2V}$ follows by changing the norm to vocabulary RMS. Our empirical question is whether a pre-joint estimate of the disturbance helps. A guarantee would require control of rival-specific errors. |
| [Liang et al.](https://arxiv.org/abs/2405.05160v2) study margin-based selective classification under shift. [Nasir and Khan, §§3–4](https://arxiv.org/html/2611.38190v1#S4) selectively verify transferred deletion interactions by querying subsets of retrieved passages. | The target here is exact agreement with a jointly edited model over its full vocabulary. Each target checkpoint supplies fresh single-edit measurements. Transfer concerns the fitted rule, and the two larger checkpoints belong to families seen in development. |

Other nearby tests reinforce these distinctions. [Li, §3](https://arxiv.org/html/2608.25315v1#S3) shows how measured single responses cancel pure curvature in an order-swap contrast. [Piontkovskaia and Nikolenko, P4](https://arxiv.org/html/2607.16821v1#S5.SS1) derive a quadratic leading term for the hidden response to adding two task vectors. [Ji et al., §5.4](https://arxiv.org/html/2611.00640v1#S5.SS4) compare local mixed geometry with finite ablation effects across training. [Vaidyanathan et al., December revision](https://arxiv.org/html/2610.04017v2) use interaction information to discover circuits whose components can be missed by individual rankings.

## Publication judgment and search limits

**Theory alone has low novelty. The empirical contribution is credible and narrow.** I would lead with the error estimate and the contrast between head and block corrections. I would report token selection as a secondary, mixed result. The estimate gives no calibrated safety guarantee. On Qwen3-4B, the original regression expected about eight errors on 370 accepted predicted switches at the 10% cutoff and observed 22. The experiment covers final-position interventions in historical English prose. The 4,736 combinations per checkpoint share just 32 passages.

The most informative next test would freeze the comparison of $U/g$ with $E^2/g$ on an independent family and genre, matching type and count again. Record actual winner–rival error contrasts alongside RMS to see when the estimated magnitude loses decision-relevant information. For a stronger theory claim, derive and test conditions relating hidden displacement to output sensitivity and pair alignment. The product formula by itself supplies neither condition.

**Search scope.** Targeted web and full-text arXiv searches on 21 December 2026 covered component modeling, activation patching, pruning, sequential writes, selective prediction, precision-induced token flips, causal mediation and interaction kernels. Searches included December preprints and checks of updated versions. Representative query phrases included “joint ablation logit additivity”, “counterfactual prediction component interactions”, “earlier updates later writes”, “pairwise interaction variance product”, “ANOVA kernel” and “token flip RMS margin”. I checked the relevant formula, intervention, observable and held-out information for the closest comparisons. The [bibliography](related_work.bib) specifies the versions used. The newest close result I verified was [Xu, 17 December](https://arxiv.org/abs/2612.29462v1). Several recent references are preprints or workshop papers. Indexing delays, anonymous submissions and concurrent work limit any first-in-literature claim.
