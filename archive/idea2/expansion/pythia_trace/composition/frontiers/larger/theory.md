# Why separate removals can predict a joint removal

Measuring each removal separately already captures every nonlinear response to that removal alone. **The missing terms are precisely the changes in one edit's effect caused by other edits.** This gives a local prediction for weak edits. Predicting the error of full removals from the separate measurements requires additional assumptions.

## What the forecast leaves out

Fix a prompt, the intervention sites and the channels selected on the ordinary run. At strength $a_i$, multiply the selected output by $1-a_i$. For a whole block with input $h$ and output $b(h)$, use $h+(1-a_i)(b(h)-h)$. Later layers process the changed input. Thus zero means no change and one means full removal. Vary strengths without reselecting channels.

Let $F(a)$ be the final logit vector after subtracting its vocabulary mean. Write $\langle x,y\rangle=x^\top y/V$ for vocabulary size $V$, so $\|x\|$ is the root mean square across tokens. Subtracting a common offset leaves every token comparison unchanged. With $e_i$ the gate coordinate vectors, define

$$
d_i=F(a_i e_i)-F(0),\qquad \widehat F=F(0)+\sum_i d_i,\qquad R=F(a)-\widehat F.
$$

**Exact identity.** Order the $k$ edits by depth and put $p_i=\sum_{h<i}a_h e_h$. For twice continuously differentiable $F$,

$$
R=\sum_{i<j}\int_0^{a_i}\int_0^{a_j}
\partial_{ij}F(p_i+u e_i+v e_j)\,dv\,du.
$$

To see this, add the edits one at a time. Edit $j$ contributes the difference between its increment at $p_j$ and its increment at zero. Telescope that difference by adding predecessors $i<j$ in order. Each step is a rectangular difference in gates $i,j$, equal to the double integral above. No term involving only one gate remains.

For a pair, the chain rule gives two concrete sources of interaction. Write $F=L(B(h(a_i),a_j))$, where $h$ is the input to the later edited block, $B$ is that block and $L$ is the remaining network and centered readout. Holding all other gates fixed,

$$
\partial_{ij}F =
D^2 L(B)[D_h B\,h',\partial_{a_j}B]
+DL(B)\,D_h(\partial_{a_j}B)\,h'.
$$

The first term measures downstream curvature. The second measures how the earlier edit changes what the later gate removes. Even a linear readout allows the second effect. A small final score shift can conceal a large internal change.

## Separating pair effects from higher orders

Measure each two-edit residual $D_{ij}=F(a_i e_i+a_j e_j)-F(0)-d_i-d_j$. Let $B_2=\sum_{i<j}D_{ij}$ and $T=R-B_2$. Each $D_{ij}$ is the same integral with $p_i=0$. If $F$ is three times continuously differentiable, telescope the difference between the two integrands along the preceding gates once more. The triangle inequality gives

$$
\|T\|\le\sum_{h<i<j}a_h a_i a_j
\sup_{0\le x\le a}\|\partial_{hij}F(x)\|.
$$

The box inequality holds coordinatewise. $T$ includes only effects involving at least three distinct sites. Pair effects of arbitrarily high degree in their two strengths are already in $B_2$.

**Weak-edit prediction.** Set every active strength to $t$, and remeasure the separate edits at that same $t$. For fixed sites as $t\to0$,

$$
R(t)=t^2\sum_{i<j}\partial_{ij}F(0)+O(t^3),\qquad T(t)=O(t^3).
$$

If the summed mixed derivative is nonzero, halving $t$ should reduce $\|R\|$ by a factor approaching four. Cancellation can produce faster decay. This local result gives no fixed ratio at full strength. Numerical subtraction can dominate tiny residuals, so compare against a numerical floor before interpreting a log slope.

## When a product of measured sizes should work

Let $s_i=\|d_i\|$, and define the [forecast scale](../scaling.py) and a diagnostic that requires actual joint runs,

$$
U=\sqrt{\sum_{i<j}s_i^2s_j^2},\qquad Q=\sqrt{\sum_{i<j}\|D_{ij}\|^2}.
$$

For nonzero single derivatives, $s_i s_j=t^2\|\partial_iF(0)\|\|\partial_jF(0)\|+O(t^3)$. Thus the product has the correct local order. Its coefficient depends on the ratio of mixed curvature to the two single sensitivities. Smoothness alone places no universal bound on that ratio.

**Conditional model.** Across prompts and draws, condition on the measured sizes $S=(s_1,\ldots,s_k)$. Suppose for some common $c$ that

$$
\mathbb E[\|D_{ij}\|^2\mid S]=c^2s_i^2s_j^2,\qquad
\mathbb E[\langle D_{ij},D_{hl}\rangle\mid S]=0
\quad\text{for distinct unordered pairs.}
$$

The first assumption concerns how large the individual interactions are. The second concerns their alignment, including pairs sharing an edit. Expanding the squared norm gives $\mathbb E[\|B_2\|^2\mid S]=c^2U^2$. The reverse triangle inequality in conditional mean square gives

$$
\left|\sqrt{\mathbb E[\|R\|^2\mid S]}-cU\right|
\le \sqrt{\mathbb E[\|T\|^2\mid S]}.
$$

This predicts a conditional root mean square. The frozen study multiplier is the geometric mean of $\|R\|/U$ on development pairs. Those two calibrations can differ even under the assumptions. Rescaling every logit by $\lambda>0$ preserves winners and multiplies $\|R\|$ by $\lambda$ and $U$ by $\lambda^2$. Therefore transferring a fixed multiplier across models is an empirical test.

**Diagnostics on full removals.** Check three quantities separately.

* $Q/U$ tests how well the single effects predict the size of the pair effects.
* $\|B_2\|/Q$ tests their alignment. Its square is one plus the sum of all cross inner products over ordered distinct pairs divided by $Q^2$. The conditional model predicts a ratio of expected energies of one, with individual ratios free to vary.
* $\|R-B_2\|/\|R\|$ measures what remains after including all pair effects. Values above one mean the pair correction increases squared error.

For a pooled energy comparison, take the square root of the ratio of sums of squared numerators and denominators. Report undefined ratios separately. These checks use measured joint outcomes and cannot inform a blind forecast.

**Limits.** With centered unit vector $v$, $F(a)=F(0)+a_1a_2v$ gives zero single effects and a nonzero joint effect. Alternatively, let $F(a)=F(0)+\sum_i a_i u_i+\sum_{i<j}a_i a_j v$ with centered unit vectors $u_i$. At full strength each pair has the predicted size, yet $\|B_2\|/Q=\sqrt{\binom{k}{2}}$ because every interaction points the same way. A pure $a_1a_2a_3v$ term defeats even the pair correction.

## From score error to the winning token

For predicted winner $w$ and rival $j$, let $g_j=\widehat F_w-\widehat F_j>0$. The winner remains unique exactly when $R_j-R_w<g_j$ for every rival. A sufficient condition is $\sqrt{2V}\|R\|<\min_j g_j$ by Cauchy–Schwarz. This worst-case bound can be loose because only errors along competing token directions matter.

To justify a risk ranking, suppose additionally that given the pre-joint measurements $\mathcal G$, each contrast satisfies $\mathbb E[(R_j-R_w)^2\mid\mathcal G]\le b_j^2 U^2$. Then a union bound and Markov's inequality give

$$
\Pr(\text{loss or tie}\mid\mathcal G)\le
\min\left(1,\sum_{j\ne w} b_j^2 U^2/g_j^2\right).
$$

If the closest rival dominates and contrast scales are comparable, this motivates ranking by $U/\min_j g_j$. The [implemented rule](../risk.py) adds a small denominator floor. Many close rivals or large directed errors can invalidate the ranking. The fitted risk model and the rule's observed error rates still require held-out validation.
