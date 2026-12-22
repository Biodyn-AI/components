# Separating two sources of interaction in a real decoder

The [local calculation](theory.md) identifies two ways that a joint removal can differ from the sum of its parts. Here is a finite intervention that distinguishes them without access to derivatives.

Use the point of the **second removal** as a boundary. For a head we take the concatenated head outputs before projection, for a neuron or group the MLP products before the down projection, and for a block its output residual stream. Include any bypassed state the rest of the model needs in the state vector. Let $x$ and $x'$ be the states at that point before and after the first edit. Let $w$ and $w'$ be the selected contributions in those states, with zeros on bypass coordinates. For a block, $w$ is the block output minus its input. Let $L$ map the state through the rest of the network to centered token scores. Then

$$
z_0=L(x),\quad z_i=L(x'),\quad z_j=L(x-w),\quad z_{ij}=L(x'-w').
$$

A fifth run subtracts the originally measured contribution from the altered state, giving $z_*=L(x'-w)$. It need not represent an ordinary deletion. It is an experimental control that keeps the removed vector constant. The following equality is exact.

$$
\underbrace{z_{ij}-z_i-z_j+z_0}_{\text{joint prediction error}} =
\underbrace{z_{ij}-z_*}_{A}
+ \underbrace{z_*-z_i-z_j+z_0}_{C}.
$$

- $A$ measures the effect of replacing the original removal by the actual changed removal. The remaining network still transforms this difference.
- $C$ measures the effect of applying the same removal to two different states. It vanishes when $L$ is affine on the relevant region. Writing $d=x'-x$ gives the exact curvature identity under smoothness.

$$
C=-\int_0^1\!\int_0^1 D^2 L(x+u d-vw)[d,w]\,du\,dv.
$$

The decomposition uses the specified boundary. Moving that boundary changes the interpretation. For example, the remainder of the source block after a head projection belongs to $L$. For a whole block the readout starts at the next block. This is a finite comparison, separate from a unique attribution of the mixed derivative to internal paths.

For each type on the first eight passages, the experiment evaluates all 28 doubles, giving 224 comparisons per checkpoint. The two components can oppose each other. Their squared norms add with a signed cross term,

$$
\|R\|^2=\|A\|^2+\|C\|^2+2\langle A,C\rangle.
$$

The saved path metrics divide each component's pooled root mean square by that of $R$. These ratios can exceed one. The reported cosine is computed after concatenating the centered vectors across all trials in the group. It weights high-energy cases heavily. The count of cases with $\|A\|>\|C\|$ weights each case equally. Both summaries help distinguish a common pattern from a few unusually strong edits.
