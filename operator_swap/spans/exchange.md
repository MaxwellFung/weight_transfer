# What would make a group of blocks exchangeable?

Let A be the recipient and B the donor. Let x be the sequence of hidden vectors before the cut in A, and let P and Q be affine maps applied to each position. Let G denote the donated span and R the remaining recipient layers and vocabulary head. We test

    recipient prefix → P → G → Q → R

The maps can have different shapes. Q is fitted at the exit depth. It does not have to invert P.

### Three distinct claims

1. **Portable behavior.** On a held-out prompt, changing only donor weights from rule 1 to rule 2 should change the output to the corresponding correct answer. Success on both with the same maps is stronger than success on either rule alone.
2. **Equivalent computation.** The span behaves like the recipient’s own independently trained span under mapped inputs, even when the prompt, task or activations are perturbed. Ordinary task accuracy alone cannot establish this.
3. **Equivalent weights.** A restricted change of basis actually relates the parameters. Neither a successful handoff nor success on the first two claims establishes this.

### Why donating more blocks could help

Suppose corresponding computations at depth i use coordinates related by a map Tᵢ. The strongest form of local compatibility is

    Bᵢ(Tᵢ x) ≈ Tᵢ₊₁ Aᵢ(x).

For a span, the inside maps cancel when this relation holds. More importantly, the span can still agree at its boundaries even if no layer-by-layer correspondence exists. Keeping donor attention, intermediate features, normalizations and residual updates together removes any need to translate each internal state. Moving the exit later also leaves fewer recipient layers that can amplify translation errors.

A successful late exit has an alternative explanation. The donor may have almost finished computing the answer and the recipient may only need to read a digit. This is why we separate the last two recipient blocks from the head-only control.

### Why matching ordinary activations is insufficient

Write Q(z) = Wz + b. If G₀ and G₁ are the original and learned donor spans, then

    Q(G₁(Px)) − Q(G₀(Px)) = W [G₁(Px) − G₀(Px)].

The intercept cancels. Calibration before learning constrains W only on directions present in the paired examples. Components of a learned change outside that span are unidentified by the data. Even with full rank, weakly represented directions can be badly estimated. A useful exit must preserve the part of the learned change that affects the recipient’s answer. Exact vector reconstruction everywhere would be stronger than necessary.

For a single linear operation an invertible change of input and output coordinates can be folded directly into its weight matrix. A transformer also uses dot-product attention, rotary positions, normalization, gated nonlinearities and residual additions. An arbitrary rotation through the entire block does not in general preserve those operations. This experiment moves the block weights intact and fits maps at the boundaries. It does not derive a weight-by-weight coordinate transformation.
