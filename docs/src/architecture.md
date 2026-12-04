# Architecture

<img class="diagram-light" src="diagrams/layers-light.svg" alt="Axle in two tiers: compiling, checked by Lean, on the trusted base.">
<img class="diagram-dark" src="diagrams/layers-dark.svg" alt="Axle in two tiers: compiling, checked by Lean, on the trusted base.">

<p class="caption">Axle in two tiers: compiling, checked by Lean, on the trusted base.</p>

Each layer in the table below imports only the ones below it. `Tests/Architecture.lean` checks
this.

| Layer | What it holds |
|---|---|
| `Axle/Compile` | Notation, gradients and their rules, reading a function as primitives, and `@[axle]`. |
| `Axle/Tensor.lean` | Making and reading tensors. |
| `Axle/Trusted/Runtime` | Running StableHLO on XLA through PJRT, and its C bridge. |
| `Axle/Trusted/Lower.lean` | Printing a term of primitives as StableHLO. |
| `Axle/Trusted/Primitives.lean` | StableHLO's operations as Mathlib definitions. |

Only the runtime may step outside Lean's logic, to call into C. Nothing declares an axiom or an
opaque constant. No trusted layer depends on `Axle/Compile`.

## Primitives

A tensor of shape `[d₀, d₁, …]` is Mathlib's `Fin d₀ → Fin d₁ → … → ℝ` (`View`), so a vector is
`Fin n → ℝ` and a matrix `Fin m → Fin n → ℝ`, which is what Mathlib's `Matrix` is. Each StableHLO
operation Axle uses is a definition on these types (`Axle/Trusted/Primitives.lean`): `add` adds
entry by entry, `matmul` is Mathlib's matrix product, `dot` is `dotProduct`, `reduce` sums over a
dimension. Operations on whole tensors take leading batch dimensions, as StableHLO's
`dot_general` does, so that a product of matrices for every `b` is one operation.

There is no other representation of a program. A program is a Lean term built from these
definitions, and `Axle/Trusted/Lower.lean` prints it as StableHLO, one operation for each
application of a primitive, computing equal terms once. A product of a transposed matrix is one
`dot_general` that contracts the matrix along its other dimension, so the matrix is not copied.

## Reading

Lean elaborates a definition into a term built from Mathlib's functions. `@[axle]` reads it
(`Axle/Compile/Read.lean`) as a term built from the primitives, `f.hlo`, such that
`f.hlo = f` holds by definition: `x + y` on vectors becomes `add`, `X * w` becomes `mulVec`, and
`∑ i, x i` becomes `reduce`. Lean's kernel checks the equation, `f.hlo_eq`, when you declare the
function, so reading is not trusted. Your own definitions are unfolded where they are used.

`⊞ i => …` and `∑ i, …` are read by batching. Their body is read once, for every `i` at once, as a
tensor with a leading dimension for `i`. In it, `x i` is `x` itself, `A[j, i]` is `Aᵀ`, a term that
does not read `i` is computed once and broadcast, and a product of matrices that read `i` is one
batched product.

## Gradients

Before reading, each `∇ f x` is replaced with a term that computes it (`Axle/Compile/Derive.lean`).
`HasRev h x A` says that `A` is the backward step of `h` at `x`: `A ct acc` adds to `acc` the
transpose of `h`'s derivative at `x`, applied to the cotangent `ct`. There is one rule per operation
(`Axle/Compile/Gradient.lean`), such as `rev_add`, whose backward step runs `g`'s after `f`'s, and
each is proven from Mathlib's derivatives. Applying them to the body of `f` gives its backward step
and the proof that it is one, and `HasRev.nabla` says the gradient is the backward step from the
cotangent `1`. The equation `∇ f x = …` this proves is part of `f.hlo_eq`.

The backward step of an entry `x i` sends back the cotangent at `i` and `0` elsewhere
(`rev_apply`), and the backward step of `⊞ i => …` or `∑ i, …` sums these over `i`. A backward
step is linear in its cotangent, so the sum can be taken first. The gradient pass moves it inward,
by Mathlib's lemmas such as `Matrix.mulVec_sum` and `Finset.sum_mul`, until it reaches the one-hot
cotangents, where `∑ i, 1 j i • c i = c j` (`sum_one_smul`). The gradient of a layer `⊞ i => φ (z i)`
is then `ct i · φ' (z i)` at each `i`, as in backpropagation. Sums of tensors are written entry by
entry, as the reader reads them, and additions of `0` and multiplications by `1` are removed.

Each `∇` is replaced innermost first, so a gradient of a gradient differentiates an ordinary term.
A rule proves its term differentiable as part of proving its backward step, so nothing more is
needed for derivatives of any order.
