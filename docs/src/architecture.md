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
application of a primitive, computing equal terms once.

## Reading

Lean elaborates a definition into a term built from Mathlib's functions. `@[axle]` reads it
(`Axle/Compile/Read.lean`) as a term built from the primitives, `f.hlo`, such that
`f.hlo = f` holds by definition: `x + y` on vectors becomes `add`, `X * w` becomes `mulVec`, and
`∑ i, x i` becomes `reduce`. Lean's kernel checks the equation, `f.hlo_eq`, when you declare the
function, so reading is not trusted. Your own definitions are unfolded where they are used.

`⊞ i => …` and `∑ i, …` are read by batching. Their body is read once, for every `i` at once, as a
tensor with a leading dimension for `i`. In it, `x i` is `x` itself, `A[j, i]` is `Aᵀ`, a term that
does not read `i` is broadcast, and a product of matrices that read `i` is one batched product.

## Gradients

Before reading, each `∇ f x` is replaced with a term that computes it (`Axle/Compile/Derive.lean`).
`HasRev h x A` says that `A` is the backward step of `h` at `x`: `A ct acc` adds to `acc` the
transpose of `h`'s derivative at `x`, applied to the cotangent `ct`. There is one rule per operation
(`Axle/Compile/Gradient.lean`), such as `rev_add`, whose backward step runs `g`'s after `f`'s, and
each is proven from Mathlib's derivatives. Applying them to the body of `f` gives its backward step
and the proof that it is one, and `HasRev.nabla` says the gradient is the backward step from the
cotangent `1`. Sums of tensors in the result are then written entry by entry, as the reader reads
them. The equation `∇ f x = …` this proves is part of `f.hlo_eq`.

Each `∇` is replaced innermost first, so a gradient of a gradient differentiates an ordinary term.
A rule proves its term differentiable as part of proving its backward step, so nothing more is
needed for derivatives of any order.
