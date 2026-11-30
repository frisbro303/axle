#import "@local/tdg:0.1.0": *
#import "diagrams/layers.typ": layers
#show: docs.doc.with("architecture", title: "Architecture", order: 5,
  description: "Axle's layers, from the model of StableHLO up to @[jit].")

#figure(layers, caption: [Axle in three tiers, each building on the ones below.])

Each layer in the table below imports only the ones below it. `Tests/Architecture.lean` checks
this.

#table(
  columns: 2,
  [*Layer*], [*What it holds*],
  [`Axle/Reify`], [Notation, the reifier, and `@[jit]`.],
  [`Axle/Program`], [Programs, the compiler and its proof, reverse-mode differentiation and its proof, and running.],
  [`Axle/Trusted/Runtime`], [Running StableHLO on XLA through PJRT, and its C bridge.],
  [`Axle/Trusted/Axioms`], [Axle's axioms.],
  [`Axle/Trusted/Print`], [Programs as StableHLO text. Core Lean only.],
  [`Axle/Trusted/Semantics`], [What StableHLO programs mean, over the real numbers.],
  [`Axle/Tensor`], [Exact values of tensors, and their views as Mathlib's types.],
  [`Axle/Trusted/StableHLO`], [A typed model of StableHLO, in which every program is well typed. Core Lean only.],
)

Only the runtime may step outside Lean's logic, to call into C, and only `Axle/Trusted/Axioms` may
declare axioms. No trusted layer depends on `Axle/Program` or `Axle/Reify`.

= The reifier

To reify is to turn something abstract into data. Lean elaborates a definition into a term built
from Mathlib's functions, and that term cannot run. The reifier (`Axle/Reify/Reify.lean`) walks it
and builds a program, an `Expr` that Axle can compile. Some constructs and what they become follow.

#table(
  columns: 2,
  [*Mathlib term*], [*Program*],
  [`X * w`, which is `Matrix.mulVec X w`], [a contraction (`FOp.contract`) of the programs for `X` and `w`],
  [`a - b` on vectors], [an entrywise subtraction of the programs for `a` and `b`],
  [`‖x‖₂²`, which is `x ⬝ᵥ x`], [a contraction of the program for `x` with itself],
  [`Real.exp x`], [an entrywise `exp`],
  [`⊞ i j => M j i`], [a transposition of the program for `M`],
  [`X`, an argument], [an input of the program],
)

Each construct has one rule, and one lemma in `Axle/Reify/Rules.lean`, proven once, which says the
rule's program computes the construct. For `X * w` the lemma says the contraction's meaning is
`Matrix.mulVec`. As it builds the program, the reifier combines these lemmas into one proof for your
function, `f.run_computes`, which Lean's kernel checks. So the reifier is not trusted, since a wrong
rule gives a proof the kernel rejects.

The reifier does not search and does not call `simp`. A construct either has its rule or is an
error at the declaration, naming the term. Your own definitions are unfolded where they are used.
Inside `⊞` and `∑`, a term depending on indices becomes a tensor over them. `M[i, j]` is `M`,
`M[j, i]` its transpose, `v j` the vector repeated along `i`, and a term without indices a number
repeated. A product or transpose of such tensors is one batched operation, with the indices as its
batch dimensions.
