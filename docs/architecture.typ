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
