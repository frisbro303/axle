#import "@local/tdg:0.1.0": *
#import "diagrams/layers.typ": layers
#show: docs.doc.with("architecture", title: "Architecture", order: 8,
  description: "Axle's layers, from the model of StableHLO up to @[jit].")

Axle is one Lean library, organised in layers that follow how a function reaches XLA. Each layer
builds only on the ones below it, and everything that must match the world outside Lean, and so is
reviewed rather than proven, sits in one directory, `Axle/Trusted/`. The diagram shows each layer
above the ones it imports; the table lists them from the bottom up.

#figure(layers, caption: [Axle's layers, each above the layers it imports.])

#table(
  columns: 2,
  [*Layer*], [*What it holds*],
  [`Axle/Trusted/StableHLO`], [A typed model of StableHLO: shapes, tensor types, operations and programs. Every program the model can express is well-typed StableHLO. It needs only Lean's core library.],
  [`Axle/Tensor`], [Positions and exact values of tensors: a real number at each position.],
  [`Axle/Trusted/Semantics`], [The exact meaning of every StableHLO program, over the real numbers.],
  [`Axle/Trusted/Print`], [Printing a program as StableHLO text. Core Lean only.],
  [`Axle/Trusted/Runtime`], [Running StableHLO on XLA through PJRT, with its C bridge.],
  [`Axle/Program`], [Programs (`Program`) and their expressions (`Expr`), their meaning, the compiler with its correctness proof, reverse-mode differentiation with its proof, and running on XLA.],
  [`Axle/Reify`], [The front end: notation, the reifier that turns Mathlib functions into programs with proofs, and `@[jit]`.],
)

The four trusted layers are trusted in different ways. The model, its meaning and the printer are
ordinary Lean definitions: Lean checks them, and they may not use `sorry`, axioms or any other
escape. What cannot be checked in Lean is that they match StableHLO, so they are reviewed against
its specification. Only the runtime, which calls into C, may step outside Lean's logic. No trusted
layer depends on `Axle/Program` or `Axle/Reify`, so nothing trusted depends on the compiler, the
reifier, or user code.

The build checks the layers: `lake build Tests.Architecture` fails if a module imports a layer it
may not, or if the model or the printer imports anything beyond Lean's core library. The allowed
imports are the table `layers` in `Tests/Architecture.lean`.
