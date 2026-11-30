#import "@local/tdg:0.1.0": *
#show: docs.doc.with("trust", title: "Trust", order: 7,
  description: "Exactly what Axle assumes, and how the build checks that nothing else is assumed.")

A theorem about a function `f` says something about XLA's results through checked proofs and
through assumptions about the world outside Lean: that Axle's model of StableHLO means what
StableHLO means, that the printed text is the program, and that XLA computes it. This page lists
the assumptions, says what is deliberately left out, and explains how the build makes sure nothing
else is assumed.

= What is assumed

Axle's _trusted base_ is exactly the directory `Axle/Trusted/` and XLA itself. Everything else,
including the reifier and the compiler, is checked by Lean. Each trusted file begins by stating
what it assumes.

#table(
  columns: 2,
  [*What is assumed*], [*Where*],
  [Each operation of the typed model is the StableHLO operation its docstring names, with the operands, attributes and types it describes.], [`Axle/Trusted/StableHLO/`],
  [Each operation's meaning (`Op.meaning`) is what the StableHLO specification says it computes, over the real numbers, and a loop of n steps is n steps of its body.], [`Axle/Trusted/Semantics/`],
  [A program prints as text XLA reads as that program: each operation as the operation the model names, in order. A loop prints as one `stablehlo.while` whose `i32` counter runs 0, …, n − 1, exact below 2³¹. A float literal prints as the nearest float of its type.], [`Axle/Trusted/Print.lean`],
  [Tensors are row-major little-endian `f32` or `f64` values. The C bridge hands them to the plugin and reads results back without changing them, and frees each buffer exactly once.], [`Axle/Trusted/Runtime/`],
  [The PJRT plugin and XLA compute each StableHLO operation as the specification says, in floating point, and the plugin implements the PJRT C API of the XLA commit pinned in `lakefile.lean`. The default plugin is XLA's CPU plugin, built from that commit by Axle's Plugins workflow and published with a build-provenance attestation; the build checks it by SHA-256.], [external],
)

The model, its meaning and the printer are ordinary Lean definitions, checked by Lean like the rest
of Axle: what is assumed is only that they match StableHLO. Only the runtime may step outside
Lean's logic, to call into C.

Not assumed: that a function compiles to the right StableHLO (`f.run_computes` and
`Expr.compile_spec` prove it), and that the StableHLO is well typed (the typed model makes it hold
by construction). `Tests/Ops.lean` shows the exact text printed for every operation, so the
printer can be reviewed against the StableHLO specification, and the build fails if it changes.

= What is not covered

Axle does not analyse floating point. Theorems are about real numbers, and XLA computes in `f32` or
`f64`, rounding the result of each operation. For most functions the results are close; for some,
such as solving a nearly singular system, they are not, and nothing in Axle will tell you. The last
assumption also fails where floats have no counterpart of the exact value: division by zero, square
roots of negative numbers, and overflow. #link("/sharp-bits/")[Floats and other sharp bits] explains
these.

= The build checks the boundary

`lake build Tests.Trust` fails if any declaration outside `Axle/Trusted/Runtime/` depends on an
axiom other than Lean's standard ones (`propext`, `Classical.choice` and `Quot.sound`), or is
itself an `axiom`, `opaque`, `unsafe`, `@[extern]` or `@[implemented_by]`. A `sorry` or a
`native_decide` anywhere shows up as an axiom. The test also checks that it catches each of them.
`lake build Tests.Meaning` checks in the same way that the compiler's correctness theorem, the
backward pass's, and the theorem `@[jit]` declares for a function depend only on the standard
axioms. Finally, CI replays every module of Axle through Lean's kernel with `leanchecker`.

Other checks keep the guarantee from being weakened by accident, by a person or by a coding agent:
the statements of these theorems are pinned, the source is scanned for anything that skips Lean's
checks, the trusted base states what it assumes and has a budget, every operation it can print is
reviewed in a golden test, and every change to it is declared.
#link("/invariants/")[Invariants and AI-assisted work]
lists them all, with what checks each.
