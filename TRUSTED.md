# What Axle trusts

**Trusted = `Axle/Trusted/` + `c/` + XLA.** Everything else is checked by Lean, and the build checks
this boundary (`Tests/Trust.lean`, no PJRT plugin needed): no file outside `Axle/Trusted/` contains
`axiom`, `sorry`, `opaque`, `unsafe`, `@[extern]`, `implemented_by` or `native_decide`.

| # | What is assumed | Where |
|---|---|---|
| 1 | **Each operation's StableHLO.** `emitOp` prints StableHLO that computes the operation's meaning (`Op.meaning`), in `Float32` arithmetic: one StableHLO op, or for `identity`, `scale` and `sum` a short sequence. Rational literals are rounded to the nearest `Float32`. | `Axle/Trusted/EmitOp.lean` |
| 2 | **Programs as StableHLO modules.** A program prints as its steps in order, as `Term.meaning` composes them. A loop prints as one `stablehlo.while`, and step `k` reads entry `k` of the loop's arrays. Loop counters are `i32` (exact below `2³¹`). | `Axle/Trusted/EmitProgram.lean` |
| 3 | **Host tensors and the FFI.** Tensors are row-major little-endian `Float32` bytes, and the two `@[extern]` functions read an entry and run a module. | `Axle/Trusted/PJRT.lean` |
| 4 | **The PJRT C bridge** passes buffers to and from the plugin unchanged. | `c/axle_pjrt.c` |
| 5 | **The PJRT plugin and XLA** implement StableHLO's semantics in `f32`, and the plugin implements the PJRT C API of the XLA commit pinned in `lakefile.lean` (`xlaCommit`). By default the plugin is XLA's CPU plugin as prebuilt by zml/pjrt-artifacts; the build fetches it and the header and checks both by SHA-256. | external |

`Tests/Ops.lean` shows the exact StableHLO printed for every operation, for a program and for a
loop, so assumptions 1 and 2 can be reviewed against the StableHLO specification. The build fails
if that text changes.

Floating point is not analysed. Theorems are about the exact meaning, over `ℝ`, and XLA computes it
in `Float32`, so results differ from it by the rounding of each operation. Assumption 1 also fails
where `Float32` has no counterpart of the exact meaning: division by zero and square roots of
negative numbers (where Lean's meaning is `0` and XLA returns infinity or NaN), and overflow. A
theorem about the meaning says nothing about XLA's results at such inputs.

Not trusted: everything outside `Axle/Trusted/`, including every program and its meaning. The
planned reader `axle%` (see `DESIGN.md`) will not be trusted either: it generates a proof, checked
by Lean, that each program it builds means the definition it was read from. Once it exists, a
second trust check returns: those proofs depend only on Lean's standard axioms (`propext`,
`Classical.choice` and `Quot.sound`).
