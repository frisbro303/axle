# What Axle trusts

Everything else is proven in Lean; the main theorems use only Lean's standard axioms (`propext`,
`Classical.choice` — through Mathlib's real numbers — and `Quot.sound`).

1. **The StableHLO of each operation** — `emitOp` in `Axle/Backend/StableHLO.lean`: each operation
   prints StableHLO that computes its meaning with the rounding its rounding rule allows
   (`Axle/Operation/Table.lean`). For XLA's factorizations (QR, Cholesky, triangular solves,
   eigendecomposition) nothing about their floats is assumed: their results are checked by
   certificates. Also trusted there: a loop prints as one `stablehlo.while`, and run-time offsets
   are computed in `i32` (exact below `2³¹`).
2. **The `Float32` rounding model** — `FloatSemantics` in `Axle/Float/Model.lean`: `+`, `×`, `/`
   and `√` are the exact operation rounded with relative error at most `u = 2⁻²⁴`; negation, `0`,
   `1` and sign tests are exact; a rational literal converts within `2u`. As in any standard
   rounding analysis this presumes no overflow, underflow or NaN, and correctly rounded hardware
   (GPUs need not round division and square root correctly).
3. **The PJRT C bridge** — `c/axle_pjrt.c`: passes buffers to and from the plugin unchanged.
4. **Host arithmetic of certificates** — `certifyRun` (`Axle/LinearAlgebra/Certified.lean`) takes
   the maximum of `|check| + κ·majorant` in `Float` with a `10⁻⁶` relative margin; `check_certify`
   bounds every entry, the reduction to one number is not proven.
5. **The PJRT plugin and XLA**, which must implement StableHLO's semantics in `f32`.

Not trusted: tracing and compiling programs (`compileFn_meaning`), gradients (`grad_correct`), the
error bounds and certificates (`Term.error`, `check_certify`), and every algorithm written as a
program.
