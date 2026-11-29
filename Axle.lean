import Axle.Trace.Jit
import Axle.Trace.GradCorrect
import Axle.Reify.Command

/-! # Axle: Fast Verified Numerics

Numerical programs are ordinary Lean definitions, generic in `ArrayOps`. On exact values (`Value`)
a program is the mathematics it computes, about which you prove things with Mathlib; `jit` runs
the same definition on XLA, and `jit_computes` proves that what runs computes it. Layers, from the
foundation up:

* a typed model of StableHLO programs (`Axle/Trusted/StableHLO`), with Lean's core library only;
* positions and exact values of tensors, with bridges to Mathlib (`Axle/Tensor`);
* the exact meaning of StableHLO programs (`Axle/Trusted/Semantics`);
* printing StableHLO as text (`Axle/Trusted/Print`) and running it on XLA (`Axle/Trusted/Runtime`);
* programs, their tracing, the compiler with its correctness proof, and `jit` (`Axle/Trace`).

What must match StableHLO and XLA, and so is reviewed rather than proven, is exactly
`Axle/Trusted/`. Only its runtime may step outside Lean's logic. -/
