import Axle.Trace.Jit

/-! # Axle: verified JAX in Lean

Write numerical programs as Lean functions of traced arrays, as in JAX, run them on XLA with `jit`,
and prove what they compute with Mathlib. Layers, from the foundation up:

* a typed model of StableHLO programs (`Axle/Trusted/StableHLO`), with Lean's core library only;
* positions and exact values of tensors, with bridges to Mathlib (`Axle/Tensor`);
* the exact meaning of StableHLO programs (`Axle/Trusted/Semantics`);
* traced programs, their meaning, and the compiler to StableHLO with its correctness proof
  (`Axle/Trace`);
* printing StableHLO and running it on XLA (`Axle/Trusted`).

What is assumed rather than proven is exactly `Axle/Trusted/`, which includes the C bridge to
PJRT. -/
