import Mathlib
import Axle.Program.Program
import Axle.Program.BackwardCorrect
import Axle.Program.Vmap
import Axle.Program.Simp
import Axle.Reify.Command

/-! # Axle: Fast Verified Numerics

A numerical function is an ordinary Mathlib definition of real numbers, vectors and matrices,
marked `@[jit]`. `@[jit]` builds a program from it, with a proof, which Lean's kernel checks, that
the program computes the function; the program compiles to StableHLO, proven to compute the same,
and runs on XLA. Layers, from the foundation up:

* a typed model of StableHLO programs (`Axle/Trusted/StableHLO`), with Lean's core library only;
* positions and exact values of tensors, read as Mathlib's types (`Axle/Tensor`);
* the exact meaning of StableHLO programs (`Axle/Trusted/Semantics`);
* printing StableHLO as text (`Axle/Trusted/Print`) and running it on XLA (`Axle/Trusted/Runtime`);
* programs, their meaning, the compiler with its correctness proof, and reverse-mode
  differentiation with its proof (`Axle/Program`);
* the front end: notation, the reifier and `@[jit]` (`Axle/Reify`).

What must match StableHLO and XLA, and so is reviewed rather than proven, is exactly
`Axle/Trusted/`. Only its runtime may step outside Lean's logic.

`import Axle` imports all of Mathlib, so that proofs about functions have it at hand. Axle's own
modules import only the parts of Mathlib they use, which keeps building them fast. -/
