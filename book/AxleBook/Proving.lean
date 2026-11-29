import VersoManual
import Axle
import AxleBook.Arrays

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open scoped Matrix

#doc (Manual) "Proving what a function computes" =>

%%%
tag := "proving"
%%%

A function declared with `@[jit]` is the Mathlib function you wrote, so you prove things about it
the way you prove things about any Mathlib function, and the theorems hold for what XLA runs.
Unfold the definition, and continue with Mathlib's lemmas.

The loss from the last chapter is never negative:

```lean
theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2])
    (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ =>
    mul_self_nonneg _
```

`normSq_eq` says that `‖x‖₂²` is `x ⬝ᵥ x`, and `dotProduct` is Mathlib's definition of `⬝ᵥ`.

The symmetrized matrix is symmetric:

```lean
theorem sym_symm (A : ℝ^[2, 2]) :
    (sym A)ᵀ = sym A := by
  ext i j
  simp [sym, add_comm]
```

# What a theorem says about XLA's results

A theorem is about real numbers. XLA computes in `f32` or `f64`, so its results differ from the
real ones by the rounding of each operation. For most functions the difference is small, but Axle
does not analyse it: a function that divides by a number close to zero, or that cancels large
numbers, can be far from its exact value. The documentation's page on floats and other sharp bits
lists where this matters.
