import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open scoped Matrix

#doc (Manual) "A first function" =>

%%%
tag := "first-function"
%%%

This chapter writes one function, runs it, and proves something about it. The function measures
how far the columns of a $`4 \times 3` matrix are from orthonormal:
$`\sum_{i,j} ((X^\top X - I)_{ij})^2`.

# Writing it

A numerical function is an ordinary Lean definition of real numbers, vectors and matrices, marked
`@[jit]`. `ℝ^[4, 3]` is Mathlib's `Matrix (Fin 4) (Fin 3) ℝ`, and `X[i, j]` its entry:

```lean
@[jit] def defect (X : ℝ^[4, 3]) : ℝ :=
  ∑ i, ∑ j, (Xᵀ * X - 1)[i, j] ^ 2
```

Everything here is Mathlib: `Xᵀ` is the transpose, `*` the matrix product, `1` the identity
matrix, and `∑` a finite sum. `@[jit]` also compiles the function for XLA, the compiler behind
JAX, and proves that what it compiled is `defect`.

# Running it

`defect.run` runs the compiled function on XLA. It takes tensors, arrays of floats in memory, and
returns one:

```
#eval do
  let X : Tensor [4, 3] := .fill 1
  IO.println (repr (← defect.run X))
```

This prints `[123.000000]`. Tensors hold `f32` numbers unless you ask for `f64`, with
`Tensor [4, 3] .f64`. `defect.stablehlo` is the program XLA receives.

# Proving something about it

`defect` is a Mathlib function, so theorems about it are Mathlib theorems. For example, it is
never negative:

```lean
theorem defect_nonneg (X : ℝ^[4, 3]) :
    0 ≤ defect X :=
  Finset.sum_nonneg fun _ _ =>
    Finset.sum_nonneg fun _ _ => sq_nonneg _
```

This is a theorem about what XLA computes, up to floating-point rounding. When `@[jit]` declared
`defect`, it also declared `defect.run_computes`, which says that the program `defect.run` runs
computes `defect`, and Lean's kernel checked it. You never use that theorem directly; it is the
reason theorems about `defect` are about `defect.run`.
