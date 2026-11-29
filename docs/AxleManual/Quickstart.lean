import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle Arr
open scoped Matrix

#doc (Manual) "Quickstart" =>

%%%
tag := "quickstart"
number := false
%%%

This page writes one program, runs it, and proves what it computes. The program measures how far
the columns of a matrix are from orthonormal: $`\sum_{i,j} ((X^\top X - I)_{ij})^2`.

# Write it

A program is a Lean definition, generic in how its tensors are represented. `A [4, 3]` is a
$`4 \times 3` matrix and `A []` a number:

```lean
def defect {A} [ArrayOps A] (X : A [4, 3]) : A [] :=
  share (matmul (transpose X) X - eye 3) fun G =>
    sum (G * G)
```

As in JAX, `*` is entrywise and `matmul` is the matrix product. `share v fun G => …` computes `v`
once.

# Run it

`jit` compiles the program for XLA and runs it on tensors:

```
#eval do
  let X : Tensor [4, 3] := .fill 1
  IO.println (repr (← jit defect X))
```

This prints `[123.000000]`. Tensors are `f32` unless they are `Tensor s .f64`. To see the StableHLO
that XLA receives, evaluate `IO.println (stablehlo defect)`.

# Prove what it computes

On exact real numbers (`Value`), `defect` is a function of matrices, and `simp` turns it into
Mathlib's terms:

```lean
theorem defect_formula (X : Value [4, 3]) :
    (defect X).toReal = ∑ i, ∑ j,
      ((X.toMatrixᵀ * X.toMatrix - 1 :
        Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2 := by
  simp [defect, Index.sum_matrix, sq]

theorem defect_nonneg (X : Value [4, 3]) :
    0 ≤ (defect X).toReal := by
  rw [defect_formula]; positivity
```

These theorems are about what XLA runs, up to floating-point rounding: Axle's compiler is proven
to keep what a program computes. Nothing more is needed from you. The concept pages explain why.

# Next

The guides cover writing programs, proving what they compute, and floating point.
