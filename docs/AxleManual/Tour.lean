import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle Arr
open scoped Matrix

#doc (Manual) "A tour of Axle" =>

%%%
tag := "tour"
%%%

This chapter follows one program from Lean to the StableHLO that XLA runs, and to a theorem about
what it computes. The program measures how far the columns of a matrix are from being orthonormal:

$$`\operatorname{defect}(X) = \sum_{i,j} \bigl((X^\top X - I)_{ij}\bigr)^2.`

It is zero when the columns of $`X` are orthonormal.

# Writing the program

An Axle program is an ordinary Lean definition, written as in JAX, and generic in how its arrays are
represented: `A [4, 3]` is a $`4 \times 3` matrix and `A []` a scalar, for any `A` with
`[ArrayOps A]`:

```lean
def defect {A} [ArrayOps A] (X : A [4, 3]) : A [] :=
  share (matmul (transpose X) X - eye 3) fun G =>
    sum (G * G)
```

As in JAX, `*` multiplies entrywise and `matmul` is the matrix product. `share v fun G => …`
computes `v` once and names it `G`. The dimensions are concrete numbers, because XLA compiles a
program for fixed shapes. The guide on writing programs lists everything you can use.

The definition has two readings. With `A := Value`, exact tensors of real numbers, it is the
mathematics. With `A := Tracer`, it records the operations it performs, and that is what XLA runs.

# Running it

`jit defect` compiles the program to StableHLO and runs it on XLA, with host tensors as inputs:

```
#eval do
  let X : Tensor [4, 3] := .fill 1
  IO.println (repr (← jit defect X))
```

For the all-ones matrix, $`X^\top X` has every entry $`4`, so $`X^\top X - I` has three diagonal
entries $`3` and six others $`4`, and the defect is $`3 \cdot 9 + 6 \cdot 16 = 123`. These numbers
are exact in `f32`, so XLA returns exactly 123. Tensors are `f32` unless you ask for `f64`, as in
`Tensor [4, 3] .f64`; the program then computes in `f64`. The first run has XLA compile the
program, and later runs reuse it.

`stablehlo defect` is the module `jit` hands to XLA:

```lean (name := defectHlo)
#eval IO.println (stablehlo defect)
```

```leanOutput defectHlo (whitespace := Lean.Elab.Tactic.GuardMsgs.WhitespaceMode.lax)
func.func @main(%arg0: tensor<4x3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<4x3xf32>) -> tensor<3x4xf32>
  %1 = stablehlo.dot_general %0, %arg0, contracting_dims = [1] x [0] : (tensor<3x4xf32>, tensor<4x3xf32>) -> tensor<3x3xf32>
  %2 = stablehlo.iota dim = 0 : tensor<3x3xi32>
  %3 = stablehlo.iota dim = 1 : tensor<3x3xi32>
  %4 = stablehlo.compare EQ, %2, %3, SIGNED : (tensor<3x3xi32>, tensor<3x3xi32>) -> tensor<3x3xi1>
  %5 = stablehlo.constant dense<0x3f800000> : tensor<3x3xf32>
  %6 = stablehlo.constant dense<0x00000000> : tensor<3x3xf32>
  %7 = stablehlo.select %4, %5, %6 : tensor<3x3xi1>, tensor<3x3xf32>
  %8 = stablehlo.subtract %1, %7 : tensor<3x3xf32>
  %9 = stablehlo.multiply %8, %8 : tensor<3x3xf32>
  %10 = stablehlo.constant dense<0x00000000> : tensor<f32>
  %11 = stablehlo.reduce(%9 init: %10) applies stablehlo.add across dimensions = [0, 1] : (tensor<3x3xf32>, tensor<f32>) -> tensor<f32>
  return %11 : tensor<f32>
}
```

`XᵀX - I` is computed once, by `%8`, and used twice.

# Proving things about it

On exact values, `defect` is a function of real matrices, and theorems about it are ordinary
Mathlib theorems. You need none to run the program, but you can prove whatever you like. `simp`
turns the program into Mathlib's own terms:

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

`Value [4, 3]` is an exact matrix, a real number at each position, and `toMatrix` reads it as a
Mathlib matrix.

# What connects the theorem to XLA

Nothing you write. `jit` runs the StableHLO that `defect` compiles to. It checks that tracing
`defect` computes `defect`, and the compiler is proven, once and for all programs, to keep what a
program computes, so what runs computes `defect` on exact values (`jit_computes`). Lean checks all
of it. So `defect_nonneg` is a theorem about what XLA computes, under the assumptions listed in
the chapter on trust: chiefly, that the printed text is the StableHLO program, and that XLA computes
each StableHLO operation.

One thing the guarantee does not cover is floating point. XLA computes in `f32` or `f64`, so each
operation's result is rounded, and the numbers it returns can differ from the exact value. Axle
guarantees that XLA computes the right function, and leaves the effect of rounding to you.

# Where to go next

The chapters of the next part explain the layers of Axle, the operations, how a program is compiled
and why that is correct, and what is trusted. The guides show how to write programs, with loops
and sharing, and prove things about them.
