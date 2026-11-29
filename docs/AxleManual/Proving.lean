import VersoManual
import Axle
import AxleManual.Programs

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle Arr
open scoped Matrix

#doc (Manual) "Proving what a program computes" =>

%%%
tag := "proving"
number := false
%%%

On exact values (`A := Value`), a program is the function it computes, and theorems about it are
ordinary Mathlib theorems. A `Value s` is a real number at each position of a tensor of shape `s`;
`toMatrix`, `toVec` and `toReal` read it as a Mathlib matrix, vector or number.

`simp`, with the definition of the program, turns it into Mathlib's terms: entrywise arithmetic
becomes arithmetic of functions, `matmul` becomes Mathlib's matrix product, and so on. Then the
proof continues with Mathlib:

```lean
def gram {A} [ArrayOps A] (X : A [4, 3]) : A [3, 3] :=
  matmul (transpose X) X

theorem gram_formula (X : Value [4, 3]) :
    (gram X).toMatrix = X.toMatrixᵀ * X.toMatrix := by
  simp [gram]

theorem gram_symm (X : Value [4, 3]) :
    (gram X).toMatrixᵀ = (gram X).toMatrix := by
  rw [gram_formula, Matrix.transpose_mul,
    Matrix.transpose_transpose]
```

A loop is a `Fin.foldl`, and Mathlib's lemmas about `Fin.foldl`, such as `Fin.foldl_succ_last`,
apply:

```lean
theorem rowSum_formula (X : Value [3, 2]) :
    (rowSum X).toVec =
      X.toMatrix 0 + X.toMatrix 1 + X.toMatrix 2 := by
  simp [rowSum, Fin.foldl_succ_last]
```

Such a theorem applies to what XLA runs, with nothing more to prove: the compiler is proven to keep
what each program computes.

# What a theorem says about XLA's results

A theorem about a program on exact values is about real numbers. XLA computes it in `f32` or
`f64`, so the numbers it returns differ from the exact ones by the rounding of each operation, which
Axle does not analyse. The guide on floats lists where that matters.
