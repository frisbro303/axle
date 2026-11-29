import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle Arr
open scoped Matrix

#doc (Manual) "Writing programs and proving what they compute" =>

%%%
tag := "proving"
%%%

This guide describes what a program can use, how to write loops and share values, and how to prove
what a program computes. Proving is optional: a program runs without any theorem.

# What a program can use

A program is a Lean definition generic in `{A} [ArrayOps A]`, whose arguments and result are tensors
`A s`: `A [m, n]` for a matrix, `A [n]` for a vector, `A []` for a scalar. Dimensions are concrete
numbers. In its body it can use:

:::table +header
*
  * Axle
  * Meaning
*
  * `a + b`, `a - b`, `-a`, `a * b`, `a / b`
  * entrywise arithmetic (as in JAX, `*` is entrywise)
*
  * numerals such as `2` and `0.5`, `const s c`
  * every entry the same rational
*
  * `c • a`, for a scalar `c`
  * a scalar times a tensor
*
  * `matmul a b`, `mulVec a v`, `dot v w`, `transpose a`
  * matrix product, matrix–vector product, dot product, transpose
*
  * `sum a`, `sumLast s t a`
  * the sum of all entries, or over trailing dimensions
*
  * `sqrt a`, `exp a`, `abs a`, `sign a`
  * entrywise functions
*
  * `eye n`, `broadcast p a`, `reshape t a`
  * the identity matrix, copies along new dimensions, another shape
*
  * `share v fun y => …`
  * `v` computed once, named `y`
*
  * `loop n init fun i x => …`, `a[i]`
  * JAX's `fori_loop`, and entry `i` of an array at the counter
*
  * a call to another function of yours
  * that function, inlined
:::

# Loops and sharing

`loop n init fun i x => step` starts from `init` and computes `step` for `i = 0, …, n - 1`, where
`x` is the current state. Inside, `a[i]` is entry `i` of an array, such as a row of a matrix. The
loop compiles to one `stablehlo.while`, not `n` copies of the step:

```lean
def rowSum {A} [ArrayOps A] (X : A [3, 2]) : A [2] :=
  loop 3 0 fun i x => x + X[i]

def euler {A} [ArrayOps A] (M : A [2, 2]) (x₀ : A [2]) :
    A [2] :=
  loop 1000 x₀ fun _ x =>
    x + (0.01 : A []) • mulVec M x
```

A Lean `let` does not share a value: the traced program contains it once per use, and XLA computes
it each time. `share v fun y => body` computes `v` once.

# Running programs

`jit f` compiles `f` once; keep it and call it many times. A program's result stays with XLA and is
read in place, so passing it to the next program copies nothing, as with JAX's arrays:

```
let step := jit eulerStep
let x₁ ← step M x₀
let x₂ ← step M x₁
```

# Proving what a program computes

On exact values (`A := Value`), a program is the function it computes, and theorems about it are
ordinary Mathlib theorems. `simp`, with the definition of the program, turns it into Mathlib's
terms: entrywise arithmetic becomes arithmetic of functions, `matmul` becomes Mathlib's matrix
product, and so on. Then the proof continues with Mathlib:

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

Such a theorem applies to what XLA runs with nothing more to prove: the compiler is proven to
compute each program on exact values (see the chapter on how a program is compiled).

# What a proof says about XLA's results

A theorem about a program on exact values is about real numbers. XLA computes it in `f32` or
`f64`, so the numbers it returns differ from the exact ones by the rounding of each operation, which
Axle does not analyse (see the chapter on trust).
