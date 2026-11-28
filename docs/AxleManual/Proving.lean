import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open scoped Matrix

#doc (Manual) "Writing definitions Axle can compile" =>

%%%
tag := "proving"
%%%

This guide describes which Mathlib definitions `axle%` can compile, how to write loops, and how to
prove things about what you wrote. Proving is optional: a definition runs without any theorem.

# What Axle reads

`axle%` reads a definition whose arguments and result are real numbers `ℝ`, vectors `Fin n → ℝ` and
matrices `Matrix (Fin m) (Fin n) ℝ`, with concrete dimensions. In its body it recognises these
operations:

:::table +header
*
  * Mathlib
  * Compiles to
*
  * `+`, `-`, unary `-`
  * entrywise addition, subtraction, negation
*
  * `c • v`, for a numeral or a scalar expression `c`
  * a scalar times a tensor
*
  * `A * B`, `A *ᵥ v`, `Aᵀ`, `v ⬝ᵥ w`, `∑ i, v i`
  * matrix product, matrix–vector product, transpose, dot product, sum
*
  * `Real.sqrt`, `Real.exp`, `abs`, on scalars
  * entrywise functions
*
  * `1 : Matrix (Fin n) (Fin n) ℝ`
  * the identity matrix
*
  * `let x := e; b`
  * one step, whose result is used twice
*
  * a call to another definition of yours
  * that definition, inlined
*
  * `Fin.foldl n (fun x k => step … (ts k) … x) x₀`
  * a loop over the arrays `ts`
:::

Anything else is a compile-time error that names the construct. More operations, and entrywise
functions on vectors such as `fun i => Real.exp (v i)`, will follow.

# Loops

A loop is `Fin.foldl`. Step `k` may read entry `k` of arrays passed in, such as time points, as
with JAX's `lax.scan`, and the loop compiles to one `stablehlo.while`, not `n` copies of the step:

```
def eulerStep (A : Matrix (Fin 2) (Fin 2) ℝ) (h : ℝ) (x : Fin 2 → ℝ) : Fin 2 → ℝ :=
  x + h • (A *ᵥ x)

def euler (A : Matrix (Fin 2) (Fin 2) ℝ) (x₀ : Fin 2 → ℝ) : Fin 2 → ℝ :=
  Fin.foldl 1000 (fun x _ => eulerStep A (1/100) x) x₀
```

# Proving things about your definitions

Theorems about your definitions are ordinary Mathlib theorems, and Mathlib's lemmas apply to them
directly. For loops, `Fin.foldl_succ_last` peels off the last step, so a statement for any number
of steps is proved by induction. For example, a loop that adds the rows of a matrix to a vector
computes the vector plus their sum:

```lean
theorem foldl_add {n : ℕ} (V : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) :
    Fin.foldl n (fun s k => s + V k) x = x + ∑ k, V k := by
  induction n generalizing x with
  | zero => simp
  | succ n ih =>
    rw [Fin.foldl_succ_last, ih, Fin.sum_univ_castSucc, add_assoc]
```

Such a theorem applies to the compiled program because `axle%` proves, for each definition it
compiles, that the program computes the definition (see the chapter on how a definition is
compiled).

# What a proof says about XLA's results

A theorem about your definition is about exact real numbers. XLA computes the definition in
`Float32`, so the numbers it returns differ from the exact ones by the rounding of each operation,
which Axle does not analyse (see the chapter on trust).
