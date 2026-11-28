import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open scoped Matrix

#doc (Manual) "A tour of Axle" =>

%%%
tag := "tour"
%%%

This chapter follows one definition from Mathlib to the program XLA runs. The definition measures
how far the columns of a matrix are from being orthonormal:

$$`\operatorname{defect}(X) = \sum_{i,j} \bigl((X^\top X - I)_{ij}\bigr)^2.`

It is zero when the columns of $`X` are orthonormal.

# Writing the definition

An Axle program is an ordinary Mathlib definition, over `ℝ`, vectors `Fin n → ℝ` and matrices
`Matrix (Fin m) (Fin n) ℝ`:

```lean
def defect (X : Matrix (Fin 4) (Fin 3) ℝ) : ℝ :=
  ∑ i, ∑ j, ((Xᵀ * X - 1 : Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2
```

Nothing here is specific to Axle. The dimensions are concrete numbers, because XLA compiles a
program for fixed shapes. The type ascription on `Xᵀ * X - 1` tells Lean which `1` is meant before
the matrix is applied to `i j`. The guide on writing definitions lists the Mathlib operations Axle
can compile.

# Proving things about it

Because the program is a Mathlib definition, theorems about it are ordinary Mathlib theorems. You
do not need any to run the program, but you can prove whatever you like:

```lean
theorem defect_nonneg (X : Matrix (Fin 4) (Fin 3) ℝ) : 0 ≤ defect X := by
  unfold defect; positivity

theorem defect_eq_zero (X : Matrix (Fin 4) (Fin 3) ℝ) (h : Xᵀ * X = 1) :
    defect X = 0 := by
  simp [defect, h]
```

# Compiling and running it

`axle%` compiles the definition to a StableHLO program, and `run` runs it on XLA, with host tensors
of `Float32`s as inputs. This is not yet implemented:

```
def defectXLA := axle% defect

#eval do
  let X : Tensor [4, 3] := .fill 1
  defectXLA.run X
```

For the all-ones matrix, $`X^\top X` has every entry $`4`, so $`X^\top X - I` has three diagonal
entries $`3` and six others $`4`, and the defect is $`3 \cdot 9 + 6 \cdot 16 = 123`. These numbers
are exact in `Float32`, so XLA returns exactly 123. The first run has XLA compile the program for
your hardware, and later runs reuse it.

# What connects the theorem to XLA

When `axle%` compiles `defect`, it builds a program from the operations XLA runs and proves, for
that program, that it computes `defect` on every input. Lean checks this proof at compile time. If
the program were wrong, compilation would fail. The program is then printed as StableHLO.

So `defect_nonneg` is a theorem about what XLA computes, under the assumptions listed in the
chapter on trust: chiefly, that each operation prints as StableHLO that computes it.

One thing the guarantee does not cover is floating point. XLA computes in `Float32`, so each
operation's result is rounded, and the numbers it returns can differ from the exact value of
`defect`. In particular, `defect_eq_zero` says the exact value is zero, while XLA may return a tiny
nonzero number. Axle guarantees that XLA computes the right function, and leaves the effect of
rounding to you.

# Where to go next

The chapters of the next part explain how a definition becomes a program, why the program computes
the definition, and what is trusted. The guides show which definitions Axle can compile, how to
write loops, and how to add an operation.
