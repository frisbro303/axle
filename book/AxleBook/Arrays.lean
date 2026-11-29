import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open scoped Matrix

#doc (Manual) "Vectors and matrices" =>

%%%
tag := "arrays"
%%%

Axle's functions take and return real numbers, vectors and matrices, with their sizes in their
types: `ℝ^[n]` is `Fin n → ℝ` and `ℝ^[m, n]` is `Matrix (Fin m) (Fin n) ℝ`. The sizes must be
numbers, because XLA compiles a function for fixed sizes.

# Whole arrays

Vectors and matrices add, subtract and scale as in Mathlib, and `*` multiplies matrices, or a
matrix and a vector:

```lean
@[jit] def affine (M : ℝ^[2, 2]) (x b : ℝ^[2]) :
    ℝ^[2] :=
  M * x + b
```

`‖x‖₂²` is the squared length of a vector and `⟪x, y⟫` the dot product, so a least-squares loss
is one line:

```lean
@[jit] def loss (X : ℝ^[3, 2]) (w : ℝ^[2])
    (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²
```

# Entry by entry

`⊞ i j => …` builds a matrix from its entries, and `⊞ i => …` a vector. Inside, entries of other
arrays are read with `x i` and `A[i, j]`, and arithmetic happens entry by entry:

```lean
@[jit] def sym (A : ℝ^[2, 2]) : ℝ^[2, 2] :=
  ⊞ i j => (A[i, j] + A[j, i]) / 2

@[jit] def outer (u : ℝ^[2]) (v : ℝ^[3]) :
    ℝ^[2, 3] :=
  ⊞ i j => u i * v j

@[jit] def rowSums (A : ℝ^[2, 3]) : ℝ^[2] :=
  ⊞ i => ∑ j, A[i, j]
```

Axle compiles these to whole-array operations: `sym` to a transpose and an addition, `outer` to two
broadcasts and a product, `rowSums` to one reduction. Indices may appear only as themselves,
so `A[i, j]`, `A[j, i]` and `v i` are fine, but `v (i + 1)` is not, and Axle says so.

# Computing a value once

A `let` names a value that is computed once, however often it is used:

```lean
@[jit] def residualSum (X : ℝ^[3, 2]) (w : ℝ^[2]) :
    ℝ :=
  let r := X * w
  ⟪r, r⟫ + ∑ i, r i
```

Your own definitions can be used too, and are compiled where they are used:

```lean
noncomputable def sqLen (v : ℝ^[3]) : ℝ := ⟪v, v⟫

@[jit] def twoLengths (v : ℝ^[3]) : ℝ :=
  sqLen v + sqLen ((3 : ℝ) • v)
```
