import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Tensors and operations" =>

%%%
tag := "tensors"
number := false
%%%

Programs compute with tensors, using a fixed set of operations. This page describes both. It
first says what a tensor is, exactly, and how it relates to Mathlib's numbers, vectors and
matrices, and then describes the operations and what each one means.

# Shapes, positions and values

A tensor has a *shape*, the list of its dimensions: `[4, 3]` for a matrix with four rows and three
columns, `[3]` for a vector, `[]` for a single number. A *position* in a tensor of shape
$`[d_0, \dots, d_{r-1}]` is a tuple $`(i_0, \dots, i_{r-1})` with each $`i_k < d_k`. In Lean it
is `Index s`, a nested pair ending in `()`.

The exact value of a tensor is a real number at every position:

$$`\mathrm{Value}\ s \,=\, \mathrm{Index}\ s \to \mathbb{R}.`

A program's {deftech}_meaning_ is a function from the values of its inputs to the value of its
result.

For the common ranks there are bridges to Mathlib's own types: `Value.toMatrix` turns a rank-two
value into a Mathlib `Matrix`, `toVec` a rank-one value into a vector `Fin n → ℝ`, and `toReal` a
rank-zero value into a real number, each with an inverse (`ofMatrix`, `ofVec`, `ofReal`). For
example, the entry in row 1, column 2:

```lean
example (X : Value [4, 3]) :
    X.toMatrix 1 2 = X (1, 2, ()) := rfl
```

Shapes are StableHLO's (`Shape`, from Axle's model of StableHLO). In memory, and in StableHLO,
tensors are laid out in row-major order: position $`(i_0, i_1, \dots)` is entry
$`i_0 (d_1 d_2 \cdots) + i_1 (d_2 \cdots) + \cdots`. This is `Index.equivFin`, and the host type
`Tensor s` stores exactly these bytes, as `f32` or `f64`.

A sum over all the positions of a tensor is a sum over `Index s`. `Index.sum_vector` and
`Index.sum_matrix` turn it into $`\sum_j` and $`\sum_i \sum_j`.

# The operations

Traced programs are built from nine {deftech}_operations_ (`FOp`). Each has its input and result
shapes in its type, a meaning stated with Mathlib's operations, and compiles to one StableHLO
operation or a few, with a proof that these compute the meaning.

:::table +header
*
  * Operation
  * Exact meaning
  * StableHLO
*
  * `const s c`
  * every entry the rational `c`
  * `constant`
*
  * `eye n`
  * the identity matrix `1`
  * `iota`, `compare`, `select`
*
  * `unary f s`
  * `f` at each position: `negate`, `abs`, `sqrt`, `exponential`, `sign`
  * the same
*
  * `binary f s`
  * `f` at each position: `add`, `subtract`, `multiply`, `divide`
  * the same
*
  * `broadcast s t`
  * a tensor repeated over new leading dimensions
  * `broadcast_in_dim`
*
  * `contract m k n`
  * a sum over shared dimensions: matrix products, matrix–vector products, dot products
  * `dot_general`
*
  * `transpose s t`
  * leading and trailing dimensions swapped
  * `transpose`
*
  * `sum s t`
  * a sum over trailing dimensions
  * `constant`, `reduce` with `add`
*
  * `reshape s t`
  * the same entries in another shape
  * `reshape`
:::

Besides operations, a traced program can read entry `i` of an array at a loop counter, which
compiles to `dynamic_slice` and `reshape`, compute a value once and share it, and loop, which
compiles to one `stablehlo.while`.

Programs are written against `ArrayOps`, whose operations mirror these: `+`, `-`, `*`, `/` are
`binary`, `matmul`, `mulVec` and `dot` are `contract`, `c • a` is `broadcast` and `multiply`. On
exact values (`Value`) each has the meaning of the corresponding operation, and read through the
bridges, these are Mathlib's operations. These facts are `simp` lemmas, such as `toVec_mulVec`:

```lean
open scoped Matrix in
example (M : Value [2, 3]) (v : Value [3]) :
    (Arr.mulVec M v).toVec = M.toMatrix *ᵥ v.toVec := by
  simp
```
