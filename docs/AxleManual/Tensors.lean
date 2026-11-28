import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Tensors and operations" =>

%%%
tag := "tensors"
%%%

The programs `axle%` builds compute with tensors, using a fixed set of operations. This chapter
describes both. It first says what a tensor is, exactly, and how it relates to Mathlib's numbers,
vectors and matrices, and then describes the operations and what each one means. You do not use
either directly: your definitions use Mathlib's types and operations, and `axle%` translates them.

# Shapes, positions and values

A tensor has a *shape*, the list of its dimensions: `[4, 3]` for a matrix with four rows and three
columns, `[3]` for a vector, `[]` for a single number. A *position* in a tensor of shape
$`[d_0, \dots, d_{r-1}]` is a tuple $`(i_0, \dots, i_{r-1})` with each $`i_k < d_k`. In Lean it
is `Index s`, a nested pair ending in `()`.

The exact value of a tensor is a real number at every position:

$$`\mathrm{Value}\ s \,=\, \mathrm{Index}\ s \to \mathbb{R}.`

A program's {deftech}_meaning_ is a function from the values of its inputs to the values of its
results.

For the common ranks there are bridges to Mathlib's own types: `Value.toMatrix` turns a rank-two
value into a Mathlib `Matrix`, `toVec` a rank-one value into a vector `Fin n → ℝ`, and `toReal` a
rank-zero value into a real number, each with an inverse (`ofMatrix`, `ofVec`, `ofReal`). For
example, the entry in row 1, column 2:

```lean
example (X : Value [4, 3]) : X.toMatrix 1 2 = X (1, 2, ()) := rfl
```

Shapes are StableHLO's (`Shape`, from Axle's model of StableHLO). In memory, and in the StableHLO
Axle prints, tensors are laid out in row-major order: position
$`(i_0, i_1, \dots)` is entry $`i_0 (d_1 d_2 \cdots) + i_1 (d_2 \cdots) + \cdots`. This is
`Index.equivFin`, and the host type `Tensor s` stores exactly these bytes.

A sum over all the positions of a tensor is a sum over `Index s`. `Index.sum_vector` and
`Index.sum_matrix` turn it into $`\sum_j` and $`\sum_i \sum_j`.

# The operations

Every program is built from ten {deftech}_operations_, each of which lowers to one StableHLO
operation or a few, given in the table. Each has its input
and result shapes in its type: `Op [[m, k], [k, n]] [[m, n]]` multiplies an $`m \times k` matrix
by a $`k \times n` one. Each meaning is stated with Mathlib's own operations.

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
  * `identity n`
  * the identity matrix `1`
  * `iota`, `compare`, `select`
*
  * `unary f s`
  * `f` at each position: `neg`, `abs`, `sqrt`, `exp`
  * `negate`, `abs`, `sqrt`, `exponential`
*
  * `binary f s`
  * `f` at each position: `add`, `sub`, `mul`, `div`
  * `add`, `subtract`, `multiply`, `divide`
*
  * `scale s`
  * a scalar times a tensor, `c • x`
  * `broadcast_in_dim`, `multiply`
*
  * `matmul m k n`
  * the matrix product `A * B`
  * `dot_general`
*
  * `mulVec m n`
  * the matrix–vector product `A *ᵥ v`
  * `dot_general`
*
  * `dot n`
  * the dot product `v ⬝ᵥ w`
  * `dot_general`
*
  * `transpose m n`
  * the transpose `Aᵀ`
  * `transpose`
*
  * `sum n`
  * the sum of a vector's entries, `∑ i, v i`
  * `reduce` with `add`
:::

Each meaning, read through the bridges, is the Mathlib operation on the inputs, by definition. For
example:

```lean
open scoped Matrix in
example (A : Value [2, 3]) (v : Value [3]) :
    (Op.meaning (.mulVec 2 3) (A, v, ())).1.toVec = A.toMatrix *ᵥ v.toVec := rfl
```

These facts are `simp` lemmas, such as `Op.meaning_mulVec` and `Op.meaning_add_mat`. The proofs
`axle%` generates use them to turn each operation back into the Mathlib operation it was read from.
