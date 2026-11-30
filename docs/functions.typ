#import "@local/tdg:0.1.0": *
#show: docs.doc.with("functions", title: "Writing functions", order: 4,
  description: "Everything @[jit] compiles, and what it declares.")

`@[jit] def f … := …` declares `f`, an ordinary Mathlib function, and compiles it for XLA. Its
arguments and result are real numbers, vectors and matrices with concrete sizes, because XLA
compiles a function for fixed sizes. Along with `f`, `@[jit]` declares:

#table(
  columns: 2,
  [*Declaration*], [*What it is*],
  [`f.run`], [`f` on XLA: takes `Tensor`s and returns one, in `IO`],
  [`f.stablehlo`], [the StableHLO module `f.run` runs],
  [`f.run_computes`], [the theorem that the compiled program computes `f`, checked by Lean's kernel],
  [`f.program`], [the program `@[jit]` built from `f`],
)

`f.run` computes in `f32`, or in `f64` when its tensors are `f64` or you write
`f.run (ft := .f64)`.

= Types

#table(
  columns: 3,
  [*Write*], [*Is*], [*Mathlib type*],
  [`ℝ`], [a number], [`ℝ`],
  [`ℝ^[n]`], [a vector], [`Fin n → ℝ`],
  [`ℝ^[m, n]`], [a matrix], [`Matrix (Fin m) (Fin n) ℝ`],
  [`ℝ^[a, b, c]`], [a tensor of rank three, and so on], [`Fin a → Matrix (Fin b) (Fin c) ℝ`],
)

= What `@[jit]` compiles

#table(
  columns: 2,
  [*Construct*], [*Meaning*],
  [`x + y`, `x - y`, `-x`, `x * y`, `x / y`], [arithmetic of numbers, and entrywise of vectors],
  [`A + B`, `A - B`, `-A`], [of matrices],
  [`A * B`, `A * x`], [matrix product, matrix times vector (also `A *ᵥ x`)],
  [`Aᵀ`, `1`], [transpose, identity matrix],
  [`c • x`], [a number times a vector or matrix],
  [`⟪x, y⟫`, `x ⬝ᵥ y`, `‖x‖₂²`], [dot product, squared Euclidean length],
  [`Real.exp x`, `Real.sqrt x`, `|x|`, `x ^ 2`], [of numbers, and entrywise],
  [`2`, `0.5`, `0`], [numerals, exact rationals (`0` also as a vector or matrix)],
  [`⊞ i => e`, `⊞ i j => e`, `fun i j => e`], [the vector or matrix with entries `e`],
  [`x i`, `A[i, j]`, `T[i, j, k]`, `A[j, i]`], [entries, at the indices of an enclosing `⊞` or `∑`],
  [`∑ i, e`], [a sum over `Fin n`],
  [`let y := v; e`], [`v` computed once],
  [`f^[n] x`], [`n` steps of `f`, as one loop],
  [`Fin.foldl n (fun x i => e) x₀`], [`n` steps, where `e` may read entry `i` of an array],
  [`∇ f x`], [the gradient of `f : ℝ^[n] → ℝ` at `x`],
  [a call to your own definition], [that definition, compiled where it is used],
)

Indices appear only as themselves, in the order they are bound: inside `⊞ i j k => …`, the entries
`T[i, j, k]`, `M[j, k]` and `v k` are fine, as are, for matrices and vectors, `M[j, i]` and `v i`;
`v (i + 1)` is not. Tensors and index contexts may have any rank.

= Gradients

`∇ f x` is defined from Mathlib's derivative: entry `i` is the derivative of `f` along the `i`-th
unit vector, and `0` where `f` has no derivative. `@[jit]` compiles it by reverse-mode
differentiation and proves the result is Mathlib's gradient. That proof needs every operation of
`f` to have a derivative, so `@[jit]` differentiates only functions without `|·|`, `Real.sqrt`,
division by a non-constant, or loops, and says so otherwise. Gradients are taken with respect to a
vector.

= When `@[jit]` cannot compile a function

`@[jit]` fails when you declare the function, naming the part it cannot compile:

```
Axle cannot compile
  v (i + 1)
```

The function itself is still declared, and theorems about it still work; only `f.run` is missing.
`@[jit]` never compiles a function to something it cannot prove equal to it.

= Tensors

`Tensor s ft` is an array of `f32` or `f64` numbers in memory, of shape `s` (`[]`, `[n]` or
`[m, n]`), laid out row by row. `Tensor.ofList`, `Tensor.fill` and `Tensor.ofFn` make one, and
`repr`, `toList` and `get` read one. A result stays with XLA: reading it costs nothing on the CPU,
and passing it to the next call copies nothing. The #link("/reference/")[reference] lists them all.
