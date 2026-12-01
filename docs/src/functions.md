# Writing functions

`@[jit] def f … := …` declares the Mathlib function `f` and compiles it. Sizes must be numbers, since
XLA compiles for fixed sizes. Alongside `f`, `@[jit]` declares the following.

| Declaration | What it is |
|---|---|
| `f.run` | `f` on XLA, from `Tensor`s to a `Tensor`, in `IO` |
| `f.stablehlo` | the StableHLO `f.run` runs |
| `f.program` | the program `@[jit]` built from `f` |
| `f.run_computes` | `f.program` computes `f`, checked by Lean's kernel |
| `f.run_spec` | what `f.run` returns is `f`, from Axle's [axioms](trust.md) |
| `f.compiles` | `f.program` compiles, so `f.run` reaches XLA, checked by Lean's kernel |

`f.run` computes in `f32`, or in `f64` for `f64` tensors or with `f.run (ft := .f64)`.

## Types

| Write | Mathlib type |
|---|---|
| `ℝ` | `ℝ` |
| `ℝ^[n]` | `Fin n → ℝ` |
| `ℝ^[m, n]` | `Matrix (Fin m) (Fin n) ℝ` |
| `ℝ^[a, b, c]`, and so on | `Fin a → Matrix (Fin b) (Fin c) ℝ` |

## Constructs

| Construct | Meaning |
|---|---|
| `x + y`, `x - y`, `-x`, `x * y`, `x / y` | arithmetic, entrywise on vectors |
| `A * B`, `A * x`, `A *ᵥ x`, `Aᵀ`, `1` | matrix product, matrix times vector, transpose, identity |
| `c • x` | a number times a tensor |
| `⟪x, y⟫`, `x ⬝ᵥ y`, `‖x‖₂²` | dot product, squared length |
| `Real.exp x`, `Real.sqrt x`, `\|x\|`, `x ^ 2` | entrywise functions |
| `2`, `0.5`, `0` | numerals, exact rationals |
| `⊞ i j => e`, `fun i j => e` | the tensor with entries `e` |
| `⊞ b => A b * B b`, `⊞ b => (A b)ᵀ`, `⊞ b => ⟪x b, y b⟫` | one batched operation for all `b` |
| `x i`, `A[i, j]`, `T[i, j, k]` | entries, at the indices of an enclosing `⊞` or `∑` |
| `∑ i, e` | a sum over `Fin n` |
| `let y := v; e` | `v` computed once |
| `f^[n] x`, `Fin.foldl n (fun x i => e) x₀` | `n` steps, as one loop |
| `∇ f x` | the gradient of `f` at `x`, for `x` a vector, a matrix or a tensor of any rank |
| your own definitions | compiled where they are used |

Indices can be read in any order, each at most once. Inside `⊞ i j k => …`, `T[k, i, j]`, `M[i, k]`
and `v j` all work, as transposes and repeats of `T`, `M` and `v`. `v (i + 1)` and `M[i, i]` do not.

The body of `⊞` can itself be a tensor. A product, a matrix times a vector, a transpose or a dot
product of tensors that depend on the index of `⊞` is one batched operation over it, so
`⊞ b => A b * B b` is a single `dot_general`, not one per `b`.

A `⊞ b` whose body has a `let`, a loop or `∇` is compiled once, for one position, and then batched
as a whole (`Expr.vmap`). So `⊞ b => ∇ (fun w => (⟪X b, w⟫ - y b) ^ 2) w` gives the gradient for each
example as batched operations, and `⊞ b => f^[n] (x₀ b)` runs one loop over a batch of states. The
body reads the batch through terms `T b`, with `b` last.

## Gradients

`∇ f x` is defined from Mathlib's derivative, and `0` where `f` has none. At each position of `x` it
is the derivative of `f` along the tensor that is `1` there and `0` elsewhere, and for a vector
`nabla_vector` says it is `fderiv ℝ f x (Pi.single j 1)` at `j`. `x` can be a vector, a matrix or a
tensor of any rank, so `∇ (fun W => ‖W * x - y‖₂²) W` is the gradient of a loss with respect to
weights `W`.

`@[jit]` compiles `∇` by reverse-mode differentiation, proven to be Mathlib's gradient where every
operation has a derivative. A `let` or a square inside the function is computed once and shared by
the backward pass. The backward pass is simplified before it is compiled, so it adds no zeros
and multiplies by no ones (`Expr.simp`, proven to compute the same function). 
`|·|`, `Real.sqrt` and division have no derivative where their argument, or the divisor, is zero.
`@[jit]` differentiates a function with them when it can show that this never happens, whatever the
inputs, by a sign analysis proven sound (`sgnOf_holds`). It knows that constants of one sign,
`Real.exp`, squares and `‖x‖₂²` have a sign, and so do sums, products and quotients of positive or
nonnegative values. So `Real.sqrt (‖x‖₂² + 1)` and `Real.exp a / (1 + Real.exp a)` are
differentiated, and `|x i|` is not. A function with a loop is not differentiated either.

## Errors

`@[jit]` fails at the declaration, naming the part it cannot compile and pointing to this page.
`f` itself is still declared, as an ordinary Mathlib definition.

The other error `@[jit]` can give says that it failed to build the proof that the program is your
function. That is a bug in Axle, not in your definition. The reifier checks each step of the proof
as it builds it, and names the lemma and the term where it went wrong. Please report it.

## Limitations

- Sizes must be numbers. Loops are limited to 2³¹ steps, since their counter is a 32-bit integer.
- `f X w y` with real arguments cannot be evaluated in Lean. `f.run` is how it runs.
- Results are exact in the theorems and rounded on XLA. [Trust](trust.md) lists where they
  differ.

## Tensors

`Tensor s ft` holds `f32` or `f64` numbers in row-major order. `Tensor.ofList`, `fill` and `ofFn`
make one, and `repr`, `toList` and `get` read one. Results stay with XLA, so reading one and passing
it to the next call copy nothing.
