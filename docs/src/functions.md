# Writing functions

`@[jit] def f … := …` declares the Mathlib function `f` and compiles it. Sizes must be numbers, since
XLA compiles for fixed sizes. Alongside `f`, `@[jit]` declares the following.

| Declaration | What it is |
|---|---|
| `f.run` | `f` on XLA, from `Tensor`s to a `Tensor`, or a tuple of them, in `IO` |
| `f.stablehlo` | the StableHLO `f.run` runs |
| `f.modules` | that StableHLO in each float type, printed once |
| `f.run_eq` | `f.run` is `Program.run f.program`, checked by Lean's kernel |
| `f.program` | the program `@[jit]` built from `f` |
| `f.run_computes` | `f.program` computes `f`, checked by Lean's kernel |
| `f.run_spec` | what `f.run` returns is `f`, from Axle's [axioms](trust.md) |
| `f.compiles` | `f.program` compiles, so `f.run` reaches XLA, checked by Lean's kernel |
| `f.certified` | `f.program` compiles and uses only the operations whose axioms `f.run_spec` rests on, checked by Lean's kernel, which evaluates the program once for both |

`f.run` computes in `f32`, or in `f64` for `f64` tensors or with `f.run (ft := .f64)`. Its
StableHLO is printed once for each float type (`f.modules`), and compiled by XLA on the first call.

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
| `A * B`, `A * x`, `A *ᵥ x`, `Aᵀ`, `1` | matrix product, matrix times vector, transpose, identity. `Aᵀ * B`, `A * Bᵀ` and `Aᵀ *ᵥ x` transpose nothing |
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
| `jvp f x v` | the derivative of `f` at `x` along `v`, Mathlib's `fderiv ℝ f x v`, for `f x` of any shape |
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

## Derivatives along a direction

`jvp f x v` is the derivative of `f` at `x` along `v`, Mathlib's `fderiv ℝ f x v` (`jvp_vector`), for
`x`, `v` and `f x` tensors of any shape, so it gives the Jacobian of `f` applied to `v`. `@[jit]`
compiles it by forward-mode differentiation, proven to compute it (`tangent_spec`) under the same
condition as `∇`, that every operation is differentiable at its inputs, with the same goals for
`|·|`, `Real.sqrt` and division.

```lean
@[jit] def dExp (x v : ℝ^[3]) : ℝ^[3] := jvp (fun x => ⊞ i => Real.exp (x i)) x v
```

## Derivatives of derivatives

A gradient or a derivative along a direction can itself be differentiated, so a Hessian times a
vector is `jvp (fun x => ∇ f x) x v`, or `∇ (fun x => ⟪∇ f x, v⟫) x`. The inner derivative's
operations must then be smooth. That asks the same as for `∇`, except that
`Real.sqrt x` needs `0 < x`, since the derivative of `Real.sqrt` divides by `2 √x`. `positivity`
proves it for `Real.sqrt (‖x‖₂² + 1)`, and `differentiable_by` otherwise. `diffAt_back` and
`diffAt_tangent` prove, for every program, that its backward pass and tangent are then differentiable.

Derivatives nest to any depth, under the same condition. Differentiating `|x|`, `Real.sqrt x` and
`x / y` gives `sign x`, a division by `2 √x`, and divisions by `y` and `y · y`, which ask again
`x ≠ 0`, `0 < x` and `y ≠ 0`. So the derivatives of a smooth function are
smooth too (`smoothAt_back`, `smoothAt_tangent`), and a third or fourth derivative,
such as `jvp (fun x => jvp (fun x => ∇ f x) x v) x v`, asks nothing more than a second.

```lean
@[jit] def hvp (x v : ℝ^[3]) : ℝ^[3] :=
  jvp (fun x => ∇ (fun x => ∑ i, Real.exp (x i)) x) x v
```

## Several results

A function can return a tuple of tensors, such as `ℝ × ℝ^[2]`. It compiles to one program with
several results, and `f.run` returns a tuple of `Tensor`s. A `let` in front of the tuple is computed
once, for all of the results.

```lean
@[jit] def lossAndGrad (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ × ℝ^[2] :=
  (‖X * w - y‖₂², ∇ (fun w => ‖X * w - y‖₂²) w)
```

## Gradients

`∇ f x` is defined from Mathlib's derivative, and `0` where `f` has none. At each position of `x` it
is the derivative of `f` along the tensor that is `1` there and `0` elsewhere, and for a vector
`nabla_vector` says it is `fderiv ℝ f x (Pi.single j 1)` at `j`. `x` can be a vector, a matrix or a
tensor of any rank, so `∇ (fun W => ‖W * x - y‖₂²) W` is the gradient of a loss with respect to
weights `W`.

`@[jit]` compiles `∇` by reverse-mode differentiation, proven to be Mathlib's gradient wherever
every operation in the function is differentiable at its inputs, as Mathlib's `DifferentiableAt`
defines it (`DiffAt`). Every intermediate value of the function is computed once and shared by
the backward pass (`Expr.anf`), and so is its cotangent, so the gradient's program grows in
proportion to the function's. The backward pass is simplified before it is compiled, so it adds no
zeros, multiplies by no ones and computes no value it does not use (`Expr.simp`, proven to
compute the same function). The backward pass of a product transposes neither factor: it contracts
the cotangent with the other factor along the dimensions they share.

Every operation is differentiable everywhere, except `|x|` and `Real.sqrt x` where `x = 0`, and
`x / y` where `y = 0`. For each of those inside `∇`, `@[jit]` needs a proof that `x`, or `y`, is
never zero, whatever the inputs. It states the goal in your terms and tries `positivity`, which
proves it for `Real.sqrt (‖x‖₂² + 1)` and `Real.exp a / (1 + Real.exp a)`. Otherwise, prove it
after the definition with `differentiable_by`.

```lean
@[jit] def dshifted (x : ℝ^[3]) : ℝ^[3] :=
  ∇ (fun x => ∑ i, Real.sqrt (x i ^ 2 - 2 * x i + 2)) x
differentiable_by
  intro i
  exact ne_of_gt (by nlinarith [sq_nonneg (x i - 1)])
```

The goal is about each operation, not about the function as a whole. `x ^ 2 / x` is `x` in Mathlib,
where `0 / 0 = 0`, but its divisor is zero at `0`, where the backward pass gives `0` rather than
`1`. So `|x i|` and `x ^ 2 / x` are not differentiated.

`∇` and `jvp` do not differentiate through loops, `f^[n] x` and `Fin.foldl`. This is a choice, not
a gap to be filled. A loop can compute a gradient, as in gradient descent, but a function with a
loop inside `∇` or `jvp` is an error at the declaration.

This is how the gradient is guaranteed. Where an operation can meet a point at which it has no
derivative, there is no gradient to guarantee, and other frameworks return some value there without
saying so. Axle asks for the function to be differentiable as written instead. For an L1 loss
`∑ i, |r i|`, the smooth `∑ i, Real.sqrt (r i ^ 2 + ε)` is differentiable everywhere, and
`positivity` proves it.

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
