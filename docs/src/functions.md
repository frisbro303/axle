# Writing functions

`@[axle] def f … := …` declares the Mathlib function `f` and compiles it. Sizes must be numbers,
since XLA compiles for fixed sizes. Alongside `f`, `@[axle]` declares the following.

| Declaration | What it is |
|---|---|
| `f.run` | `f` on XLA, from `Tensor`s to a `Tensor`, in `IO` |
| `f.hlo` | `f` written with StableHLO's operations, each a Mathlib definition |
| `f.hlo_eq` | `f.hlo = f`, checked by Lean's kernel |
| `f.stablehlo` | the StableHLO `f.run` runs, `f.hlo` printed, in each float type |

`f.run` computes in `f32`, or in `f64` for `f64` tensors or with `f.run (ft := .f64)`. XLA compiles
its StableHLO on the first call.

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
| `Real.exp x`, `Real.sqrt x`, `\|x\|`, `x ^ n` | entrywise functions, for `n` a number at least `2` |
| `2`, `0.5`, `0` | numerals, exact rationals |
| `⊞ i j => e`, `fun i j => e` | the tensor with entries `e` |
| `⊞ b => A b * B b`, `⊞ b => (A b)ᵀ`, `⊞ b => ⟪x b, y b⟫` | one batched operation for all `b` |
| `x i`, `A[i, j]`, `T[i, j, k]` | entries, at the indices of an enclosing `⊞` or `∑` |
| `∑ i, e` | a sum over `Fin n` |
| `let y := v; e` | `v` computed once |
| `∇ f x` | the gradient of `f` at `x`, for `x` a number, a vector or a matrix |
| your own definitions | compiled where they are used |

Indices can be read in any order, each at most once. Inside `⊞ i j k => …`, `T[k, i, j]`, `M[i, k]`
and `v j` all work, as transposes and repeats of `T`, `M` and `v`. `v (i + 1)`, `M[i, i]` and
`v 0` do not.

The body of `⊞` can itself be a tensor. A product, a matrix times a vector, a transpose or a dot
product of tensors that depend on the index of `⊞` is one batched operation over it, so
`⊞ b => A b * B b` is a single `dot_general`, not one per `b`.

## Gradients

`∇ f x` is the gradient of `f` at `x`, defined from Mathlib's derivative: its dot product with each
direction `v` is `fderiv ℝ f x v` (`dot_nabla`). On vectors that makes it
`fun j => fderiv ℝ f x (Pi.single j 1)` (`nabla_vector`). Where `f` has no derivative, it is `0`.
`x` can be a vector or a matrix, so `∇ (fun W => ‖W * x - y‖₂²) W` is the gradient of a loss with
respect to weights `W`.

`@[axle]` computes `∇` by reverse-mode differentiation, written in Mathlib. It replaces `∇ f x` with
a term built from `f`, operation by operation, with one rule for each, such as `rev_mul` for a
product of matrices, each a theorem proven from Mathlib's derivatives. The rules combine into a proof
that the term is `∇ f x`, which Lean's kernel checks with the rest of `f.hlo_eq`. The term is then
compiled like any other.

```lean
@[axle] def gradExp (x : ℝ^[3]) : ℝ^[3] := ∇ (fun x => ∑ i, Real.exp (x i)) x
```

Every operation is differentiable everywhere, except `|x|` and `Real.sqrt x` where `x = 0`, and
`x / y` where `y = 0`. For each of those inside `∇`, `@[axle]` needs a proof that `x`, or `y`, is
not zero, and tries `positivity`. It proves this for `Real.sqrt (‖x‖₂² + 1)` and
`Real.exp a / (1 + Real.exp a)`. Otherwise the declaration fails, showing the goal.

```lean
@[axle] def gradNorm (x : ℝ^[2]) : ℝ^[2] := ∇ (fun x => Real.sqrt (‖x‖₂² + 1)) x
```

A gradient can itself be differentiated, so a Hessian times a vector is
`∇ (fun x => ⟪∇ f x, v⟫) x`, and derivatives nest to any depth. The inner `∇` is replaced first, by
an ordinary term, and the rules prove that term differentiable as they build it, so the outer `∇`
differentiates it like any other function. Its divisions and square roots need the same proofs that
they are not zero, which `positivity` gives for `Real.sqrt (‖x‖₂² + 1)`.

```lean
@[axle] def hvp (x v : ℝ^[3]) : ℝ^[3] :=
  ∇ (fun x => ⟪∇ (fun x => ∑ i, Real.exp (x i)) x, v⟫) x
```

This is how the gradient is guaranteed. Where an operation can meet a point at which it has no
derivative, there is no gradient to guarantee, and other frameworks return some value there without
saying so. Axle asks for the function to be differentiable as written instead. For an L1 loss
`∑ i, |r i|`, the smooth `∑ i, Real.sqrt (r i ^ 2 + ε)` is differentiable everywhere.

## Errors

`@[axle]` fails at the declaration, naming the part it cannot compile and pointing to this page.
`f` itself is still declared, as an ordinary Mathlib definition.

The other error `@[axle]` can give says that the term it built is not your function. That is a bug in
Axle, not in your definition. Please report it.

## Limitations

- Sizes must be numbers.
- Loops, derivatives along a direction, and functions with several results are not compiled yet.
- `x ^ n` is `n - 1` multiplications, for `n` a number. Real exponents, `x ^ (r : ℝ)`, are not
  compiled.
- Inside `∇`, `positivity` must prove that every `|x|`, `Real.sqrt x` and divisor is not zero.
- A gradient that reads entries, such as `∑ i, Real.exp (x i)`, sends each entry's cotangent back
  as a one-hot tensor, and the gradient pass sums them before they reach the variable, so that
  none is computed. Where it cannot, the sum is computed with a table of ones and zeros, `n × n`
  for a vector of size `n`.
- `f X w y` with real arguments cannot be evaluated in Lean. `f.run` is how it runs.
- Results are exact in the theorems and rounded on XLA. [Trust](trust.md) lists where they
  differ.

## Tensors

`Tensor s ft` holds `f32` or `f64` numbers in row-major order. `Tensor.ofList`, `fill` and `ofFn`
make one, and `repr`, `toList` and `get` read one. Results stay with XLA, so reading one and passing
it to the next call copy nothing.
