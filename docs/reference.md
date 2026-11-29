# Reference

Everything you use to write and run numerical functions, generated from Axle's
docstrings. `@[jit] def f` also declares `f.run`, `f.stablehlo`, `f.run_computes` and
`f.traced`; see [writing functions](functions.md).

## Declaring functions

A numerical function is a Mathlib definition marked `@[jit]`.

### `@[jit] def f (x : ℝ^[n]) … : … := …`

`@[jit]`: compile a function of real numbers, vectors and matrices for XLA.

## Notation

Notation for Mathlib's own types and operations. `⟪x, y⟫` is `dotProduct x y`, with `open Axle`.

### `ℝ^[n]    ℝ^[m, n]`

`ℝ^[n]` is `Fin n → ℝ`, and `ℝ^[m, n]` is `Matrix (Fin m) (Fin n) ℝ`.

### `A[i, j]`

`X[i, j]`: entry `i, j` of a matrix.

### `⊞ i => e    ⊞ i j => e`

`⊞ i => b`: the vector with entry `b` at `i`, and `⊞ i j => b` the matrix.

### `‖x‖₂²`

The squared Euclidean norm of a vector, `x ⬝ᵥ x`, written `‖x‖₂²`.

### `Axle.normSq`

```lean
Axle.normSq {n : ℕ} (x : Fin n → ℝ) : ℝ
```

The squared Euclidean norm of a vector, `x ⬝ᵥ x`, written `‖x‖₂²`.

### `Axle.normSq_eq`

```lean
Axle.normSq_eq {n : ℕ} (x : Fin n → ℝ) : Axle.normSq x = x ⬝ᵥ x
```

`‖x‖₂²` is the dot product of `x` with itself.

### `Axle.mul_vec_eq`

```lean
Axle.mul_vec_eq {m n : ℕ} (X : Matrix (Fin m) (Fin n) ℝ) (w : Fin n → ℝ) : X * w = X.mulVec w
```

`X * w` is Mathlib's matrix–vector product.

### `Axle.nabla`

```lean
Axle.nabla {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) : Fin n → ℝ
```

`∇ f x`: the gradient of `f` at `x`, the derivative of `f` along each unit vector. Where `f` is
not differentiable, Mathlib's derivative, and so the gradient, is `0`.

## Tensors

Arrays of floats in memory, which `f.run` takes and returns.

### `Axle.Tensor`

```lean
Axle.Tensor (s : Axle.Shape) (ft : Axle.StableHLO.FloatType := Axle.StableHLO.FloatType.f32) : Type
```

A tensor of floats of type `ft` (by default `f32`), row-major: in host memory, or held by XLA
after a program computed it.

### `Axle.Tensor.ofList`

```lean
Axle.Tensor.ofList {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (xs : List Float) :
  Axle.Tensor s ft
```

The tensor with entries `xs` in row-major order (missing entries `0`).

### `Axle.Tensor.fill`

```lean
Axle.Tensor.fill {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (x : ft.Scalar) : Axle.Tensor s ft
```

The tensor with every entry `x`.

### `Axle.Tensor.ofFn`

```lean
Axle.Tensor.ofFn {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (f : Axle.Index s → ft.Scalar) :
  Axle.Tensor s ft
```

The tensor with entries `f i` (`i` in row-major order).

### `Axle.Tensor.get`

```lean
Axle.Tensor.get {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (t : Axle.Tensor s ft)
  (i : Axle.Index s) : ft.Scalar
```

The entry at position `i`.

### `Axle.Tensor.getFlat`

```lean
Axle.Tensor.getFlat {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (t : Axle.Tensor s ft)
  (k : Fin s.size) : ft.Scalar
```

The entry at row-major position `k`.

### `Axle.Tensor.toList`

```lean
Axle.Tensor.toList {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (t : Axle.Tensor s ft) :
  List Float
```

All entries in row-major order, as `Float`s.

### `Axle.Tensor.rows`

```lean
Axle.Tensor.rows {ft : Axle.StableHLO.FloatType} {m n : ℕ} (t : Axle.Tensor [m, n] ft) :
  List (List Float)
```

A matrix as its list of rows, as `Float`s.

### `Axle.StableHLO.FloatType`

```lean
Axle.StableHLO.FloatType : Type
```

The floating-point types.

### `Axle.RunsIn`

```lean
Axle.RunsIn (ft : Axle.StableHLO.FloatType) : Prop
```

The float types programs run in. `f32` is the default: it is chosen when nothing else fixes
the float type.

## The guarantee

What `f.run_computes` states, and what it means for `f.run`.

### `Axle.meaning`

```lean
Axle.meaning {F : Type} {ins : List Axle.Shape} {out : Axle.Shape} [Axle.Traceable F ins out]
  (f : F) : Axle.ValueFn ins (Axle.Value out)
```

**What a traced program means**: the function of its inputs' values, `meaning f A x …`. For a
program written against `ArrayOps`, it is the program itself on exact values.

### `Axle.jitReified_computes`

```lean
Axle.jitReified_computes {F : Type} {ins : List Axle.Shape} {out : Axle.Shape}
  [Axle.Traceable F ins out] (ft : Axle.StableHLO.FloatType) (tf : F)
  (g : Axle.ValueFn ins (Axle.Value out)) (h : Axle.meaning tf = g)
  {p : Axle.StableHLO.Prog (List.map (Axle.StableHLO.ty ft) ins) [Axle.StableHLO.ty ft out]}
  (hp : Axle.compileFn ft tf = some p) (xs : Axle.Values ins) :
  p.meaning (Axle.toVals ft xs) = Axle.StableHLO.Vals.single (Axle.ValueFn.uncurry ins g xs)
```

**What a reified function runs computes it.** The StableHLO compiled from `tf` computes `g`,
the Mathlib function viewed on exact values.
