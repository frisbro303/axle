#import "@local/tdg:0.1.0": *
#show: docs.doc.with("reference", title: "Reference", order: 11,
  description: "Everything you use to write and run numerical functions, from Axle's docstrings.")

Everything you use, generated from Axle's docstrings. What `@[jit] def f` declares is in
#link("/functions/")[writing functions].

= Declaring functions

A numerical function is a Mathlib definition marked `@[jit]`.

== `@[jit] def f (x : ℝ^[n]) … : … := …`

`@[jit]`: compile a function of real numbers, vectors and matrices for XLA.

= Notation

Notation for Mathlib's own types and operations. `⟪x, y⟫` is `dotProduct x y`, with `open Axle`.

== `ℝ^[n]    ℝ^[m, n]    ℝ^[a, b, c, …]`

`ℝ^[n]` is `Fin n → ℝ`, `ℝ^[m, n]` is `Matrix (Fin m) (Fin n) ℝ`, and `ℝ^[a, b, …]` is
`Fin a → ℝ^[b, …]`, so that the last two dimensions of a tensor form matrices.

== `A[i, j]`

`X[i, j]`: entry `i, j` of a matrix.

== `T[i, j, k, …]`

`T[i, j, k, …]`: an entry of a tensor of rank three or more.

== `⊞ i => e    ⊞ i j => e`

`⊞ i => b`: the vector with entry `b` at `i`, and `⊞ i j => b` the matrix.

== `‖x‖₂²`

The squared Euclidean norm of a vector, `x ⬝ᵥ x`, written `‖x‖₂²`.

== `Axle.normSq`

```lean
Axle.normSq {n : ℕ} (x : Fin n → ℝ) : ℝ
```

The squared Euclidean norm of a vector, `x ⬝ᵥ x`, written `‖x‖₂²`.

== `Axle.normSq_eq`

```lean
Axle.normSq_eq {n : ℕ} (x : Fin n → ℝ) : Axle.normSq x = x ⬝ᵥ x
```

`‖x‖₂²` is the dot product of `x` with itself.

== `Axle.mul_vec_eq`

```lean
Axle.mul_vec_eq {m n : ℕ} (X : Matrix (Fin m) (Fin n) ℝ) (w : Fin n → ℝ) : X * w = X.mulVec w
```

`X * w` is Mathlib's matrix–vector product.

== `Axle.nabla`

```lean
Axle.nabla {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) : Fin n → ℝ
```

`∇ f x`: the gradient of `f` at `x`, the derivative of `f` along each unit vector. Where `f` is
not differentiable, Mathlib's derivative, and so the gradient, is `0`.

= Tensors

Arrays of floats in memory, which `f.run` takes and returns.

== `Axle.Tensor`

```lean
Axle.Tensor (s : Axle.Shape) (ft : Axle.StableHLO.FloatType := Axle.StableHLO.FloatType.f32) : Type
```

A tensor of floats of type `ft` (by default `f32`), row-major: in host memory, or held by XLA
after a program computed it.

== `Axle.Tensor.ofList`

```lean
Axle.Tensor.ofList {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (xs : List Float) :
  Axle.Tensor s ft
```

The tensor with entries `xs` in row-major order (missing entries `0`).

== `Axle.Tensor.fill`

```lean
Axle.Tensor.fill {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (x : ft.Scalar) : Axle.Tensor s ft
```

The tensor with every entry `x`.

== `Axle.Tensor.ofFn`

```lean
Axle.Tensor.ofFn {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (f : Axle.Index s → ft.Scalar) :
  Axle.Tensor s ft
```

The tensor with entries `f i` (`i` in row-major order).

== `Axle.Tensor.get`

```lean
Axle.Tensor.get {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (t : Axle.Tensor s ft)
  (i : Axle.Index s) : ft.Scalar
```

The entry at position `i`.

== `Axle.Tensor.getFlat`

```lean
Axle.Tensor.getFlat {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (t : Axle.Tensor s ft)
  (k : Fin s.size) : ft.Scalar
```

The entry at row-major position `k`.

== `Axle.Tensor.toList`

```lean
Axle.Tensor.toList {s : Axle.Shape} {ft : Axle.StableHLO.FloatType} (t : Axle.Tensor s ft) :
  List Float
```

All entries in row-major order, as `Float`s.

== `Axle.Tensor.rows`

```lean
Axle.Tensor.rows {ft : Axle.StableHLO.FloatType} {m n : ℕ} (t : Axle.Tensor [m, n] ft) :
  List (List Float)
```

A matrix as its list of rows, as `Float`s.

== `Axle.StableHLO.FloatType`

```lean
Axle.StableHLO.FloatType : Type
```

The floating-point types.

== `Axle.RunsIn`

```lean
Axle.RunsIn (ft : Axle.StableHLO.FloatType) : Prop
```

The float types programs run in. `f32` is the default: it is chosen when nothing else fixes
the float type.

= Programs

What `@[jit]` builds: `f.program`, which `f.run_computes` says computes `f`.

== `Axle.Program`

```lean
Axle.Program (ins : List Axle.Shape) (out : Axle.Shape) : Type
```

*A program*, with inputs of shapes `ins` and a result of shape `out`.

== `Axle.Program.meaning`

```lean
Axle.Program.meaning {ins : List Axle.Shape} {out : Axle.Shape} (P : Axle.Program ins out) :
  Axle.ValueFn ins (Axle.Value out)
```

*What a program means*: the function of real tensors it computes, taking its inputs one by
one.

== `Axle.Program.compile_meaning`

```lean
Axle.Program.compile_meaning {ins : List Axle.Shape} {out : Axle.Shape}
  (ft : Axle.StableHLO.FloatType) (P : Axle.Program ins out)
  {p : Axle.StableHLO.Prog (List.map (Axle.StableHLO.ty ft) ins) [Axle.StableHLO.ty ft out]}
  (h : Axle.Program.compile ft P = some p) (xs : Axle.Values ins) :
  p.meaning (Axle.toVals ft xs) = Axle.StableHLO.Vals.single (Axle.ValueFn.uncurry ins P.meaning xs)
```

*What runs is what the program means.* The StableHLO program `P` compiles to, the one
`P.run` runs, computes `P.meaning` on every input.

== `Axle.Program.run`

```lean
Axle.Program.run {ins : List Axle.Shape} {out : Axle.Shape} {ft : Axle.StableHLO.FloatType}
  [Axle.RunsIn ft] {G : Type} [Axle.Curry ft ins (IO (Axle.Tensor out ft)) G]
  (P : Axle.Program ins out) : G
```

*Run a program on XLA*, in the float type of its tensors (`f32` by default): the StableHLO it
compiles to (`Program.compile_meaning`), compiled by XLA once and cached.

== `Axle.Program.stablehlo`

```lean
Axle.Program.stablehlo {ins : List Axle.Shape} {out : Axle.Shape} {ft : Axle.StableHLO.FloatType}
  [Axle.RunsIn ft] (P : Axle.Program ins out) : String
```

The StableHLO module `P.run` runs, in `ft`.

== `Axle.Program.xla`

```lean
Axle.Program.xla {ins : List Axle.Shape} {out : Axle.Shape} (ft : Axle.StableHLO.FloatType)
  (P : Axle.Program ins out) : Axle.ValueFn ins (Axle.Value out)
```

*What `P.run` returns*, on exact values, when it returns: what XLA computes
(`StableHLO.exec`) running the StableHLO `P` compiles to, in `ft`. If `P` does not compile, `P.run`
fails instead of returning, and this is `P.meaning`.

== `Axle.Program.xla_eq`

```lean
Axle.Program.xla_eq {ins : List Axle.Shape} {out : Axle.Shape} (ft : Axle.StableHLO.FloatType)
  (P : Axle.Program ins out) : Axle.Program.xla ft P = P.meaning
```

*What runs computes the program*: what `P.run` returns, when it returns, is `P.meaning`. This
depends on Axle's assumption, `StableHLO.xla_computes`, that XLA computes the meaning of the
StableHLO Axle prints.

= The assumptions

Axle's axioms, in `Axle/Trusted/Axioms.lean`, and what follows from them.

== `Axle.StableHLO.exec`

```lean
Axle.StableHLO.exec (text : String) (ins out : List Axle.StableHLO.TensorType) :
  Axle.StableHLO.Vals ins → Axle.StableHLO.Vals out
```

What XLA computes, running the StableHLO module `text` on inputs of types `ins`, as results of
types `out`, on exact values.

== `Axle.StableHLO.spec.op`

```lean
Axle.StableHLO.spec.op (text : String) (ins : List Axle.StableHLO.TensorType)
  (t : Axle.StableHLO.TensorType) : Axle.StableHLO.Vals ins → t.Val
```

What the StableHLO specification says the operation written `text`, with its operands named
`%operand0`, `%operand1`, …, computes from operands of types `ins`, as a value of type `t`, on exact
values.

== `Axle.StableHLO.spec.module`

```lean
Axle.StableHLO.spec.module (text : String) (ins out : List Axle.StableHLO.TensorType) :
  Axle.StableHLO.Vals ins → Axle.StableHLO.Vals out
```

What the StableHLO specification says the module `text` computes from inputs of types `ins`, as
results of types `out`, on exact values.

== `Axle.StableHLO.spec_constant`

```lean
Axle.StableHLO.spec_constant (t : Axle.StableHLO.TensorType) (c : t.elem.Lit) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.constant t c).form [] t =
    (Axle.StableHLO.Op.constant t c).meaning
```

`stablehlo.constant`, as Axle prints it, is a tensor with every entry the literal `c`, read as an
exact value: a real number for a float literal ([specification](https://openxla.org/stablehlo/spec\#constant)).

== `Axle.StableHLO.spec_iota`

```lean
Axle.StableHLO.spec_iota (s : Axle.Shape) (dim : Fin (List.length s)) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.iota s dim).form []
      { shape := s, elem := Axle.StableHLO.ElemType.i32 } =
    (Axle.StableHLO.Op.iota s dim).meaning
```

`stablehlo.iota` along dimension `dim` is the `i32` tensor whose entry at each position is that
position's coordinate along `dim` ([specification](https://openxla.org/stablehlo/spec\#iota)).

== `Axle.StableHLO.spec_negate`

```lean
Axle.StableHLO.spec_negate (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.negate ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.negate ft s).meaning
```

`stablehlo.negate` computes `-x` at each position ([specification](https://openxla.org/stablehlo/spec\#negate)).

== `Axle.StableHLO.spec_abs`

```lean
Axle.StableHLO.spec_abs (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.abs ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.abs ft s).meaning
```

`stablehlo.abs` computes `|x|` at each position ([specification](https://openxla.org/stablehlo/spec\#abs)).

== `Axle.StableHLO.spec_sqrt`

```lean
Axle.StableHLO.spec_sqrt (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.sqrt ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.sqrt ft s).meaning
```

`stablehlo.sqrt` computes `√x` at each position, for `x ≥ 0`. Where `x < 0` the specification
says NaN and the model says `0`, and Axle's theorems say nothing about such inputs
([specification](https://openxla.org/stablehlo/spec\#sqrt)).

== `Axle.StableHLO.spec_exponential`

```lean
Axle.StableHLO.spec_exponential (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.exponential ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.exponential ft s).meaning
```

`stablehlo.exponential` computes `exp x` at each position
([specification](https://openxla.org/stablehlo/spec\#exponential)).

== `Axle.StableHLO.spec_sign`

```lean
Axle.StableHLO.spec_sign (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.sign ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.sign ft s).meaning
```

`stablehlo.sign` computes `-1`, `0` or `1` at each position, as `x` is negative, zero or positive
([specification](https://openxla.org/stablehlo/spec\#sign)).

== `Axle.StableHLO.spec_add`

```lean
Axle.StableHLO.spec_add (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.add ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft },
        { shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.add ft s).meaning
```

`stablehlo.add` computes `x + y` at each position ([specification](https://openxla.org/stablehlo/spec\#add)).

== `Axle.StableHLO.spec_subtract`

```lean
Axle.StableHLO.spec_subtract (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.subtract ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft },
        { shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.subtract ft s).meaning
```

`stablehlo.subtract` computes `x - y` at each position
([specification](https://openxla.org/stablehlo/spec\#subtract)).

== `Axle.StableHLO.spec_multiply`

```lean
Axle.StableHLO.spec_multiply (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.multiply ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft },
        { shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.multiply ft s).meaning
```

`stablehlo.multiply` computes `x · y` at each position
([specification](https://openxla.org/stablehlo/spec\#multiply)).

== `Axle.StableHLO.spec_divide`

```lean
Axle.StableHLO.spec_divide (ft : Axle.StableHLO.FloatType) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.divide ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft },
        { shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.divide ft s).meaning
```

`stablehlo.divide` computes `x / y` at each position, for `y ≠ 0`. Where `y = 0` the
specification says infinity or NaN and the model says `0`, and Axle's theorems say nothing about
such inputs ([specification](https://openxla.org/stablehlo/spec\#divide)).

== `Axle.StableHLO.spec_compare_eq`

```lean
Axle.StableHLO.spec_compare_eq (t : Axle.StableHLO.TensorType) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.compare Axle.StableHLO.CompareDir.eq t).form [t, t]
      { shape := t.shape, elem := Axle.StableHLO.ElemType.i1 } =
    (Axle.StableHLO.Op.compare Axle.StableHLO.CompareDir.eq t).meaning
```

`stablehlo.compare` with `EQ` computes, at each position, whether `x = y`
([specification](https://openxla.org/stablehlo/spec\#compare)).

== `Axle.StableHLO.spec_select`

```lean
Axle.StableHLO.spec_select (t : Axle.StableHLO.TensorType) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.select t).form
      [{ shape := t.shape, elem := Axle.StableHLO.ElemType.i1 }, t, t] t =
    (Axle.StableHLO.Op.select t).meaning
```

`stablehlo.select` computes, at each position, `y` where the predicate `p` is true and `z` where
it is false ([specification](https://openxla.org/stablehlo/spec\#select)).

== `Axle.StableHLO.spec_broadcast`

```lean
Axle.StableHLO.spec_broadcast (e : Axle.StableHLO.ElemType) (s t : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.broadcast e s t).form [{ shape := t, elem := e }]
      { shape := s ++ t, elem := e } =
    (Axle.StableHLO.Op.broadcast e s t).meaning
```

`stablehlo.broadcast_in_dim` onto new leading dimensions `s` repeats a tensor of shape `t`: entry
`[i, j]` of the result, for positions `i` of `s` and `j` of `t`, is entry `[j]` of the operand
([specification](https://openxla.org/stablehlo/spec\#broadcast\_in\_dim)).

== `Axle.StableHLO.spec_dotGeneral`

```lean
Axle.StableHLO.spec_dotGeneral (ft : Axle.StableHLO.FloatType) (b m k n : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.dotGeneral ft b m k n).form
      [{ shape := b ++ (m ++ k), elem := Axle.StableHLO.ElemType.float ft },
        { shape := b ++ (k ++ n), elem := Axle.StableHLO.ElemType.float ft }]
      { shape := b ++ (m ++ n), elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.dotGeneral ft b m k n).meaning
```

`stablehlo.dot_general` with batch dimensions `b` and contracting dimensions `k` computes, for each
batch position `p`, position `i` of `m` and position `j` of `n`, the sum over positions `l` of
`k` of `x[p, i, l] · y[p, l, j]` ([specification](https://openxla.org/stablehlo/spec\#dot\_general)).

== `Axle.StableHLO.spec_transpose`

```lean
Axle.StableHLO.spec_transpose (e : Axle.StableHLO.ElemType) (b s t : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.transpose e b s t).form
      [{ shape := b ++ (s ++ t), elem := e }] { shape := b ++ (t ++ s), elem := e } =
    (Axle.StableHLO.Op.transpose e b s t).meaning
```

`stablehlo.transpose` keeping the leading dimensions `b` and swapping blocks `s` and `t` computes
the tensor whose entry `[p, j, i]`, for positions `p` of `b`, `j` of `t` and `i` of `s`, is entry
`[p, i, j]` of the operand ([specification](https://openxla.org/stablehlo/spec\#transpose)).

== `Axle.StableHLO.spec_reduce_add`

```lean
Axle.StableHLO.spec_reduce_add (ft : Axle.StableHLO.FloatType) (s t : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.reduce Axle.StableHLO.ReduceFn.add ft s t).form
      [{ shape := s ++ t, elem := Axle.StableHLO.ElemType.float ft },
        Axle.StableHLO.TensorType.scalar (Axle.StableHLO.ElemType.float ft)]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.reduce Axle.StableHLO.ReduceFn.add ft s t).meaning
```

`stablehlo.reduce` with `stablehlo.add` over the trailing dimensions `t` computes, at each position
`i` of `s`, the initial value plus the sum over positions `j` of `t` of `x[i, j]`
([specification](https://openxla.org/stablehlo/spec\#reduce)).

== `Axle.StableHLO.spec_dynamicSlice`

```lean
Axle.StableHLO.spec_dynamicSlice (e : Axle.StableHLO.ElemType) (n : ℕ) (s : Axle.Shape) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.dynamicSlice e n s).form
      ({ shape := n :: s, elem := e } ::
        List.replicate (List.length s + 1)
          (Axle.StableHLO.TensorType.scalar Axle.StableHLO.ElemType.i32))
      { shape := 1 :: s, elem := e } =
    (Axle.StableHLO.Op.dynamicSlice e n s).meaning
```

`stablehlo.dynamic_slice` of one entry along the leading dimension, at an `i32` start `k`, computes
the slice `x[c]`, where `c` is `k` clamped to `0, …, n - 1`
([specification](https://openxla.org/stablehlo/spec\#dynamic\_slice)).

== `Axle.StableHLO.spec_reshape`

```lean
Axle.StableHLO.spec_reshape (t : Axle.StableHLO.TensorType) (s : Axle.Shape)
  (h : t.shape.size = s.size) :
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.reshape t s h).form [t] { shape := s, elem := t.elem } =
    (Axle.StableHLO.Op.reshape t s h).meaning
```

`stablehlo.reshape` computes a tensor of shape `s` with the same entries in row-major order: entry
number `q` of the result, counting in row-major order, is entry number `q` of the operand
([specification](https://openxla.org/stablehlo/spec\#reshape)).

== `Axle.StableHLO.spec_module`

```lean
Axle.StableHLO.spec_module {ins out : List Axle.StableHLO.TensorType}
  (p : Axle.StableHLO.Prog ins out) :
  Axle.StableHLO.spec.module p.toModule ins out =
    Axle.StableHLO.Prog.meaningWith (fun {ins} {t} o => Axle.StableHLO.spec.op o.form ins t) p
```

A module Axle prints computes what the specification says its `func.func @main` does: each
operation in order, each value named once and used later, each `stablehlo.while` running its body
while its `i32` counter, from `0`, is below its bound, and `return` giving the results. In Lean:
the program's meaning with each operation meaning what the specification says it computes
([specification](https://openxla.org/stablehlo/spec\#programs)).

== `Axle.StableHLO.xla_implements_spec`

```lean
Axle.StableHLO.xla_implements_spec {ins out : List Axle.StableHLO.TensorType}
  (p : Axle.StableHLO.Prog ins out) :
  Axle.StableHLO.exec p.toModule ins out = Axle.StableHLO.spec.module p.toModule ins out
```

XLA, running a module Axle prints, computes what the StableHLO specification says it computes,
on exact values. This is the one claim about XLA rather than about Axle: that XLA implements the
specification. That it does so in `f32` or `f64`, rounding each operation, is outside the axioms.

== `Axle.StableHLO.xla_computes`

```lean
Axle.StableHLO.xla_computes {ins out : List Axle.StableHLO.TensorType}
  (p : Axle.StableHLO.Prog ins out) : Axle.StableHLO.exec p.toModule ins out = p.meaning
```

*XLA computes what a program means*: running the StableHLO Axle prints for a program computes,
on exact values, the program's meaning.
