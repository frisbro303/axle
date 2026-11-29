import Axle.Trace.Tracer
import Axle.Trace.Grad

/-! # Writing programs

A program is an ordinary Lean function, generic in how arrays are represented: its tensors have
type `A s` for any `A` with `[ArrayOps A]`. It is written as in JAX: entrywise arithmetic (`+`, `-`,
`*`, `/`), `matmul`, `dot`, `sum`, `loop` (JAX's `fori_loop`), `a[i]` for entry `i` of an array, and
`share` to compute a value once.

```
def defect {A} [ArrayOps A] (X : A [4, 3]) : A [] :=
  share (matmul (transpose X) X - eye 3) fun G => sum (G * G)
```

The same definition has two readings. With `A := Value` it is the mathematics: a function of exact
real tensors, which `simp` turns into Mathlib's terms (`Axle/Trace/Value.lean`). With
`A := Tracer` it builds the traced program that `jit` compiles and runs on XLA. The two agree:
`meaning (defect (A := Tracer)) = defect (A := Value)` holds by `rfl`, and the compiler is proven to
preserve `meaning` (`compileFn_meaning`). -/

namespace Axle

open StableHLO

/-- **Array operations**: what programs are written against. `Value` gives them their exact
meaning, and `Tracer` traces them. -/
class ArrayOps (A : Shape → Type) where
  /-- Loop counters. -/
  Ctr : Type
  /-- Every entry the rational `c`. -/
  const : (s : Shape) → ℚ → A s
  /-- The `n × n` identity matrix. -/
  eye : (n : ℕ) → A [n, n]
  /-- An entrywise function of one tensor. -/
  unary : {s : Shape} → UnaryFn → A s → A s
  /-- An entrywise function of two tensors. -/
  binary : {s : Shape} → BinaryFn → A s → A s → A s
  /-- Copies along new leading dimensions `p`. -/
  broadcast : (p : Shape) → {s : Shape} → A s → A (p ++ s)
  /-- Contraction of the trailing dimensions `k` of the first tensor with the leading `k` of the
  second. -/
  contract : (m k n : Shape) → A (m ++ k) → A (k ++ n) → A (m ++ n)
  /-- The leading dimensions `s` swapped with the trailing `t`. -/
  transpose : (s t : Shape) → A (s ++ t) → A (t ++ s)
  /-- The sum over the trailing dimensions `t`. -/
  sumLast : (s t : Shape) → A (s ++ t) → A s
  /-- The same entries, in row-major order, in shape `t`. -/
  reshape : {s : Shape} → (t : Shape) → s.size = t.size → A s → A t
  /-- Entry `i` of an array at a loop counter (clamped to the array). -/
  index : {n : ℕ} → {s : Shape} → A (n :: s) → Ctr → A s
  /-- `share v body`: `v` computed once, used in `body`. -/
  share : {s t : Shape} → A t → (A t → A s) → A s
  /-- `loop n init body`: from `init`, `body i x` for `i = 0, …, n - 1`. -/
  loop : {s : Shape} → ℕ → A s → (Ctr → A s → A s) → A s
  /-- The gradient of a traced scalar program of inputs `s :: cs` in its first input, at `xs`. -/
  grad : {s : Shape} → {cs : List Shape} → Expr [] → Arrays A (s :: cs) → A s

/-- Tracing: each operation builds its expression. -/
instance : ArrayOps Tracer where
  Ctr := Ctr
  const s c := .op (.const s c) .nil
  eye n := .op (.eye n) .nil
  unary f a := .op (.unary f _) (.cons a .nil)
  binary f a b := .op (.binary f _) (.cons a (.cons b .nil))
  broadcast p _ a := .op (.broadcast p _) (.cons a .nil)
  contract m k n a b := .op (.contract m k n) (.cons a (.cons b .nil))
  transpose s t a := .op (.transpose s t) (.cons a .nil)
  sumLast s t a := .op (.sum s t) (.cons a .nil)
  reshape t h a := .op (.reshape _ t h) (.cons a .nil)
  index a i := .index a i.name
  share := Tracer.share
  loop := Tracer.loop
  grad e xs := Tracer.grad e xs

/-- **The exact meaning** of every operation: tensors of real numbers, as `FOp.meaning` and
`Expr.eval` give them. -/
noncomputable instance : ArrayOps Value where
  Ctr := ℕ
  const _ c := fun _ => (c : ℝ)
  eye _ := fun i => if i.1 = i.2.1 then 1 else 0
  unary f a := fun i => f.eval (a i)
  binary f a b := fun i => f.eval (a i) (b i)
  broadcast _ s a := fun i => a (Index.snd s i)
  contract _ k n a b := fun i =>
    sumIdx fun j : Index k => a (Index.append k (Index.fst n i) j) * b (Index.append n j (Index.snd n i))
  transpose s t a := fun i => a (Index.append t (Index.snd s i) (Index.fst s i))
  sumLast _ t a := fun i => sumIdx fun j : Index t => a (Index.append t i j)
  reshape {s} t h a := fun i => a ((Index.equivFin s).symm (Fin.cast h.symm (Index.equivFin t i)))
  index {n} _ a k := fun j => if h : 0 < n then a (clampIndex n h k, j) else 0
  share v body := body v
  loop n init body := foldLoop n (fun M i => body i M) init
  grad e xs := Tracer.gradValue e xs.toValues

/-! ## The API -/

namespace Arr

variable {A : Shape → Type} [ArrayOps A] {s t : Shape} {m n k : ℕ}

/-- The tensor with every entry the rational `c`. -/
def const (s : Shape) (c : ℚ) : A s := ArrayOps.const s c
/-- The `n × n` identity matrix. -/
def eye (n : ℕ) : A [n, n] := ArrayOps.eye n

instance (priority := low) {c : ℕ} : OfNat (A s) c := ⟨ArrayOps.const s c⟩
instance (priority := low) : OfScientific (A s) :=
  ⟨fun m e d => ArrayOps.const s (OfScientific.ofScientific m e d)⟩
instance (priority := low) : Add (A s) := ⟨ArrayOps.binary .add⟩
instance (priority := low) : Sub (A s) := ⟨ArrayOps.binary .subtract⟩
/-- Entrywise product, as in JAX (`matmul` is the matrix product). -/
instance (priority := low) : Mul (A s) := ⟨ArrayOps.binary .multiply⟩
/-- Entrywise quotient (`0` where the divisor is `0`). -/
instance (priority := low) : Div (A s) := ⟨ArrayOps.binary .divide⟩
instance (priority := low) : Neg (A s) := ⟨ArrayOps.unary .negate⟩

/-- Entrywise absolute value. -/
def abs (a : A s) : A s := ArrayOps.unary .abs a
/-- Entrywise square root (`0` for negative entries). -/
def sqrt (a : A s) : A s := ArrayOps.unary .sqrt a
/-- Entrywise exponential. -/
def exp (a : A s) : A s := ArrayOps.unary .exponential a
/-- Entrywise sign: `-1`, `0` or `1`. -/
def sign (a : A s) : A s := ArrayOps.unary .sign a

/-- Copies of `a` along new leading dimensions `p`. -/
def broadcast (p : Shape) (a : A s) : A (p ++ s) := ArrayOps.broadcast p a

/-- A scalar times a tensor. -/
def scale (c : A []) (a : A s) : A s := (List.append_nil s ▸ broadcast s c : A s) * a

instance (priority := low) : HSMul (A []) (A s) (A s) := ⟨scale⟩

/-- Contraction of the trailing dimensions `k` of `a` with the leading dimensions `k` of `b`. -/
def contract (m k n : Shape) (a : A (m ++ k)) (b : A (k ++ n)) : A (m ++ n) :=
  ArrayOps.contract m k n a b

/-- The matrix product. -/
def matmul (a : A [m, k]) (b : A [k, n]) : A [m, n] := contract [m] [k] [n] a b
/-- A matrix times a vector. -/
def mulVec (a : A [m, n]) (v : A [n]) : A [m] := contract [m] [n] [] a v
/-- The dot product of two vectors. -/
def dot (v w : A [n]) : A [] := contract [] [n] [] v w

/-- The transpose of a matrix. -/
def transpose (a : A [m, n]) : A [n, m] := ArrayOps.transpose [m] [n] a

/-- The sum over the trailing dimensions `t`. -/
def sumLast (s t : Shape) (a : A (s ++ t)) : A s := ArrayOps.sumLast s t a
/-- The sum of all entries. -/
def sum (a : A s) : A [] := sumLast [] s a

/-- The same entries, in row-major order, in shape `t`. -/
def reshape (t : Shape) (a : A s) (h : s.size = t.size := by decide) : A t := ArrayOps.reshape t h a

/-- `share v fun y => body`: compute `v` once, and use it as `y` in `body`. -/
def share (v : A t) (body : A t → A s) : A s := ArrayOps.share v body

/-- `loop n init fun i x => step`, JAX's `fori_loop`: from `init`, `step` for
`i = 0, …, n - 1`, where `x` is the current state. One StableHLO loop however large `n` is. -/
def loop (n : ℕ) (init : A s) (body : @ArrayOps.Ctr A _ → A s → A s) : A s := ArrayOps.loop n init body

/-- `grad @f x c₁ … cₙ`: the gradient of the scalar program `f` in its first argument, at `x`, with
its other arguments `c₁ … cₙ` held fixed, computed by reverse-mode differentiation (JAX's
`grad(f)(x, c₁, …, cₙ)`). Where every operation of `f` is differentiable at its inputs, it is
Mathlib's gradient (`grad_value`). `f` must be made of operations (no `share` or loops yet);
otherwise compiling a program that uses its gradient fails. -/
def grad {F : (Shape → Type) → Type} {cs : List Shape} [Traceable (F Tracer) (s :: cs) []]
    (f : ∀ {B : Shape → Type} [ArrayOps B], F B) (x : A s) : ArraysFn A cs (A s) :=
  ArraysFn.curry cs fun xs => ArrayOps.grad (trace (f (B := Tracer))) (x, xs)

/-- `a[i]`: entry `i` of the array `a`, at a loop counter (clamped to the array). -/
instance : GetElem (A (n :: s)) (@ArrayOps.Ctr A _) (A s) (fun _ _ => True) :=
  ⟨fun a i _ => ArrayOps.index a i⟩

end Arr

end Axle
