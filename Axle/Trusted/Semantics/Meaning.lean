import Axle.Trusted.StableHLO.Syntax
import Axle.Tensor.Shape

/-! # What StableHLO programs mean

The exact meaning of Axle's typed model of StableHLO: floats are real numbers, `i1` booleans and
`i32` integers, and each operation computes its result exactly. A loop of `n` steps means
`Fin.foldl n`.

This file holds definitions only, which Lean checks. That they match StableHLO is what is trusted.
Facts about them, which are proven, are in `Axle/Program/Meaning.lean`.

What is trusted: each operation's meaning (`Op.meaning`) is what the StableHLO specification says
it computes, over the real numbers, and XLA computes it, up to the rounding of each floating-point
operation. Where floats have no counterpart of the exact meaning, the meaning is Lean's:
`x / 0 = 0` and `√x = 0` for negative `x`, while XLA returns infinity or NaN. -/

namespace Axle.StableHLO

open scoped BigOperators

/-- The exact value of an entry of type `e`. -/
@[reducible] def ElemType.Val : ElemType → Type
  | .float _ => ℝ
  | .i1 => Bool
  | .i32 => ℤ

/-- The exact value of a tensor: an entry at each position. -/
abbrev TensorType.Val (t : TensorType) : Type := Index t.shape → t.elem.Val

/-- The exact values of several tensors. -/
def Vals : List TensorType → Type
  | [] => Unit
  | t :: ts => t.Val × Vals ts

/-- A value in front of others. -/
def Vals.cons {t : TensorType} {ts : List TensorType} (v : t.Val) (vs : Vals ts) : Vals (t :: ts) :=
  (v, vs)

/-- One value. -/
def Vals.single {t : TensorType} (v : t.Val) : Vals [t] := (v, ())

/-- Zero, false or `0`. -/
def ElemType.zero : (e : ElemType) → e.Val
  | .float _ => (0 : ℝ)
  | .i1 => false
  | .i32 => (0 : ℤ)

/-- The rational a float literal stands for. -/
noncomputable def FloatLit.val (x : FloatLit) : ℝ := (x.num : ℝ) / (x.den : ℝ)

/-- The value of a literal. -/
noncomputable def ElemType.litVal : (e : ElemType) → e.Lit → e.Val
  | .float _, x => x.val
  | .i1, b => b
  | .i32, z => z

/-- Coordinate `d` of a position. -/
def Index.coord : {s : Shape} → Index s → Fin s.length → ℕ
  | _ :: _, (a, _), ⟨0, _⟩ => a
  | _ :: _, (_, i), ⟨d + 1, h⟩ => Index.coord i ⟨d, Nat.lt_of_succ_lt_succ h⟩

/-- What an entrywise operation of one operand computes. -/
noncomputable def UnaryFn.eval : UnaryFn → ℝ → ℝ
  | .negate, x => -x
  | .abs, x => |x|
  | .sqrt, x => Real.sqrt x
  | .exponential, x => Real.exp x
  | .sign, x => (SignType.sign x : ℝ)

/-- What an entrywise operation of two operands computes. -/
noncomputable def BinaryFn.eval : BinaryFn → ℝ → ℝ → ℝ
  | .add, x, y => x + y
  | .subtract, x, y => x - y
  | .multiply, x, y => x * y
  | .divide, x, y => x / y

/-- What a reduction computes, from the initial value `z`. -/
noncomputable def ReduceFn.eval {ι : Type} [Fintype ι] : ReduceFn → ℝ → (ι → ℝ) → ℝ
  | .add, z, f => z + ∑ j, f j

/-- A comparison in a linear order. -/
noncomputable def CompareDir.evalIn {α : Type} [LinearOrder α] : CompareDir → α → α → Bool
  | .eq, a, b => decide (a = b)

/-- A comparison of entries of type `e` (booleans with `false < true`). -/
noncomputable def CompareDir.eval (d : CompareDir) : (e : ElemType) → e.Val → e.Val → Bool
  | .float _ => d.evalIn (α := ℝ)
  | .i1 => d.evalIn (α := Bool)
  | .i32 => d.evalIn (α := ℤ)

/-- A start index clamped to `0, …, n - 1`, as `dynamic_slice` clamps it. -/
def clampIndex (n : ℕ) (h : 0 < n) (z : ℤ) : Fin n := ⟨min z.toNat (n - 1), by omega⟩

/-- **What an operation means**: its exact result on exact operands. Each clause is the
specification's description of the operation, read over the real numbers, and is reviewed against
its section:

* `constant` ([spec](https://openxla.org/stablehlo/spec#constant)): every entry is the literal `c`.
* `iota` ([spec](https://openxla.org/stablehlo/spec#iota)): the entry at a position is its coordinate along `dim`, counting from
  zero.
* `unary` ([negate](https://openxla.org/stablehlo/spec#negate), [abs](https://openxla.org/stablehlo/spec#abs), [sqrt](https://openxla.org/stablehlo/spec#sqrt),
  [exponential](https://openxla.org/stablehlo/spec#exponential), [sign](https://openxla.org/stablehlo/spec#sign)): the function at each position.
* `binary` ([add](https://openxla.org/stablehlo/spec#add), [subtract](https://openxla.org/stablehlo/spec#subtract), [multiply](https://openxla.org/stablehlo/spec#multiply),
  [divide](https://openxla.org/stablehlo/spec#divide)): the function of the two entries at each position.
* `compare` ([spec](https://openxla.org/stablehlo/spec#compare)): at each position, whether the two entries compare as
  `comparison_direction` says.
* `select` ([spec](https://openxla.org/stablehlo/spec#select)): at each position, the entry of `on_true` where `pred` is true and
  of `on_false` where it is false.
* `broadcast` ([spec](https://openxla.org/stablehlo/spec#broadcast_in_dim)): `broadcast_in_dim` with `broadcast_dimensions` the
  trailing dimensions, so entry `[i, j]` of the result, for `i` in the new leading dimensions `s`,
  is entry `[j]` of the operand.
* `dotGeneral` ([spec](https://openxla.org/stablehlo/spec#dot_general)): with batch dimensions `b` leading in both operands and
  contracting dimensions `k`, entry `[p, i, j]` is the sum over `l` of `x[p, i, l] · y[p, l, j]`.
* `transpose` ([spec](https://openxla.org/stablehlo/spec#transpose)): the permutation that keeps `b` and swaps the blocks `s` and
  `t`, so entry `[p, j, i]` of the result is entry `[p, i, j]` of the operand.
* `reduce` ([spec](https://openxla.org/stablehlo/spec#reduce)): with `stablehlo.add` as the body, over the trailing dimensions
  `t`, entry `[i]` is the initial value plus the sum over `j` of `x[i, j]`.
* `dynamicSlice` ([spec](https://openxla.org/stablehlo/spec#dynamic_slice)): one slice along the leading dimension, at the start
  index clamped to `0, …, n - 1`, as the specification clamps start indices so that the slice fits.
* `reshape` ([spec](https://openxla.org/stablehlo/spec#reshape)): the same entries in row-major order, which the specification
  keeps. -/
noncomputable def Op.meaning : {ins : List TensorType} → {t : TensorType} → Op ins t → Vals ins →
    t.Val
  | _, _, .constant t c, _ => fun _ => t.elem.litVal c
  | _, _, .iota _ d, _ => fun i => (Index.coord i d : ℤ)
  | _, _, .unary f _ _, v => fun i => f.eval (v.1 i)
  | _, _, .binary f _ _, v => fun i => f.eval (v.1 i) (v.2.1 i)
  | _, _, .compare d t, v => fun i => d.eval t.elem (v.1 i) (v.2.1 i)
  | _, _, .select _, v => fun i => if v.1 i then v.2.1 i else v.2.2.1 i
  | _, _, .broadcast _ _ t, v => fun i => v.1 (Index.snd t i)
  | _, _, .dotGeneral _ _ m k n, v => fun i =>
    let r := Index.snd (m ++ n) i
    ∑ j : Index k, v.1 (Index.append (m ++ k) (Index.fst (m ++ n) i) (Index.append k (Index.fst n r) j)) *
      v.2.1 (Index.append (k ++ n) (Index.fst (m ++ n) i) (Index.append n j (Index.snd n r)))
  | _, _, .transpose _ _ s t, v => fun i =>
    let r := Index.snd (t ++ s) i
    v.1 (Index.append (s ++ t) (Index.fst (t ++ s) i) (Index.append t (Index.snd s r) (Index.fst s r)))
  | _, _, .reduce f _ _ t, v => fun i => f.eval (v.2.1 ()) fun j : Index t => v.1 (Index.append t i j)
  | _, _, .dynamicSlice e n _, v => fun i =>
    if h : 0 < n then v.1 (clampIndex n h (v.2.1 ()), i.2) else e.zero
  | _, _, .reshape t s h, v => fun i =>
    v.1 ((Index.equivFin t.shape).symm (Fin.cast h.symm (Index.equivFin s i)))

/-- The value of a variable. -/
def Var.get : {Γ : Scope} → {t : TensorType} → Var Γ t → Vals Γ → t.Val
  | _ :: _, _, .here, ρ => ρ.1
  | _ :: _, _, .there v, ρ => v.get ρ.2

/-- The values of operands. -/
def Args.get {Γ : Scope} (ρ : Vals Γ) : {ts : List TensorType} → Args Γ ts → Vals ts
  | [], .nil => ()
  | _ :: _, .cons v rest => (v.get ρ, rest.get ρ)

/-- New values in front of the scope's. -/
def Vals.append {Γ : Scope} : {ts : List TensorType} → Vals ts → Vals Γ → Vals (ts ++ Γ)
  | [], _, ρ => ρ
  | _ :: _, vs, ρ => (vs.1, Vals.append vs.2 ρ)

/-- The counter of step `k` of a loop. -/
def counter (k : ℕ) : TensorType.Val (.scalar .i32) := fun _ => (k : ℤ)

/-- **The meaning of a program.** -/
noncomputable def Prog.meaning : {Γ : Scope} → {r : List TensorType} → Prog Γ r → Vals Γ → Vals r
  | _, _, .ret xs, ρ => xs.get ρ
  | _, _, .op o xs body, ρ => body.meaning (Vals.cons (o.meaning (xs.get ρ)) ρ)
  | _, _, .loop n init step body, ρ =>
    body.meaning (Vals.append (Fin.foldl n (fun S k =>
      step.meaning (Vals.cons (counter k) (Vals.append S ρ))) (init.get ρ)) ρ)

/-- The meaning of a program in which each operation `o` means `sem o`: `Prog.meaning` is this with
`Op.meaning`. The axiom `spec_module` states what StableHLO's modules mean in these terms. -/
noncomputable def Prog.meaningWith (sem : ∀ {ins : List TensorType} {t : TensorType}, Op ins t → Vals ins → t.Val) :
    {Γ : Scope} → {r : List TensorType} → Prog Γ r → Vals Γ → Vals r
  | _, _, .ret xs, ρ => xs.get ρ
  | _, _, .op o xs body, ρ => body.meaningWith sem (Vals.cons (sem o (xs.get ρ)) ρ)
  | _, _, .loop n init step body, ρ =>
    body.meaningWith sem (Vals.append (Fin.foldl n (fun S k =>
      step.meaningWith sem (Vals.cons (counter k) (Vals.append S ρ))) (init.get ρ)) ρ)

end Axle.StableHLO
