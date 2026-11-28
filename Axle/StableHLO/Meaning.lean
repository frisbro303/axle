import Axle.StableHLO.Op

/-! # What each operation means

`Op.meaning` gives each operation's exact result on real tensors. The meanings are stated in
Mathlib's own terms (`Matrix` product, `*ᵥ`, `⬝ᵥ`, `ᵀ`, `∑`), so the bridge lemmas below, which
the reader's generated proofs use, hold by definition. -/

namespace Axle

open scoped Matrix

/-- What an entrywise function of one argument computes. -/
noncomputable def UnOp.eval : UnOp → ℝ → ℝ
  | .neg, x => -x
  | .abs, x => |x|
  | .sqrt, x => Real.sqrt x
  | .exp, x => Real.exp x

/-- What an entrywise function of two arguments computes. -/
noncomputable def BinOp.eval : BinOp → ℝ → ℝ → ℝ
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y
  | .div, x, y => x / y

/-- **What an operation means**: its exact result on exact inputs. -/
noncomputable def Op.meaning : {ins outs : List Shape} → Op ins outs → Values ins → Values outs
  | _, _, .const _ c, _ => (fun _ => (c : ℝ), ())
  | _, _, .identity _, _ => (Value.ofMatrix 1, ())
  | _, _, .unary f _, v => (fun i => f.eval (v.1 i), ())
  | _, _, .binary f _, v => (fun i => f.eval (v.1 i) (v.2.1 i), ())
  | _, _, .scale _, v => (fun i => v.1.toReal * v.2.1 i, ())
  | _, _, .matmul .., v => (Value.ofMatrix (v.1.toMatrix * v.2.1.toMatrix), ())
  | _, _, .mulVec .., v => (Value.ofVec (v.1.toMatrix *ᵥ v.2.1.toVec), ())
  | _, _, .dot _, v => (Value.ofReal (v.1.toVec ⬝ᵥ v.2.1.toVec), ())
  | _, _, .transpose .., v => (Value.ofMatrix v.1.toMatrixᵀ, ())
  | _, _, .sum _, v => (Value.ofReal (∑ i, v.1.toVec i), ())

/-! ## Bridges to Mathlib

Each operation's result, read as a Mathlib object, is the Mathlib operation on its inputs. -/

section Bridges

variable {m k n : ℕ}

@[simp] theorem Op.meaning_identity :
    (Op.meaning (.identity n) ()).1.toMatrix = 1 := rfl

@[simp] theorem Op.meaning_matmul (a : Value [m, k]) (b : Value [k, n]) :
    (Op.meaning (.matmul m k n) (a, b, ())).1.toMatrix = a.toMatrix * b.toMatrix := rfl

@[simp] theorem Op.meaning_mulVec (a : Value [m, n]) (v : Value [n]) :
    (Op.meaning (.mulVec m n) (a, v, ())).1.toVec = a.toMatrix *ᵥ v.toVec := rfl

@[simp] theorem Op.meaning_dot (v w : Value [n]) :
    (Op.meaning (.dot n) (v, w, ())).1.toReal = v.toVec ⬝ᵥ w.toVec := rfl

@[simp] theorem Op.meaning_transpose (a : Value [m, n]) :
    (Op.meaning (.transpose m n) (a, ())).1.toMatrix = a.toMatrixᵀ := rfl

@[simp] theorem Op.meaning_sum (v : Value [n]) :
    (Op.meaning (.sum n) (v, ())).1.toReal = ∑ i, v.toVec i := rfl

@[simp] theorem Op.meaning_const_real (c : ℚ) :
    (Op.meaning (.const [] c) ()).1.toReal = c := rfl

@[simp] theorem Op.meaning_binary_real (f : BinOp) (x y : Value []) :
    (Op.meaning (.binary f []) (x, y, ())).1.toReal = f.eval x.toReal y.toReal := rfl

@[simp] theorem Op.meaning_unary_real (f : UnOp) (x : Value []) :
    (Op.meaning (.unary f []) (x, ())).1.toReal = f.eval x.toReal := rfl

@[simp] theorem Op.meaning_add_vec (v w : Value [n]) :
    (Op.meaning (.binary .add [n]) (v, w, ())).1.toVec = v.toVec + w.toVec := rfl

@[simp] theorem Op.meaning_sub_vec (v w : Value [n]) :
    (Op.meaning (.binary .sub [n]) (v, w, ())).1.toVec = v.toVec - w.toVec := rfl

@[simp] theorem Op.meaning_neg_vec (v : Value [n]) :
    (Op.meaning (.unary .neg [n]) (v, ())).1.toVec = -v.toVec := rfl

@[simp] theorem Op.meaning_scale_vec (c : Value []) (v : Value [n]) :
    (Op.meaning (.scale [n]) (c, v, ())).1.toVec = c.toReal • v.toVec := rfl

@[simp] theorem Op.meaning_add_mat (a b : Value [m, n]) :
    (Op.meaning (.binary .add [m, n]) (a, b, ())).1.toMatrix = a.toMatrix + b.toMatrix := rfl

@[simp] theorem Op.meaning_sub_mat (a b : Value [m, n]) :
    (Op.meaning (.binary .sub [m, n]) (a, b, ())).1.toMatrix = a.toMatrix - b.toMatrix := rfl

@[simp] theorem Op.meaning_neg_mat (a : Value [m, n]) :
    (Op.meaning (.unary .neg [m, n]) (a, ())).1.toMatrix = -a.toMatrix := rfl

@[simp] theorem Op.meaning_scale_mat (c : Value []) (a : Value [m, n]) :
    (Op.meaning (.scale [m, n]) (c, a, ())).1.toMatrix = c.toReal • a.toMatrix := rfl

end Bridges

end Axle
