import Axle.Trace.Value
import Axle.Trace.Grad

open scoped Matrix

/-! # Values as Mathlib's types

`Value.view` reads a tensor value as a curried function: a real number at shape `[]`, a vector
`Fin n → ℝ` at `[n]`, and a Mathlib matrix at `[m, n]` (a `Matrix (Fin m) (Fin n) ℝ` is a function
`Fin m → Fin n → ℝ`). The reifier turns a Mathlib function into a traced program and proves, with
one lemma of this file per construct it recognizes, that the traced program's value, viewed this
way, is the Mathlib term. -/

namespace Axle

open StableHLO

/-- A tensor of shape `s` as a curried function: `ℝ`, `Fin n → ℝ`, `Fin m → Fin n → ℝ`, … -/
@[reducible] def View : Shape → Type
  | [] => ℝ
  | n :: s => Fin n → View s

/-- A value as a curried function. -/
def Value.view : {s : Shape} → Value s → View s
  | [], v => v ()
  | _ :: _, v => fun i => Value.view fun is => v (i, is)

/-- A curried function as a value. -/
def Value.ofView : {s : Shape} → View s → Value s
  | [], x => fun _ => x
  | _ :: _, x => fun i => Value.ofView (x i.1) i.2

theorem Value.ofView_view : {s : Shape} → (v : Value s) → Value.ofView (Value.view v) = v
  | [], _ => rfl
  | _ :: s, v => by
    funext i
    exact congrFun (Value.ofView_view (s := s) fun is => v (i.1, is)) i.2

/-- A function of reals at each position. -/
def View.map (f : ℝ → ℝ) : {s : Shape} → View s → View s
  | [], x => f x
  | _ :: _, x => fun i => View.map f (x i)

/-- A function of two reals at each position. -/
def View.zip (f : ℝ → ℝ → ℝ) : {s : Shape} → View s → View s → View s
  | [], x, y => f x y
  | _ :: _, x, y => fun i => View.zip f (x i) (y i)

/-- Every entry `c`. -/
def View.const (c : ℝ) : (s : Shape) → View s
  | [] => c
  | _ :: s => fun _ => View.const c s

theorem view_map (f : ℝ → ℝ) : {s : Shape} → (v : Value s) →
    Value.view (fun i => f (v i)) = View.map f (Value.view v)
  | [], _ => rfl
  | _ :: s, v => funext fun i => view_map f (s := s) fun is => v (i, is)

theorem view_zip (f : ℝ → ℝ → ℝ) : {s : Shape} → (v w : Value s) →
    Value.view (fun i => f (v i) (w i)) = View.zip f (Value.view v) (Value.view w)
  | [], _, _ => rfl
  | _ :: s, v, w => funext fun i => view_zip f (s := s) (fun is => v (i, is)) fun is => w (i, is)

theorem view_const (c : ℝ) : (s : Shape) → Value.view (fun _ : Index s => c) = View.const c s
  | [] => rfl
  | _ :: s => funext fun _ => view_const c s

namespace Reify

/-! ## The traced programs the reifier builds -/

/-- An entrywise function of one tensor. -/
def un (s : Shape) (f : UnaryFn) (a : Expr s) : Expr s := Expr.un f a
/-- An entrywise function of two tensors. -/
def bin (s : Shape) (f : BinaryFn) (a b : Expr s) : Expr s := Expr.bin f a b
/-- The number `q`. -/
def cst (q : ℚ) : Expr [] := Expr.cst [] q
/-- A number, at every position of a vector. -/
def bc1 (n : ℕ) (a : Expr []) : Expr [n] := .op (.broadcast [n] []) (.cons a .nil)
/-- A number, at every position of a matrix. -/
def bc2 (m n : ℕ) (a : Expr []) : Expr [m, n] := .op (.broadcast [m, n] []) (.cons a .nil)
/-- A vector, as every row of a matrix. -/
def rows (m n : ℕ) (a : Expr [n]) : Expr [m, n] := .op (.broadcast [m] [n]) (.cons a .nil)
/-- A vector, as every column of a matrix. -/
def cols (m n : ℕ) (a : Expr [m]) : Expr [m, n] :=
  .op (.transpose [n] [m]) (.cons (.op (.broadcast [n] [m]) (.cons a .nil)) .nil)
/-- The transpose of a matrix. -/
def tr (m n : ℕ) (a : Expr [m, n]) : Expr [n, m] := .op (.transpose [m] [n]) (.cons a .nil)
/-- The matrix product. -/
def mm (m k n : ℕ) (a : Expr [m, k]) (b : Expr [k, n]) : Expr [m, n] :=
  .op (.contract [m] [k] [n]) (.cons a (.cons b .nil))
/-- A matrix times a vector. -/
def mv (m n : ℕ) (a : Expr [m, n]) (b : Expr [n]) : Expr [m] :=
  .op (.contract [m] [n] []) (.cons a (.cons b .nil))
/-- The dot product. -/
def dt (n : ℕ) (a b : Expr [n]) : Expr [] := .op (.contract [] [n] []) (.cons a (.cons b .nil))
/-- The identity matrix. -/
def eye (n : ℕ) : Expr [n, n] := .op (.eye n) .nil
/-- The sum of a vector. -/
def sum0 (n : ℕ) (a : Expr [n]) : Expr [] := .op (.sum [] [n]) (.cons a .nil)
/-- The sum of each row of a matrix. -/
def sum1 (m n : ℕ) (a : Expr [m, n]) : Expr [m] := .op (.sum [m] [n]) (.cons a .nil)

variable (ρ : NEnv)

/-! ## Entrywise operations, at every shape -/

theorem unary_view {s : Shape} (f : UnaryFn) (a : Expr s) (A : View s) (ha : (a.eval ρ).view = A) :
    ((un s f a).eval ρ).view = View.map f.eval A := by
  rw [← ha]; exact view_map f.eval (a.eval ρ)

theorem binary_view {s : Shape} (f : BinaryFn) (a b : Expr s) (A B : View s)
    (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = B) :
    ((bin s f a b).eval ρ).view = View.zip f.eval A B := by
  rw [← ha, ← hb]; exact view_zip f.eval (a.eval ρ) (b.eval ρ)

theorem square_dup_view {s : Shape} (a : Expr s) (A : View s) (ha : (a.eval ρ).view = A) :
    ((bin s .multiply a a).eval ρ).view = View.map (· ^ 2) A := by
  rw [← ha]
  have : (bin s .multiply a a).eval ρ = fun i => (a.eval ρ i) ^ 2 := by
    funext i; simp [bin, Expr.bin, Expr.eval, Exprs.eval, FOp.meaning, BinaryFn.eval, _root_.sq]
  rw [this]; exact view_map (· ^ 2) (a.eval ρ)

/-- `a ^ 2`: `a` computed once, named `k`, and multiplied by itself. -/
def sq (s : Shape) (k : Ident) (a : Expr s) : Expr s :=
  Expr.share k a (bin s .multiply (Expr.arg k) (Expr.arg k))

theorem square_view {s : Shape} (k : Ident) (a : Expr s) (A : View s) (ha : (a.eval ρ).view = A) :
    ((sq s k a).eval ρ).view = View.map (· ^ 2) A := by
  rw [← ha]
  have : (sq s k a).eval ρ = fun i => (a.eval ρ i) ^ 2 := by
    funext i
    simp [sq, bin, Expr.bin, Expr.eval, Exprs.eval, FOp.meaning, BinaryFn.eval, NEnv.set, _root_.sq]
  rw [this]; exact view_map (· ^ 2) (a.eval ρ)

theorem cst_zero : ((cst 0).eval ρ).view = (0 : ℝ) := by
  show ((0 : ℚ) : ℝ) = 0; simp

theorem cst_one : ((cst 1).eval ρ).view = (1 : ℝ) := by
  show ((1 : ℚ) : ℝ) = 1; simp

theorem cst_nat (n : ℕ) [n.AtLeastTwo] :
    ((cst (OfNat.ofNat n : ℚ)).eval ρ).view = (OfNat.ofNat n : ℝ) := by
  show ((OfNat.ofNat n : ℚ) : ℝ) = OfNat.ofNat n; exact Rat.cast_ofNat n

theorem cst_sci (m : ℕ) (b : Bool) (e : ℕ) :
    ((cst (OfScientific.ofScientific m b e : ℚ)).eval ρ).view = (OfScientific.ofScientific m b e : ℝ) :=
  Rat.cast_ofScientific m b e

/-! ## Broadcasting into index contexts -/

theorem bc1_view {n : ℕ} (a : Expr []) (x : ℝ) (ha : (a.eval ρ).view = x) :
    ((bc1 n a).eval ρ).view = fun _ : Fin n => x := by
  rw [← ha]; rfl

theorem bc2_view {m n : ℕ} (a : Expr []) (x : ℝ) (ha : (a.eval ρ).view = x) :
    ((bc2 m n a).eval ρ).view =
      fun (_ : Fin m) (_ : Fin n) => x := by
  rw [← ha]; rfl

theorem rows_view {m n : ℕ} (a : Expr [n]) (V : Fin n → ℝ) (ha : (a.eval ρ).view = V) :
    ((rows m n a).eval ρ).view =
      fun (_ : Fin m) (j : Fin n) => V j := by
  rw [← ha]; rfl

theorem cols_view {m n : ℕ} (a : Expr [m]) (V : Fin m → ℝ) (ha : (a.eval ρ).view = V) :
    ((cols m n a).eval ρ).view =
      fun (i : Fin m) (_ : Fin n) => V i := by
  rw [← ha]; rfl

/-! ## Matrices and vectors -/

theorem transpose_view {m n : ℕ} (a : Expr [m, n]) (A : Matrix (Fin m) (Fin n) ℝ)
    (ha : (a.eval ρ).view = A) :
    ((tr m n a).eval ρ).view = Aᵀ := by
  rw [← ha]; rfl

theorem matmul_view {m k n : ℕ} (a : Expr [m, k]) (b : Expr [k, n]) (A : Matrix (Fin m) (Fin k) ℝ)
    (B : Matrix (Fin k) (Fin n) ℝ) (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = B) :
    ((mm m k n a b).eval ρ).view =
      A * B := by
  have ha' : (a.eval ρ).toMatrix = A := ha
  have hb' : (b.eval ρ).toMatrix = B := hb
  have := toMatrix_matmul (a.eval ρ) (b.eval ρ)
  rw [ha', hb'] at this
  exact this

theorem mulVec_view {m n : ℕ} (a : Expr [m, n]) (b : Expr [n]) (A : Matrix (Fin m) (Fin n) ℝ)
    (V : Fin n → ℝ) (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = V) :
    ((mv m n a b).eval ρ).view =
      A.mulVec V := by
  have ha' : (a.eval ρ).toMatrix = A := ha
  have hb' : (b.eval ρ).toVec = V := hb
  have := toVec_mulVec (a.eval ρ) (b.eval ρ)
  rw [ha', hb'] at this
  exact this

theorem dot_view {n : ℕ} (a b : Expr [n]) (V W : Fin n → ℝ) (ha : (a.eval ρ).view = V)
    (hb : (b.eval ρ).view = W) :
    ((dt n a b).eval ρ).view =
      dotProduct V W := by
  have ha' : (a.eval ρ).toVec = V := ha
  have hb' : (b.eval ρ).toVec = W := hb
  have := toReal_dot (a.eval ρ) (b.eval ρ)
  rw [ha', hb'] at this
  exact this

theorem eye_view (n : ℕ) :
    ((Reify.eye n).eval ρ).view = (1 : Matrix (Fin n) (Fin n) ℝ) :=
  toMatrix_eye

theorem sum0_view {n : ℕ} (a : Expr [n]) (V : Fin n → ℝ) (ha : (a.eval ρ).view = V) :
    ((sum0 n a).eval ρ).view = ∑ j, V j := by
  rw [← ha]
  show sumIdx (fun j : Index [n] => a.eval ρ (Index.append (s := []) [n] () j)) = _
  rw [sumIdx_eq, Index.sum_vector]
  rfl

theorem sum1_view {m n : ℕ} (a : Expr [m, n]) (A : Fin m → Fin n → ℝ) (ha : (a.eval ρ).view = A) :
    ((sum1 m n a).eval ρ).view = fun i => ∑ j, A i j := by
  rw [← ha]
  funext i
  show sumIdx (fun j : Index [n] => a.eval ρ (Index.append (s := [m]) [n] ((i, ()) : Index [m]) j)) = _
  rw [sumIdx_eq, Index.sum_vector]
  rfl

/-! ## Loops -/

theorem foldl_hom {α β : Type} (v : α → β) : {n : ℕ} → (G : α → Fin n → α) → (F : β → Fin n → β) →
    (∀ a i, v (G a i) = F (v a) i) → ∀ a, v (Fin.foldl n G a) = Fin.foldl n F (v a)
  | 0, _, _, _, _ => by simp [Fin.foldl_zero]
  | _ + 1, G, F, h, a => by
    rw [Fin.foldl_succ, Fin.foldl_succ, ← h]
    exact foldl_hom v (fun x i => G x i.succ) (fun x i => F x i.succ) (fun a i => h a i.succ) _

theorem foldl_iterate {β : Type} : (n : ℕ) → (f : β → β) → (x : β) →
    Fin.foldl n (fun x _ => f x) x = f^[n] x
  | 0, _, _ => rfl
  | n + 1, f, x => by rw [Fin.foldl_succ, foldl_iterate n, Function.iterate_succ_apply]

theorem loop_view {s : Shape} (n : ℕ) (k : Ident) (init step : Expr s) (X : View s)
    (F : View s → Fin n → View s) (hinit : (init.eval ρ).view = X)
    (hstep : ∀ (u : Value s) (i : Fin n), (step.eval ((ρ.setCtr k i).set s k u)).view = F u.view i) :
    ((Expr.loop n k init step).eval ρ).view = Fin.foldl n F X := by
  show (foldLoop n (fun M i => step.eval ((ρ.setCtr k i).set s k M)) (init.eval ρ)).view = _
  rw [foldLoop_eq, ← hinit]
  exact foldl_hom Value.view _ _ hstep _

theorem iterate_view {s : Shape} (n : ℕ) (k : Ident) (init step : Expr s) (X : View s)
    (f : View s → View s) (hinit : (init.eval ρ).view = X)
    (hstep : ∀ (u : Value s) (i : Fin n), (step.eval ((ρ.setCtr k i).set s k u)).view = f u.view) :
    ((Expr.loop n k init step).eval ρ).view = f^[n] X := by
  rw [loop_view ρ n k init step X (fun x _ => f x) hinit hstep, foldl_iterate]

theorem index_view {m : ℕ} {s : Shape} (a : Expr (m :: s)) (k : Ident) (A : Fin m → View s)
    (i : Fin m) (ha : (a.eval ρ).view = A) (hk : ρ.ctr k = i) :
    ((Expr.index a k).eval ρ).view = A i := by
  rw [← ha]
  show Value.view (fun j => if h : 0 < m then a.eval ρ (clampIndex m h (ρ.ctr k), j) else 0) =
    Value.view (fun j => a.eval ρ (i, j))
  congr 1
  funext j
  rw [dite_cond_eq_true (eq_true (Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt)), hk, clampIndex_fin]

/-! ## Names -/

theorem share_view {s t : Shape} (b : Ident) (v : Expr t) (body : Expr s) (X : View s)
    (h : (body.eval (ρ.set t b (v.eval ρ))).view = X) : ((Expr.share b v body).eval ρ).view = X :=
  h

end Reify

end Axle
