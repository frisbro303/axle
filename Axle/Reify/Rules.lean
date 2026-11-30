import Axle.Program.Program
import Axle.Program.Vmap

open scoped Matrix

/-! # The rules of the reifier

The reifier (`Axle/Reify/Reify.lean`) builds a program from a Mathlib function, one rule per
construct. Each rule has a lemma here, proven once: the expression the rule builds, viewed as
Mathlib's types (`Value.view`), is the construct, given that the expressions for its arguments are
its arguments. The reifier assembles these lemmas into a proof that the program is the function,
which Lean's kernel checks; `meaning_eq` turns that proof into the statement `@[jit]` declares. -/

namespace Axle

open StableHLO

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

/-! ## The expressions the reifier builds -/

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
  .op (.transpose [] [n] [m]) (.cons (.op (.broadcast [n] [m]) (.cons a .nil)) .nil)
/-- The transpose of a matrix. -/
def tr (m n : ℕ) (a : Expr [m, n]) : Expr [n, m] := .op (.transpose [] [m] [n]) (.cons a .nil)
/-- The matrix product. -/
def mm (m k n : ℕ) (a : Expr [m, k]) (b : Expr [k, n]) : Expr [m, n] :=
  .op (.contract [] [m] [k] [n]) (.cons a (.cons b .nil))
/-- A matrix times a vector. -/
def mv (m n : ℕ) (a : Expr [m, n]) (b : Expr [n]) : Expr [m] :=
  .op (.contract [] [m] [n] []) (.cons a (.cons b .nil))
/-- The dot product. -/
def dt (n : ℕ) (a b : Expr [n]) : Expr [] := .op (.contract [] [] [n] []) (.cons a (.cons b .nil))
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

/-! ## Any rank -/

/-- A tensor of shape `t` repeated over new leading dimensions `p`. -/
def View.lift {t : Shape} : (p : Shape) → View t → View (p ++ t)
  | [], x => x
  | _ :: p, x => fun _ => View.lift p x

/-- The sum over the last index. -/
def View.sumLast (k : ℕ) : {ds : Shape} → View (ds ++ [k]) → View ds
  | [], f => ∑ j, f j
  | _ :: _, F => fun i => View.sumLast k (F i)

/-- A number at every position of a tensor of shape `ds`. -/
def bcAll (ds : Shape) (a : Expr []) : Expr (ds ++ []) := .op (.broadcast ds []) (.cons a .nil)

/-- A tensor repeated over new leading dimensions `p`. -/
def liftAll (p : Shape) {t : Shape} (a : Expr t) : Expr (p ++ t) := .op (.broadcast p t) (.cons a .nil)

/-- The sum over the last index of a tensor of shape `ds ++ [k]`. -/
def sumAll (ds : Shape) (k : ℕ) (a : Expr (ds ++ [k])) : Expr ds := .op (.sum ds [k]) (.cons a .nil)

theorem view_lift {t : Shape} : (p : Shape) → (v : Value t) →
    Value.view (fun i : Index (p ++ t) => v (Index.snd t i)) = View.lift p (Value.view v)
  | [], _ => rfl
  | _ :: p, v => funext fun _ => view_lift p v

theorem view_sumLast (k : ℕ) : {ds : Shape} → (v : Value (ds ++ [k])) →
    Value.view (fun i : Index ds => sumIdx fun j : Index [k] => v (Index.append [k] i j)) =
      View.sumLast k (Value.view v)
  | [], v => (sumIdx_eq _).trans (Index.sum_vector _)
  | _ :: ds, v => funext fun i => view_sumLast k (ds := ds) fun is => v (i, is)

theorem bcAll_view (ds : Shape) (a : Expr []) (x : ℝ) (ha : (a.eval ρ).view = x) :
    ((bcAll ds a).eval ρ).view = View.const x (ds ++ []) := by
  rw [← ha]
  exact view_const ((a.eval ρ) ()) (ds ++ [])

theorem liftAll_view (p : Shape) {t : Shape} (a : Expr t) (A : View t) (ha : (a.eval ρ).view = A) :
    ((liftAll p a).eval ρ).view = View.lift p A := by
  rw [← ha]
  exact view_lift p (a.eval ρ)

theorem sumAll_view (ds : Shape) (k : ℕ) (a : Expr (ds ++ [k])) (A : View (ds ++ [k]))
    (ha : (a.eval ρ).view = A) : ((sumAll ds k a).eval ρ).view = View.sumLast k A := by
  rw [← ha]
  exact view_sumLast k (a.eval ρ)

/-! ## Matrices and vectors -/

theorem transpose_view {m n : ℕ} (a : Expr [m, n]) (A : Matrix (Fin m) (Fin n) ℝ)
    (ha : (a.eval ρ).view = A) :
    ((tr m n a).eval ρ).view = Aᵀ := by
  rw [← ha]; rfl

theorem matmul_view {m k n : ℕ} (a : Expr [m, k]) (b : Expr [k, n]) (A : Matrix (Fin m) (Fin k) ℝ)
    (B : Matrix (Fin k) (Fin n) ℝ) (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = B) :
    ((mm m k n a b).eval ρ).view =
      A * B := by
  rw [← ha, ← hb]
  funext i j
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem mulVec_view {m n : ℕ} (a : Expr [m, n]) (b : Expr [n]) (A : Matrix (Fin m) (Fin n) ℝ)
    (V : Fin n → ℝ) (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = V) :
    ((mv m n a b).eval ρ).view =
      A.mulVec V := by
  rw [← ha, ← hb]
  funext i
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem dot_view {n : ℕ} (a b : Expr [n]) (V W : Fin n → ℝ) (ha : (a.eval ρ).view = V)
    (hb : (b.eval ρ).view = W) :
    ((dt n a b).eval ρ).view =
      dotProduct V W := by
  rw [← ha, ← hb]
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem eye_view (n : ℕ) :
    ((Reify.eye n).eval ρ).view = (1 : Matrix (Fin n) (Fin n) ℝ) := by
  funext i j
  show (if i = j then (1 : ℝ) else 0) = (1 : Matrix (Fin n) (Fin n) ℝ) i j
  rw [Matrix.one_apply]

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

/-! ## Batches

Inside `⊞ b => …`, an operation on tensors that depend on `b` is the same operation on each slice
along the leading dimensions. `View.batch1` and `View.batch2` apply a function to each slice, and
the operations of programs with batch dimensions (`FOp.contract b …`, `FOp.transpose b …`) compute
them. -/

/-- `f` applied to each slice along the leading dimensions `b`. -/
def View.batch1 {s u : Shape} (f : View s → View u) : (b : Shape) → View (b ++ s) → View (b ++ u)
  | [], x => f x
  | _ :: b, x => fun i => View.batch1 f b (x i)

/-- `f` applied to each pair of slices along the leading dimensions `b`. -/
def View.batch2 {s t u : Shape} (f : View s → View t → View u) :
    (b : Shape) → View (b ++ s) → View (b ++ t) → View (b ++ u)
  | [], x, y => f x y
  | _ :: b, x, y => fun i => View.batch2 f b (x i) (y i)

theorem view_contract_batch {m k n : Shape} (F : View (m ++ k) → View (k ++ n) → View (m ++ n))
    (hF : ∀ v w, Value.view ((FOp.contract [] m k n).meaning (v, w, ())) =
      F (Value.view v) (Value.view w)) :
    (b : Shape) → (v : Value (b ++ (m ++ k))) → (w : Value (b ++ (k ++ n))) →
    Value.view ((FOp.contract b m k n).meaning (v, w, ())) =
      View.batch2 F b (Value.view v) (Value.view w)
  | [], v, w => hF v w
  | _ :: b, v, w => funext fun i =>
    view_contract_batch F hF b (fun is => v (i, is)) (fun is => w (i, is))

theorem view_transpose_batch {s t : Shape} (F : View (s ++ t) → View (t ++ s))
    (hF : ∀ v, Value.view ((FOp.transpose [] s t).meaning (v, ())) = F (Value.view v)) :
    (b : Shape) → (v : Value (b ++ (s ++ t))) →
    Value.view ((FOp.transpose b s t).meaning (v, ())) = View.batch1 F b (Value.view v)
  | [], v => hF v
  | _ :: b, v => funext fun i => view_transpose_batch F hF b (fun is => v (i, is))

/-- A batch of matrix products. -/
def bmm (b : Shape) (m k n : ℕ) (a : Expr (b ++ [m, k])) (c : Expr (b ++ [k, n])) :
    Expr (b ++ [m, n]) :=
  .op (.contract b [m] [k] [n]) (.cons a (.cons c .nil))

/-- A batch of matrices times vectors. -/
def bmv (b : Shape) (m n : ℕ) (a : Expr (b ++ [m, n])) (c : Expr (b ++ [n])) : Expr (b ++ [m]) :=
  .op (.contract b [m] [n] []) (.cons a (.cons c .nil))

/-- A batch of dot products. -/
def bdt (b : Shape) (n : ℕ) (a c : Expr (b ++ [n])) : Expr (b ++ []) :=
  .op (.contract b [] [n] []) (.cons a (.cons c .nil))

/-- A batch of transposed matrices. -/
def btr (b : Shape) (m n : ℕ) (a : Expr (b ++ [m, n])) : Expr (b ++ [n, m]) :=
  .op (.transpose b [m] [n]) (.cons a .nil)

theorem bmm_view (b : Shape) {m k n : ℕ} (a : Expr (b ++ [m, k])) (c : Expr (b ++ [k, n]))
    (A : View (b ++ [m, k])) (C : View (b ++ [k, n])) (ha : (a.eval ρ).view = A)
    (hc : (c.eval ρ).view = C) :
    ((bmm b m k n a c).eval ρ).view =
      View.batch2 (s := [m, k]) (t := [k, n]) (u := [m, n])
        (fun (X : Matrix (Fin m) (Fin k) ℝ) (Y : Matrix (Fin k) (Fin n) ℝ) => X * Y) b A C := by
  rw [← ha, ← hc]
  refine view_contract_batch (m := [m]) (k := [k]) (n := [n]) _ (fun v w => ?_) b _ _
  funext i j
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem bmv_view (b : Shape) {m n : ℕ} (a : Expr (b ++ [m, n])) (c : Expr (b ++ [n]))
    (A : View (b ++ [m, n])) (V : View (b ++ [n])) (ha : (a.eval ρ).view = A)
    (hc : (c.eval ρ).view = V) :
    ((bmv b m n a c).eval ρ).view =
      View.batch2 (s := [m, n]) (t := [n]) (u := [m])
        (fun (X : Matrix (Fin m) (Fin n) ℝ) (v : Fin n → ℝ) => X.mulVec v) b A V := by
  rw [← ha, ← hc]
  refine view_contract_batch (m := [m]) (k := [n]) (n := []) _ (fun v w => ?_) b _ _
  funext i
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem bdt_view (b : Shape) {n : ℕ} (a c : Expr (b ++ [n])) (V W : View (b ++ [n]))
    (ha : (a.eval ρ).view = V) (hc : (c.eval ρ).view = W) :
    ((bdt b n a c).eval ρ).view =
      View.batch2 (s := [n]) (t := [n]) (u := []) (fun (x y : Fin n → ℝ) => dotProduct x y) b V W := by
  rw [← ha, ← hc]
  refine view_contract_batch (m := []) (k := [n]) (n := []) _ (fun v w => ?_) b _ _
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem btr_view (b : Shape) {m n : ℕ} (a : Expr (b ++ [m, n])) (A : View (b ++ [m, n]))
    (ha : (a.eval ρ).view = A) :
    ((btr b m n a).eval ρ).view =
      View.batch1 (s := [m, n]) (u := [n, m])
        (fun (X : Matrix (Fin m) (Fin n) ℝ) => Xᵀ) b A := by
  rw [← ha]
  exact view_transpose_batch (s := [m]) (t := [n]) _ (fun v => rfl) b _

/-- The first dimension moved to the end: entry `(j, i)` of `View.rot t A` is entry `(i, j)` of
`A`, for `i` along the first dimension `x` and `j` along `t`. -/
def View.rot {x : ℕ} : (t : Shape) → View (x :: t) → View (t ++ [x])
  | [], A => A
  | _ :: t, A => fun j => View.rot t (fun i => A i j)

theorem view_rot {x : ℕ} : (t : Shape) → (v : Value (x :: t)) →
    Value.view ((FOp.transpose [] [x] t).meaning (v, ())) = View.rot t (Value.view v)
  | [], _ => rfl
  | _ :: t, v => funext fun j => view_rot t (fun p => v (p.1, (j, p.2)))

/-- The dimension after `b` moved to the end. -/
def mvl (b : Shape) (x : ℕ) (t : Shape) (a : Expr (b ++ (x :: t))) : Expr (b ++ (t ++ [x])) :=
  .op (.transpose b [x] t) (.cons a .nil)

theorem mvl_view (b : Shape) (x : ℕ) (t : Shape) (a : Expr (b ++ (x :: t)))
    (A : View (b ++ (x :: t))) (ha : (a.eval ρ).view = A) :
    ((mvl b x t a).eval ρ).view = View.batch1 (View.rot t) b A := by
  rw [← ha]
  exact view_transpose_batch (s := [x]) (t := t) _ (view_rot t) b _

/-! ## Loops -/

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


/-! ## Batches of programs -/

/-- A batched input, read in the environment of position `b` and viewed, is `T b`. -/
theorem slice_leaf (n : ℕ) (B : List (Shape × Ident)) (s : Shape) (k : Ident) (V : Value (n :: s))
    (hmem : (s, k) ∈ B) (hval : ρ.val (n :: s) k = V) (T : Fin n → View s)
    (hT : Value.view V = T) (b : Fin n) : Value.view ((ρ.slice n B b).val s k) = T b := by
  show Value.view (if (s, k) ∈ B then _ else _) = T b
  rw [if_pos hmem, hval, ← hT]
  rfl

/-- **A batched program viewed is the function of the batch position** whose value at `b` is the
program in the environment of `b`. -/
theorem vmap_view (n : ℕ) (B : List (Shape × Ident)) {s : Shape} (e : Expr s)
    (hok : VmapOK n e = true) (F : Fin n → View s)
    (hF : ∀ b, (e.eval (ρ.slice n B b)).view = F b) : ((e.vmap n B).eval ρ).view = F := by
  funext b
  show Value.view (fun i => (e.vmap n B).eval ρ (b, i)) = F b
  rw [← hF b]
  congr 1
  funext i
  exact Expr.vmap_eval n b B ρ e hok i

/-! ## The function a program is -/

/-- From the reifier's proof, for every input `xs`, that the program's value viewed as Mathlib's
types is `B xs`: the program means `B`. -/
theorem meaning_eq {ins : List Shape} {out : Shape} (P : Program ins out)
    (B : Values ins → View out) (h : ∀ xs, (P.body.eval (inputEnv ins 0 xs)).view = B xs) :
    P.meaning = ValueFn.curry ins fun xs => Value.ofView (B xs) := by
  unfold Program.meaning
  congr 1
  funext xs
  rw [← h, Value.ofView_view]

end Reify

end Axle
