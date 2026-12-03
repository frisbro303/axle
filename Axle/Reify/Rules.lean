import Mathlib.Data.Matrix.Mul
import Axle.Program.Program
import Axle.Program.Vmap

open scoped Matrix

/-! # The rules of the reifier

The reifier (`Axle/Reify/`) builds a program from a Mathlib function, one rule per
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
def unary {Γ : Ctx} (s : Shape) (f : UnaryFn) (a : Expr Γ s) : Expr Γ s := Expr.un f a
/-- An entrywise function of two tensors. -/
def binary {Γ : Ctx} (s : Shape) (f : BinaryFn) (a b : Expr Γ s) : Expr Γ s := Expr.bin f a b
/-- The number `q`. -/
def number {Γ : Ctx} (q : ℚ) : Expr Γ [] := Expr.cst [] q
/-- A vector, as every column of a matrix. -/
def columns {Γ : Ctx} (m n : ℕ) (a : Expr Γ [m]) : Expr Γ [m, n] :=
  .op (.transpose [] [n] [m]) (.cons (.op (.broadcast [n] [m]) (.cons a .nil)) .nil)
/-- The transpose of a matrix. -/
def transpose {Γ : Ctx} (m n : ℕ) (a : Expr Γ [m, n]) : Expr Γ [n, m] := .op (.transpose [] [m] [n]) (.cons a .nil)
/-- The matrix product. -/
def matmul {Γ : Ctx} (m k n : ℕ) (a : Expr Γ [m, k]) (b : Expr Γ [k, n]) : Expr Γ [m, n] :=
  .op (.contract [] [m] [k] [n] false false) (.cons a (.cons b .nil))
/-- The matrix product of `A`, `B` or their transposes, as `lt` and `rt` say, without transposing
either: `a` is `A`, of shape `[k, m]` with `lt`, and `b` is `B`, of shape `[n, k]` with `rt`. -/
def matmulT {Γ : Ctx} (m k n : ℕ) (lt rt : Bool) (a : Expr Γ (Shape.blocks lt [m] [k]))
    (b : Expr Γ (Shape.blocks rt [k] [n])) : Expr Γ [m, n] :=
  .op (.contract [] [m] [k] [n] lt rt) (.cons a (.cons b .nil))
/-- A transposed matrix times a vector, without transposing the matrix. -/
def mulVecT {Γ : Ctx} (m n : ℕ) (a : Expr Γ [n, m]) (b : Expr Γ [n]) : Expr Γ [m] :=
  .op (.contract [] [m] [n] [] true false) (.cons a (.cons b .nil))
/-- A matrix times a vector. -/
def mulVec {Γ : Ctx} (m n : ℕ) (a : Expr Γ [m, n]) (b : Expr Γ [n]) : Expr Γ [m] :=
  .op (.contract [] [m] [n] [] false false) (.cons a (.cons b .nil))
/-- The dot product. -/
def dot {Γ : Ctx} (n : ℕ) (a b : Expr Γ [n]) : Expr Γ [] := .op (.contract [] [] [n] [] false false) (.cons a (.cons b .nil))
/-- The identity matrix. -/
def eye {Γ : Ctx} (n : ℕ) : Expr Γ [n, n] := .op (.eye n) .nil
variable {Γ : Ctx} (ρ : Env Γ)

/-! ## Entrywise operations, at every shape -/

theorem unary_view {s : Shape} (f : UnaryFn) (a : Expr Γ s) (A : View s) (ha : (a.eval ρ).view = A) :
    ((unary s f a).eval ρ).view = View.map f.eval A := by
  rw [← ha]; exact view_map f.eval (a.eval ρ)

theorem binary_view {s : Shape} (f : BinaryFn) (a b : Expr Γ s) (A B : View s)
    (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = B) :
    ((binary s f a b).eval ρ).view = View.zip f.eval A B := by
  rw [← ha, ← hb]; exact view_zip f.eval (a.eval ρ) (b.eval ρ)

/-- `a ^ 2`: `a` computed once, as the innermost variable, and multiplied by itself. -/
def square {Γ : Ctx} (s : Shape) (a : Expr Γ s) : Expr Γ s :=
  Expr.share a (binary s .multiply (Expr.var .here) (Expr.var .here))

theorem square_view {s : Shape} (a : Expr Γ s) (A : View s) (ha : (a.eval ρ).view = A) :
    ((square s a).eval ρ).view = View.map (· ^ 2) A := by
  rw [← ha]
  have : (square s a).eval ρ = fun i => (a.eval ρ i) ^ 2 := by
    funext i
    simp [square, binary, Expr.bin, Expr.eval, Exprs.eval, FOp.meaning, BinaryFn.eval, Idx.get, _root_.sq]
  rw [this]; exact view_map (· ^ 2) (a.eval ρ)

theorem number_zero : ((number 0).eval ρ).view = (0 : ℝ) := by
  show ((0 : ℚ) : ℝ) = 0; simp

theorem number_one : ((number 1).eval ρ).view = (1 : ℝ) := by
  show ((1 : ℚ) : ℝ) = 1; simp

theorem number_nat (n : ℕ) [n.AtLeastTwo] :
    ((number (OfNat.ofNat n : ℚ)).eval ρ).view = (OfNat.ofNat n : ℝ) := by
  show ((OfNat.ofNat n : ℚ) : ℝ) = OfNat.ofNat n; exact Rat.cast_ofNat n

theorem number_sci (m : ℕ) (b : Bool) (e : ℕ) :
    ((number (OfScientific.ofScientific m b e : ℚ)).eval ρ).view = (OfScientific.ofScientific m b e : ℝ) :=
  Rat.cast_ofScientific m b e

/-! ## Broadcasting into index contexts -/

theorem columns_view {m n : ℕ} (a : Expr Γ [m]) (V : Fin m → ℝ) (ha : (a.eval ρ).view = V) :
    ((columns m n a).eval ρ).view =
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
def broadcastScalar {Γ : Ctx} (ds : Shape) (a : Expr Γ []) : Expr Γ (ds ++ []) := .op (.broadcast ds []) (.cons a .nil)

/-- A tensor repeated over new leading dimensions `p`. -/
def broadcast {Γ : Ctx} (p : Shape) {t : Shape} (a : Expr Γ t) : Expr Γ (p ++ t) := .op (.broadcast p t) (.cons a .nil)

/-- The sum over the last index of a tensor of shape `ds ++ [k]`. -/
def sumLast {Γ : Ctx} (ds : Shape) (k : ℕ) (a : Expr Γ (ds ++ [k])) : Expr Γ ds := .op (.sum ds [k]) (.cons a .nil)

theorem view_lift {t : Shape} : (p : Shape) → (v : Value t) →
    Value.view (fun i : Index (p ++ t) => v (Index.snd t i)) = View.lift p (Value.view v)
  | [], _ => rfl
  | _ :: p, v => funext fun _ => view_lift p v

theorem view_sumLast (k : ℕ) : {ds : Shape} → (v : Value (ds ++ [k])) →
    Value.view (fun i : Index ds => sumIdx fun j : Index [k] => v (Index.append [k] i j)) =
      View.sumLast k (Value.view v)
  | [], _ => (sumIdx_eq _).trans (Index.sum_vector _)
  | _ :: ds, v => funext fun i => view_sumLast k (ds := ds) fun is => v (i, is)

theorem broadcastScalar_view (ds : Shape) (a : Expr Γ []) (x : ℝ) (ha : (a.eval ρ).view = x) :
    ((broadcastScalar ds a).eval ρ).view = View.const x (ds ++ []) := by
  rw [← ha]
  exact view_const ((a.eval ρ) ()) (ds ++ [])

theorem broadcast_view (p : Shape) {t : Shape} (a : Expr Γ t) (A : View t) (ha : (a.eval ρ).view = A) :
    ((broadcast p a).eval ρ).view = View.lift p A := by
  rw [← ha]
  exact view_lift p (a.eval ρ)

theorem sumLast_view (ds : Shape) (k : ℕ) (a : Expr Γ (ds ++ [k])) (A : View (ds ++ [k]))
    (ha : (a.eval ρ).view = A) : ((sumLast ds k a).eval ρ).view = View.sumLast k A := by
  rw [← ha]
  exact view_sumLast k (a.eval ρ)

/-! ## Matrices and vectors -/

theorem transpose_view {m n : ℕ} (a : Expr Γ [m, n]) (A : Matrix (Fin m) (Fin n) ℝ)
    (ha : (a.eval ρ).view = A) :
    ((transpose m n a).eval ρ).view = Aᵀ := by
  rw [← ha]; rfl

theorem matmul_view {m k n : ℕ} (a : Expr Γ [m, k]) (b : Expr Γ [k, n]) (A : Matrix (Fin m) (Fin k) ℝ)
    (B : Matrix (Fin k) (Fin n) ℝ) (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = B) :
    ((matmul m k n a b).eval ρ).view =
      A * B := by
  rw [← ha, ← hb]
  funext i j
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem matmulTN_view {m k n : ℕ} (a : Expr Γ [k, m]) (b : Expr Γ [k, n])
    (A : Matrix (Fin k) (Fin m) ℝ) (B : Matrix (Fin k) (Fin n) ℝ) (ha : (a.eval ρ).view = A)
    (hb : (b.eval ρ).view = B) : ((matmulT m k n true false a b).eval ρ).view = Aᵀ * B := by
  rw [← ha, ← hb]
  funext i j
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem matmulNT_view {m k n : ℕ} (a : Expr Γ [m, k]) (b : Expr Γ [n, k])
    (A : Matrix (Fin m) (Fin k) ℝ) (B : Matrix (Fin n) (Fin k) ℝ) (ha : (a.eval ρ).view = A)
    (hb : (b.eval ρ).view = B) : ((matmulT m k n false true a b).eval ρ).view = A * Bᵀ := by
  rw [← ha, ← hb]
  funext i j
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem matmulTT_view {m k n : ℕ} (a : Expr Γ [k, m]) (b : Expr Γ [n, k])
    (A : Matrix (Fin k) (Fin m) ℝ) (B : Matrix (Fin n) (Fin k) ℝ) (ha : (a.eval ρ).view = A)
    (hb : (b.eval ρ).view = B) : ((matmulT m k n true true a b).eval ρ).view = Aᵀ * Bᵀ := by
  rw [← ha, ← hb]
  funext i j
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem mulVecT_view {m n : ℕ} (a : Expr Γ [n, m]) (b : Expr Γ [n]) (A : Matrix (Fin n) (Fin m) ℝ)
    (V : Fin n → ℝ) (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = V) :
    ((mulVecT m n a b).eval ρ).view = Aᵀ.mulVec V := by
  rw [← ha, ← hb]
  funext i
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem mulVec_view {m n : ℕ} (a : Expr Γ [m, n]) (b : Expr Γ [n]) (A : Matrix (Fin m) (Fin n) ℝ)
    (V : Fin n → ℝ) (ha : (a.eval ρ).view = A) (hb : (b.eval ρ).view = V) :
    ((mulVec m n a b).eval ρ).view =
      A.mulVec V := by
  rw [← ha, ← hb]
  funext i
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem dot_view {n : ℕ} (a b : Expr Γ [n]) (V W : Fin n → ℝ) (ha : (a.eval ρ).view = V)
    (hb : (b.eval ρ).view = W) :
    ((dot n a b).eval ρ).view =
      dotProduct V W := by
  rw [← ha, ← hb]
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem eye_view (n : ℕ) :
    ((Reify.eye n).eval ρ).view = (1 : Matrix (Fin n) (Fin n) ℝ) := by
  funext i j
  show (if i = j then (1 : ℝ) else 0) = (1 : Matrix (Fin n) (Fin n) ℝ) i j
  rw [Matrix.one_apply]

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
    (hF : ∀ v w, Value.view ((FOp.contract [] m k n false false).meaning (v, w, ())) =
      F (Value.view v) (Value.view w)) :
    (b : Shape) → (v : Value (b ++ (m ++ k))) → (w : Value (b ++ (k ++ n))) →
    Value.view ((FOp.contract b m k n false false).meaning (v, w, ())) =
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
def batchMatmul {Γ : Ctx} (b : Shape) (m k n : ℕ) (a : Expr Γ (b ++ [m, k])) (c : Expr Γ (b ++ [k, n])) :
    Expr Γ (b ++ [m, n]) :=
  .op (.contract b [m] [k] [n] false false) (.cons a (.cons c .nil))

/-- A batch of matrices times vectors. -/
def batchMulVec {Γ : Ctx} (b : Shape) (m n : ℕ) (a : Expr Γ (b ++ [m, n])) (c : Expr Γ (b ++ [n])) : Expr Γ (b ++ [m]) :=
  .op (.contract b [m] [n] [] false false) (.cons a (.cons c .nil))

/-- A batch of dot products. -/
def batchDot {Γ : Ctx} (b : Shape) (n : ℕ) (a c : Expr Γ (b ++ [n])) : Expr Γ (b ++ []) :=
  .op (.contract b [] [n] [] false false) (.cons a (.cons c .nil))

/-- A batch of transposed matrices. -/
def batchTranspose {Γ : Ctx} (b : Shape) (m n : ℕ) (a : Expr Γ (b ++ [m, n])) : Expr Γ (b ++ [n, m]) :=
  .op (.transpose b [m] [n]) (.cons a .nil)

theorem batchMatmul_view (b : Shape) {m k n : ℕ} (a : Expr Γ (b ++ [m, k])) (c : Expr Γ (b ++ [k, n]))
    (A : View (b ++ [m, k])) (C : View (b ++ [k, n])) (ha : (a.eval ρ).view = A)
    (hc : (c.eval ρ).view = C) :
    ((batchMatmul b m k n a c).eval ρ).view =
      View.batch2 (s := [m, k]) (t := [k, n]) (u := [m, n])
        (fun (X : Matrix (Fin m) (Fin k) ℝ) (Y : Matrix (Fin k) (Fin n) ℝ) => X * Y) b A C := by
  rw [← ha, ← hc]
  refine view_contract_batch (m := [m]) (k := [k]) (n := [n]) _ (fun v w => ?_) b _ _
  funext i j
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem batchMulVec_view (b : Shape) {m n : ℕ} (a : Expr Γ (b ++ [m, n])) (c : Expr Γ (b ++ [n]))
    (A : View (b ++ [m, n])) (V : View (b ++ [n])) (ha : (a.eval ρ).view = A)
    (hc : (c.eval ρ).view = V) :
    ((batchMulVec b m n a c).eval ρ).view =
      View.batch2 (s := [m, n]) (t := [n]) (u := [m])
        (fun (X : Matrix (Fin m) (Fin n) ℝ) (v : Fin n → ℝ) => X.mulVec v) b A V := by
  rw [← ha, ← hc]
  refine view_contract_batch (m := [m]) (k := [n]) (n := []) _ (fun v w => ?_) b _ _
  funext i
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem batchDot_view (b : Shape) {n : ℕ} (a c : Expr Γ (b ++ [n])) (V W : View (b ++ [n]))
    (ha : (a.eval ρ).view = V) (hc : (c.eval ρ).view = W) :
    ((batchDot b n a c).eval ρ).view =
      View.batch2 (s := [n]) (t := [n]) (u := []) (fun (x y : Fin n → ℝ) => dotProduct x y) b V W := by
  rw [← ha, ← hc]
  refine view_contract_batch (m := []) (k := [n]) (n := []) _ (fun v w => ?_) b _ _
  exact (sumIdx_eq _).trans (Index.sum_vector _)

theorem batchTranspose_view (b : Shape) {m n : ℕ} (a : Expr Γ (b ++ [m, n])) (A : View (b ++ [m, n]))
    (ha : (a.eval ρ).view = A) :
    ((batchTranspose b m n a).eval ρ).view =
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
def moveLast {Γ : Ctx} (b : Shape) (x : ℕ) (t : Shape) (a : Expr Γ (b ++ (x :: t))) : Expr Γ (b ++ (t ++ [x])) :=
  .op (.transpose b [x] t) (.cons a .nil)

theorem moveLast_view (b : Shape) (x : ℕ) (t : Shape) (a : Expr Γ (b ++ (x :: t)))
    (A : View (b ++ (x :: t))) (ha : (a.eval ρ).view = A) :
    ((moveLast b x t a).eval ρ).view = View.batch1 (View.rot t) b A := by
  rw [← ha]
  exact view_transpose_batch (s := [x]) (t := t) _ (view_rot t) b _

/-! ## Loops -/

theorem foldl_iterate {β : Type} : (n : ℕ) → (f : β → β) → (x : β) →
    Fin.foldl n (fun x _ => f x) x = f^[n] x
  | 0, _, _ => rfl
  | n + 1, f, x => by rw [Fin.foldl_succ, foldl_iterate n, Function.iterate_succ_apply]

theorem loop_view {s : Shape} (n : ℕ) (init : Expr Γ s) (step : Expr (.counter :: .tensor s :: Γ) s)
    (X : View s) (F : View s → Fin n → View s) (hinit : (init.eval ρ).view = X)
    (hstep : ∀ (u : Value s) (i : Fin n),
      (step.eval (((i : ℕ), u, ρ) : Env (.counter :: .tensor s :: Γ))).view = F u.view i) :
    ((Expr.loop n init step).eval ρ).view = Fin.foldl n F X := by
  show (foldLoop n (fun M i => step.eval (((i : ℕ), M, ρ) : Env (.counter :: .tensor s :: Γ)))
    (init.eval ρ)).view = _
  rw [foldLoop_eq, ← hinit]
  exact foldl_hom Value.view _ _ hstep _

theorem iterate_view {s : Shape} (n : ℕ) (init : Expr Γ s) (step : Expr (.counter :: .tensor s :: Γ) s)
    (X : View s) (f : View s → View s) (hinit : (init.eval ρ).view = X)
    (hstep : ∀ (u : Value s) (i : Fin n),
      (step.eval (((i : ℕ), u, ρ) : Env (.counter :: .tensor s :: Γ))).view = f u.view) :
    ((Expr.loop n init step).eval ρ).view = f^[n] X := by
  rw [loop_view ρ n init step X (fun x _ => f x) hinit hstep, foldl_iterate]

theorem index_view {m : ℕ} {s : Shape} (a : Expr Γ (m :: s)) (k : Idx Γ .counter) (A : Fin m → View s)
    (i : Fin m) (ha : (a.eval ρ).view = A) (hk : k.get ρ = i) :
    ((Expr.index a k).eval ρ).view = A i := by
  rw [← ha]
  show Value.view (fun j => if h : 0 < m then a.eval ρ (clampIndex m h (k.get ρ), j) else 0) =
    Value.view (fun j => a.eval ρ (i, j))
  congr 1
  funext j
  rw [dite_eq_left_of_eq_true (eq_true (Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt)), hk, clampIndex_fin]

/-! ## Shared values -/

theorem share_view {s t : Shape} (v : Expr Γ t) (body : Expr (.tensor t :: Γ) s) (X : View s)
    (h : (body.eval (v.eval ρ, ρ)).view = X) : ((Expr.share v body).eval ρ).view = X :=
  h

/-! ## Batches of programs -/

/-- A batched input, read in the environment of position `b` and viewed, is `T b`. -/
theorem slice_leaf {n : ℕ} {Γb : Ctx} (β : Batch n Γb Γ) {s : Shape} (x : Idx Γb (.tensor s))
    (x' : Idx Γ (.tensor (n :: s))) (hx : β.var x = Expr.var x') (V : Value (n :: s))
    (hval : x'.get ρ = V) (T : Fin n → View s) (hT : Value.view V = T) (b : Fin n) :
    Value.view (x.get (β.slice b ρ)) = T b := by
  rw [← hT]
  show Value.view (fun i => x.get (β.slice b ρ) i) = Value.view (fun i => V (b, i))
  congr 1
  funext i
  rw [← Batch.var_eval b β ρ x i, hx, ← hval]
  rfl

/-- **A batched program viewed is the function of the batch position** whose value at `b` is the
program in the environment of `b`. -/
theorem vmap_view {n : ℕ} {Γb : Ctx} (β : Batch n Γb Γ) {s : Shape} (e : Expr Γb s)
    (F : Fin n → View s) (hF : ∀ b, (e.eval (β.slice b ρ)).view = F b) :
    ((e.vmap β).eval ρ).view = F := by
  funext b
  show Value.view (fun i => (e.vmap β).eval ρ (b, i)) = F b
  rw [← hF b]
  congr 1
  funext i
  exact Expr.vmap_eval b β ρ e i

/-! ## The function a program is -/

/-! ## Bodies -/

theorem body_ret_nil : (Body.ret (Γ := Γ) .nil).eval ρ = () := rfl

theorem body_ret_cons {s : Shape} {ss : List Shape} (e : Expr Γ s) (es : Exprs Γ ss) (X : View s)
    (Reified : Values ss) (h : (e.eval ρ).view = X) (hs : (Body.ret es).eval ρ = Reified) :
    (Body.ret (.cons e es)).eval ρ = (Value.ofView X, Reified) := by
  show (e.eval ρ, (Body.ret es).eval ρ) = _
  rw [hs, ← h, Value.ofView_view]

theorem body_share {t : Shape} {outs : List Shape} (v : Expr Γ t) (b : Body (.tensor t :: Γ) outs)
    (Reified : Values outs) (h : b.eval (v.eval ρ, ρ) = Reified) : (Body.share v b).eval ρ = Reified :=
  h

/-! ## The function a program is -/

/-- From the reifier's proof, for every input `xs`, that the program's results are `B xs`: the
program means `B`. -/
theorem meaning_eq {ins outs : List Shape} (P : Program ins outs) (B : Values ins → Values outs)
    (h : ∀ xs, P.body.eval (inputEnv ins xs) = B xs) : P.meaning = ValueFn.curry ins B := by
  unfold Program.meaning
  congr 1
  funext xs
  exact h xs

end Reify

end Axle
