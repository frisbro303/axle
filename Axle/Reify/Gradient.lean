import Axle.Reify.Rules
import Axle.Reify.Notation
import Axle.Program.GradCorrect
import Axle.Program.Forward
import Axle.Program.Second
import Axle.Program.Anf
import Axle.Program.Simp

/-! # Gradients of reified functions

The reifier compiles `∇ f x` to the backward pass of `f`'s expression (`back`), which computes
Mathlib's gradient wherever every operation is differentiable at its inputs (`back_gradient`).
Every operation is differentiable everywhere except `|x|` and `Real.sqrt x` where `x = 0`, and
`x / y` where `y = 0`. So for each of those in the function, the reifier asks that the user's own
term `x` or `y` is never zero, as a goal in Mathlib's terms that `positivity` or the user's
`differentiable_by` proves. The lemmas here turn those proofs into one that the program is
differentiable at its inputs (`DiffAt`), operation by operation. -/

namespace Axle

open StableHLO

/-- The gradient on values, read as Mathlib's types, is `gradView`, which `∇` is. -/
theorem view_gradientOf {s : Shape} (φ : View s → ℝ) (v : Value s) :
    (gradientOf (fun w : Value s => φ w.view) v).view = gradView φ v.view := by
  simp only [gradView, Value.ofView_view]
  rfl

/-- Every entry of a tensor, read as Mathlib's types, is nonzero: `x ≠ 0` for a number, and for
every `i`, the entries of `X i` for a tensor. -/
def View.AllNe : {s : Shape} → View s → Prop
  | [], x => x ≠ 0
  | _ :: _, X => ∀ i, View.AllNe (X i)

theorem View.allNe_value : {s : Shape} → (v : Value s) → View.AllNe v.view → ∀ i, v i ≠ 0
  | [], _, h, () => h
  | _ :: s, v, h, (j, i) => View.allNe_value (s := s) (fun is => v (j, is)) (h j) i

/-- `|a|` and `Real.sqrt a` are differentiable at every entry of `a` that the user's term `X` shows
is nonzero. -/
theorem unary_differentiableAt {Γ : Ctx} (ρ : Env Γ) (f : UnaryFn) {s : Shape} (a : Expr Γ s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllNe X) :
    ∀ i, DifferentiableAt ℝ f.eval (a.eval ρ i) :=
  fun i => f.differentiableAt_iff.2 fun _ => View.allNe_value _ (h ▸ hX) i

/-- `a / b` is differentiable at every entry where the user's term `Y` for `b` is nonzero. -/
theorem divide_differentiableAt {Γ : Ctx} (ρ : Env Γ) {s : Shape} (a b : Expr Γ s) (Y : View s)
    (h : (b.eval ρ).view = Y) (hY : View.AllNe Y) :
    ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => BinaryFn.divide.eval p.1 p.2) (a.eval ρ i, b.eval ρ i) :=
  fun i => BinaryFn.divide.differentiableAt_iff.2 fun _ => View.allNe_value _ (h ▸ hY) i

/-- Every entry of a tensor, read as Mathlib's types, is positive. -/
def View.AllPos : {s : Shape} → View s → Prop
  | [], x => 0 < x
  | _ :: _, X => ∀ i, View.AllPos (X i)

theorem View.allPos_value : {s : Shape} → (v : Value s) → View.AllPos v.view → ∀ i, 0 < v i
  | [], _, h, () => h
  | _ :: s, v, h, (j, i) => View.allPos_value (s := s) (fun is => v (j, is)) (h j) i

/-- `Real.sqrt a` is differentiable at every entry of `a` that the user's term `X` shows is
positive. -/
theorem sqrt_differentiableAt {Γ : Ctx} (ρ : Env Γ) {s : Shape} (a : Expr Γ s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllPos X) :
    ∀ i, DifferentiableAt ℝ UnaryFn.sqrt.eval (a.eval ρ i) :=
  fun i => UnaryFn.differentiableAt_of_twice .sqrt (View.allPos_value _ (h ▸ hX) i)

/-- `|a|` is differentiable twice over at every entry the user's term `X` shows is nonzero. -/
theorem abs_twice {Γ : Ctx} (ρ : Env Γ) {s : Shape} (a : Expr Γ s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllNe X) : ∀ i, UnaryFn.abs.Twice (a.eval ρ i) :=
  fun i => View.allNe_value _ (h ▸ hX) i

/-- `Real.sqrt a` is differentiable twice over at every entry the user's term `X` shows is
positive. -/
theorem sqrt_twice {Γ : Ctx} (ρ : Env Γ) {s : Shape} (a : Expr Γ s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllPos X) : ∀ i, UnaryFn.sqrt.Twice (a.eval ρ i) :=
  fun i => View.allPos_value _ (h ▸ hX) i

/-- `a / b` is differentiable twice over at every entry where the user's term `Y` for `b` is
nonzero. -/
theorem divide_twice {Γ : Ctx} (ρ : Env Γ) {s : Shape} (b : Expr Γ s) (Y : View s)
    (h : (b.eval ρ).view = Y) (hY : View.AllNe Y) : ∀ i, BinaryFn.divide.Twice (b.eval ρ i) :=
  fun i => View.allNe_value _ (h ▸ hY) i

section DiffWith

variable (c : Smoothness) {Γ : Ctx} (ρ : Env Γ)

theorem diffWith_var {s : Shape} (x : Idx Γ (.tensor s)) : DiffWith c ρ (Expr.var x) := trivial

theorem diffWith_nullary {t : Shape} (o : FOp [] t) : DiffWith c ρ (.op o .nil) := by
  cases o <;> trivial

theorem diffWith_unary (f : UnaryFn) (s : Shape) (a : Expr Γ s) (ha : DiffWith c ρ a)
    (hd : ∀ i, c.un f (a.eval ρ i)) : DiffWith c ρ (.op (.unary f s) (.cons a .nil)) := ⟨ha, hd⟩

theorem diffWith_unary_total (f : UnaryFn) (s : Shape) (a : Expr Γ s) (ha : DiffWith c ρ a)
    (hf : (f == .negate || f == .exponential) = true) :
    DiffWith c ρ (.op (.unary f s) (.cons a .nil)) :=
  ⟨ha, fun _ => c.un_total f _ (by cases f <;> simp at hf <;> simp)⟩

theorem diffWith_binary (f : BinaryFn) (s : Shape) (a b : Expr Γ s) (ha : DiffWith c ρ a)
    (hb : DiffWith c ρ b) (hd : ∀ i, c.bin f (a.eval ρ i) (b.eval ρ i)) :
    DiffWith c ρ (.op (.binary f s) (.cons a (.cons b .nil))) := ⟨ha, hb, hd⟩

theorem diffWith_binary_total (f : BinaryFn) (s : Shape) (a b : Expr Γ s) (ha : DiffWith c ρ a)
    (hb : DiffWith c ρ b) (hf : (f != .divide) = true) :
    DiffWith c ρ (.op (.binary f s) (.cons a (.cons b .nil))) :=
  ⟨ha, hb, fun _ => c.bin_total f _ _ fun h => by simp [h] at hf⟩

theorem diffWith_broadcast (p t : Shape) (a : Expr Γ t) (ha : DiffWith c ρ a) :
    DiffWith c ρ (.op (.broadcast p t) (.cons a .nil)) := ha

theorem diffWith_contract (q m k n : Shape) (a : Expr Γ (q ++ (m ++ k)))
    (b : Expr Γ (q ++ (k ++ n))) (ha : DiffWith c ρ a) (hb : DiffWith c ρ b) :
    DiffWith c ρ (.op (.contract q m k n) (.cons a (.cons b .nil))) := ⟨ha, hb⟩

theorem diffWith_transpose (q s t : Shape) (a : Expr Γ (q ++ (s ++ t))) (ha : DiffWith c ρ a) :
    DiffWith c ρ (.op (.transpose q s t) (.cons a .nil)) := ha

theorem diffWith_sum (s t : Shape) (a : Expr Γ (s ++ t)) (ha : DiffWith c ρ a) :
    DiffWith c ρ (.op (.sum s t) (.cons a .nil)) := ha

theorem diffWith_reshape (s t : Shape) (h : s.size = t.size) (a : Expr Γ s)
    (ha : DiffWith c ρ a) : DiffWith c ρ (.op (.reshape s t h) (.cons a .nil)) := ha

theorem diffWith_share {s t : Shape} (v : Expr Γ t) (body : Expr (.tensor t :: Γ) s)
    (hv : DiffWith c ρ v) (hb : DiffWith c (v.eval ρ, ρ) body) : DiffWith c ρ (.share v body) :=
  ⟨hv, hb⟩

end DiffWith

theorem normSq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ normSq x := by
  simp only [normSq, dotProduct]
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

namespace Reify

open Lean Meta Mathlib.Meta.Positivity Qq in
/-- `positivity` knows that `‖x‖₂²` is nonnegative. -/
@[positivity Axle.normSq _]
meta def evalNormSq : PositivityExt where eval {u α} _ pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(@Axle.normSq $n $x) =>
    assertInstancesCommute
    pure (.nonnegative q(Axle.normSq_nonneg $x))
  | _, _, _ => throwError "not ‖x‖₂²"

/-- `∇ f a` compiled: `a` shared, and the backward pass of `f`'s expression `b`, in which the shared
`a` is the innermost variable, with every intermediate value shared (`Expr.anf`), simplified
(`Expr.simp`). -/
def gradE {Γ : Ctx} (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) []) : Expr Γ s :=
  Expr.share a (back (fun y => y) .here b.anf (Expr.cst [] 1)).simp

theorem grad_view {Γ : Ctx} (ρ : Env Γ) (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) [])
    (X : View s) (φ : View s → ℝ) (ha : (a.eval ρ).view = X)
    (hb : ∀ u : Value s, (b.eval (u, ρ)).view = φ u.view)
    (hg : Supported b = true) (hd : DiffAt (a.eval ρ, ρ) b) :
    ((gradE s a b).eval ρ).view = gradView φ X := by
  show (Expr.eval (a.eval ρ, ρ) (back (fun y => y) .here b.anf (Expr.cst [] 1)).simp).view = _
  rw [Expr.simp_eval, back_gradient b.anf (Supported.anf b hg) (DiffWith.anf b hd)]
  have : (fun w : Value s => Expr.eval (w, ρ) b.anf ()) = fun w => φ w.view :=
    funext fun w => by rw [Expr.anf_eval]; exact hb w
  rw [this, view_gradientOf, ha]

/-- The tangents for `jvp f a dv`: `dv` for `f`'s argument, the innermost variable, and `0` for the
others. -/
def jvpTangents {Γ : Ctx} {s : Shape} (dv : Expr Γ s) :
    ∀ {r : Shape}, Idx (.tensor s :: Γ) (.tensor r) → Expr (.tensor s :: Γ) r :=
  fun x => match x.split with
    | .inl h => (Kind.tensor.inj h) ▸ dv.weaken
    | .inr _ => .cst _ 0

/-- `jvp f a dv` compiled: `a` shared, and the tangent of `f`'s expression `b`, in which the shared
`a` is the innermost variable, with every intermediate value shared (`Expr.anf`), along `dv`,
simplified (`Expr.simp`). -/
def jvpE {Γ : Ctx} (s t : Shape) (a dv : Expr Γ s) (b : Expr (.tensor s :: Γ) t) : Expr Γ t :=
  Expr.share a (tan (fun y => y) (jvpTangents dv) b.anf).simp

theorem jvp_view {Γ : Ctx} (ρ : Env Γ) (s t : Shape) (a dv : Expr Γ s) (b : Expr (.tensor s :: Γ) t)
    (X V : View s) (φ : View s → View t) (ha : (a.eval ρ).view = X) (hv : (dv.eval ρ).view = V)
    (hb : ∀ u : Value s, (b.eval (u, ρ)).view = φ u.view)
    (hg : Supported b = true) (hd : DiffAt (a.eval ρ, ρ) b) :
    ((jvpE s t a dv b).eval ρ).view = jvpView φ X V := by
  let F := Family.single ρ (a.eval ρ)
  have hT : ∀ {r : Shape} (y : Idx (.tensor s :: Γ) (.tensor r)),
      (jvpTangents dv y).eval (F.E F.w0) = F.D ((fun y => y) y) (dv.eval ρ) := by
    intro r y
    cases y with
    | here => exact Expr.eval_weaken (k := .tensor s) dv ρ (a.eval ρ)
    | there y =>
      show (Expr.cst _ 0).eval (F.E F.w0) = 0
      funext i
      simp
  obtain ⟨D, hD, ht⟩ := tan_spec F (fun y => y) (dv.eval ρ) (jvpTangents dv) hT b.anf
    (Supported.anf b hg)
    (by rw [show F.E F.w0 = (a.eval ρ, ρ) from rfl, Env.pull_id]; exact DiffWith.anf b hd)
  have hf : (fun w : Value s => Value.ofView (φ w.view)) = fun w => b.anf.eval (w, ρ) := by
    funext w
    rw [Expr.anf_eval, ← hb w, Value.ofView_view]
  have hD' : HasFDerivAt (fun w : Value s => b.anf.eval (w, ρ)) (ContinuousLinearMap.pi D)
      (a.eval ρ) :=
    hasFDerivAt_pi.2 fun i => by
      have := hD i
      simp only [F, Family.single, Env.pull_id] at this
      exact this
  show (Expr.eval (a.eval ρ, ρ) (tan (fun y => y) (jvpTangents dv) b.anf).simp).view = _
  rw [Expr.simp_eval]
  unfold jvpView
  rw [hf, ← ha, ← hv, Value.ofView_view, Value.ofView_view, hD'.fderiv]
  congr 1
  funext i
  exact ht i

/-- **A gradient is differentiable** at its inputs, where its function's operations are
differentiable twice over. -/
theorem diffAt_gradE {Γ : Ctx} (ρ : Env Γ) (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) [])
    (ha : DiffAt ρ a) (hb : DiffAt2 (a.eval ρ, ρ) b) : DiffAt ρ (gradE s a b) :=
  ⟨ha, diffAt_simp _ _ (diffAt_back (fun y => y) .here _ b.anf _
    (by rw [Env.pull_id]; exact DiffWith.anf b hb) trivial)⟩

/-- **A derivative along a direction is differentiable** at its inputs, where its function's
operations are differentiable twice over. -/
theorem diffAt_jvpE {Γ : Ctx} (ρ : Env Γ) (s t : Shape) (a dv : Expr Γ s) (b : Expr (.tensor s :: Γ) t)
    (ha : DiffAt ρ a) (hdv : DiffAt ρ dv) (hb : DiffAt2 (a.eval ρ, ρ) b) :
    DiffAt ρ (jvpE s t a dv b) := by
  refine ⟨ha, diffAt_simp _ _ (diffAt_tan (fun y => y) (jvpTangents dv) _ (fun y => ?_) b.anf
    (by rw [Env.pull_id]; exact DiffWith.anf b hb))⟩
  cases y with
  | here => exact DiffAt.weaken (k := .tensor s) _ hdv
  | there _ => trivial

end Reify

end Axle
