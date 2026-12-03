import Axle.Program.BackwardCorrect
import Axle.Program.Forward
import Axle.Program.Smooth
import Axle.Program.Anf
import Axle.Program.Simp

/-! # Derivatives, compiled

`∇ f a` compiles to `gradExpr`: the backward pass of `f`'s program, after every intermediate value is
shared (`Expr.anf`), simplified (`Expr.simp`). `jvp f a v` compiles to `jvpExpr`, the tangent, in the
same way. `gradExpr_eval` and `jvpExpr_eval` say what they compute, Mathlib's derivatives, where the
function's operations are differentiable at their inputs (`DiffAt`), and `diffAt_gradExpr` and
`diffAt_jvpExpr` that they are differentiable themselves where those are smooth
(`SmoothAt`), so that they can be differentiated again. `smoothAt_gradExpr` and `smoothAt_jvpExpr` say they
are then smooth too, so that a derivative of any order can be. The `diffWith_*` lemmas build `DiffWith`
operation by operation, as the reifier proves it for each function. -/

namespace Axle

open StableHLO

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

theorem diffWith_contract (q m k n : Shape) (lt rt : Bool) (a : Expr Γ (q ++ Shape.blocks lt m k))
    (b : Expr Γ (q ++ Shape.blocks rt k n)) (ha : DiffWith c ρ a) (hb : DiffWith c ρ b) :
    DiffWith c ρ (.op (.contract q m k n lt rt) (.cons a (.cons b .nil))) := ⟨ha, hb⟩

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

/-- `∇ f a` compiled: `a` shared, and the backward pass of `f`'s expression `b`, in which the shared
`a` is the innermost variable, with every intermediate value shared (`Expr.anf`), simplified
(`Expr.simp`). -/
def gradExpr {Γ : Ctx} (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) []) : Expr Γ s :=
  Expr.share a (back (fun y => y) .here b.anf (Expr.cst [] 1)).simp

/-- **`∇` compiled computes the gradient** of `b` in its innermost variable, at `a`, where `b`'s
operations are differentiable at their inputs. -/
theorem gradExpr_eval {Γ : Ctx} (ρ : Env Γ) (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) [])
    (hd : DiffAt (a.eval ρ, ρ) b) :
    (gradExpr s a b).eval ρ = gradientOf (fun w => b.eval (w, ρ) ()) (a.eval ρ) := by
  show Expr.eval (a.eval ρ, ρ) (back (fun y => y) .here b.anf (Expr.cst [] 1)).simp = _
  rw [Expr.simp_eval, back_gradient b.anf (DiffWith.anf b hd)]
  simp only [Expr.anf_eval]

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
def jvpExpr {Γ : Ctx} (s t : Shape) (a dv : Expr Γ s) (b : Expr (.tensor s :: Γ) t) : Expr Γ t :=
  Expr.share a (tangent (fun y => y) (jvpTangents dv) b.anf).simp

/-- **`jvp` compiled computes the derivative** of `b` in its innermost variable, at `a`, along
`dv`, where `b`'s operations are differentiable at their inputs. -/
theorem jvpExpr_eval {Γ : Ctx} (ρ : Env Γ) (s t : Shape) (a dv : Expr Γ s)
    (b : Expr (.tensor s :: Γ) t) (hd : DiffAt (a.eval ρ, ρ) b) :
    (jvpExpr s t a dv b).eval ρ = fderiv ℝ (fun w => b.eval (w, ρ)) (a.eval ρ) (dv.eval ρ) := by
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
  obtain ⟨D, hD, ht⟩ := tangent_spec F (fun y => y) (dv.eval ρ) (jvpTangents dv) hT b.anf
    (by rw [show F.E F.w0 = (a.eval ρ, ρ) from rfl, Env.pull_id]; exact DiffWith.anf b hd)
  have hD' : HasFDerivAt (fun w : Value s => b.anf.eval (w, ρ)) (ContinuousLinearMap.pi D)
      (a.eval ρ) :=
    hasFDerivAt_pi.2 fun i => by
      have := hD i
      simp only [F, Family.single, Env.pull_id] at this
      exact this
  have hf : (fun w : Value s => b.anf.eval (w, ρ)) = fun w => b.eval (w, ρ) :=
    funext fun w => Expr.anf_eval _ b
  show Expr.eval (a.eval ρ, ρ) (tangent (fun y => y) (jvpTangents dv) b.anf).simp = _
  rw [Expr.simp_eval, ← hf, hD'.fderiv]
  funext i
  exact ht i

/-- **A gradient has what `c` asks** at its inputs, for every `c` asking no more than
smoothness, where its function's operations are smooth. -/
theorem diffWith_gradExpr {c : Smoothness} (hc : Smoothness.smooth.Le c) {Γ : Ctx} (ρ : Env Γ)
    (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) []) (ha : DiffWith c ρ a)
    (hb : SmoothAt (a.eval ρ, ρ) b) : DiffWith c ρ (gradExpr s a b) :=
  ⟨ha, DiffWith.simp _ _ (diffWith_back hc (fun y => y) .here _ b.anf _
    (by rw [Env.pull_id]; exact DiffWith.anf b hb) trivial)⟩

/-- **A gradient is differentiable** at its inputs, where its function's operations are
smooth. -/
theorem diffAt_gradExpr {Γ : Ctx} (ρ : Env Γ) (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) [])
    (ha : DiffAt ρ a) (hb : SmoothAt (a.eval ρ, ρ) b) : DiffAt ρ (gradExpr s a b) :=
  diffWith_gradExpr Smoothness.smooth_le_differentiable ρ s a b ha hb

/-- **A gradient is smooth** at its inputs, where its function's operations
are, so it can be differentiated again. -/
theorem smoothAt_gradExpr {Γ : Ctx} (ρ : Env Γ) (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) [])
    (ha : SmoothAt ρ a) (hb : SmoothAt (a.eval ρ, ρ) b) : SmoothAt ρ (gradExpr s a b) :=
  diffWith_gradExpr (Smoothness.Le.refl _) ρ s a b ha hb

/-- **A derivative along a direction has what `c` asks** at its inputs, for every `c` asking no
more than smoothness, where its function's operations are smooth. -/
theorem diffWith_jvpExpr {c : Smoothness} (hc : Smoothness.smooth.Le c) {Γ : Ctx} (ρ : Env Γ)
    (s t : Shape) (a dv : Expr Γ s) (b : Expr (.tensor s :: Γ) t) (ha : DiffWith c ρ a)
    (hdv : DiffWith c ρ dv) (hb : SmoothAt (a.eval ρ, ρ) b) : DiffWith c ρ (jvpExpr s t a dv b) := by
  refine ⟨ha, DiffWith.simp _ _ (diffWith_tangent hc (fun y => y) (jvpTangents dv) _ (fun y => ?_) b.anf
    (by rw [Env.pull_id]; exact DiffWith.anf b hb))⟩
  cases y with
  | here => exact DiffWith.weaken (k := .tensor s) _ hdv
  | there _ => trivial

/-- **A derivative along a direction is differentiable** at its inputs, where its function's
operations are smooth. -/
theorem diffAt_jvpExpr {Γ : Ctx} (ρ : Env Γ) (s t : Shape) (a dv : Expr Γ s) (b : Expr (.tensor s :: Γ) t)
    (ha : DiffAt ρ a) (hdv : DiffAt ρ dv) (hb : SmoothAt (a.eval ρ, ρ) b) :
    DiffAt ρ (jvpExpr s t a dv b) :=
  diffWith_jvpExpr Smoothness.smooth_le_differentiable ρ s t a dv b ha hdv hb

/-- **A derivative along a direction is smooth** at its inputs, where its
function's operations are, so it can be differentiated again. -/
theorem smoothAt_jvpExpr {Γ : Ctx} (ρ : Env Γ) (s t : Shape) (a dv : Expr Γ s)
    (b : Expr (.tensor s :: Γ) t) (ha : SmoothAt ρ a) (hdv : SmoothAt ρ dv)
    (hb : SmoothAt (a.eval ρ, ρ) b) : SmoothAt ρ (jvpExpr s t a dv b) :=
  diffWith_jvpExpr (Smoothness.Le.refl _) ρ s t a dv b ha hdv hb

end Axle
