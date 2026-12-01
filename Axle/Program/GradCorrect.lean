import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Axle.Program.Grad

/-! # The backward pass computes the gradient

`back_spec`: for a program made of operations (`Supported`) whose operations are all
differentiable at their inputs (`DiffAt`), each output coordinate has a derivative along a family of
environments, and the backward pass computes the transpose of those derivatives: for every
cotangent `ct` and direction `dw`, `⟨ct, D dw⟩` is the sum, over the variables in scope, of
`⟨back x e ct, D_x dw⟩`. For a scalar program and `ct = 1`, this says the backward pass computes the
gradient (`back_gradient`). The proof goes operation by operation: each operation's derivative, by
Mathlib's calculus, and its pullback, by rearranging sums. -/

namespace Axle

open StableHLO

variable {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W]

/-! ## Environments and sums over variables -/

/-- The environment of `Γ` whose variables have the values of their renamings, in `ρ`. -/
def Env.pull : {Γ : Ctx} → {Δ : Ctx} → Rename Γ Δ → Env Δ → Env Γ
  | [], _, _, _ => ()
  | _ :: _, _, f, ρ => ((f .here).get ρ, Env.pull (fun x => f (.there x)) ρ)

theorem Env.get_pull : {Γ Δ : Ctx} → (f : Rename Γ Δ) → (ρ : Env Δ) → {k : Kind} → (x : Idx Γ k) →
    x.get (Env.pull f ρ) = (f x).get ρ
  | _ :: _, _, _, _, _, .here => rfl
  | _ :: _, _, f, ρ, _, .there x => Env.get_pull (fun y => f (.there y)) ρ x

theorem Env.ext : {Γ : Ctx} → {ρ ρ' : Env Γ} → (∀ {k : Kind} (x : Idx Γ k), x.get ρ = x.get ρ') →
    ρ = ρ'
  | [], (), (), _ => rfl
  | _ :: _, (_, _), (_, _), h =>
    Prod.ext (h .here) (Env.ext fun x => h (.there x))

theorem Rename.agrees_pull {Γ Δ : Ctx} (f : Rename Γ Δ) (ρ : Env Δ) :
    Rename.Agrees f (Env.pull f ρ) ρ := fun x => (Env.get_pull f ρ x).symm

theorem Expr.eval_rename_pull {Γ Δ : Ctx} (f : Rename Γ Δ) (ρ : Env Δ) {s : Shape} (e : Expr Γ s) :
    (e.rename f).eval ρ = e.eval (Env.pull f ρ) :=
  Expr.eval_rename (Rename.agrees_pull f ρ) e

/-- A sum over the variables holding tensors in scope. -/
def Ctx.sumVars : (Δ : Ctx) → (∀ {s : Shape}, Idx Δ (.tensor s) → ℝ) → ℝ
  | [], _ => 0
  | .tensor _ :: Δ, F => F .here + Ctx.sumVars Δ (fun x => F (.there x))
  | .counter :: Δ, F => Ctx.sumVars Δ (fun x => F (.there x))

theorem Ctx.sumVars_add : (Δ : Ctx) → (F G : ∀ {s : Shape}, Idx Δ (.tensor s) → ℝ) →
    Ctx.sumVars Δ (fun x => F x + G x) = Ctx.sumVars Δ F + Ctx.sumVars Δ G
  | [], _, _ => by simp [Ctx.sumVars]
  | .tensor _ :: Δ, F, G => by
    simp only [Ctx.sumVars]
    rw [Ctx.sumVars_add Δ (fun x => F (.there x)) (fun x => G (.there x))]
    ring
  | .counter :: Δ, F, G => Ctx.sumVars_add Δ (fun x => F (.there x)) (fun x => G (.there x))

theorem Ctx.sumVars_zero : (Δ : Ctx) → (F : ∀ {s : Shape}, Idx Δ (.tensor s) → ℝ) →
    (∀ {s : Shape} (x : Idx Δ (.tensor s)), F x = 0) → Ctx.sumVars Δ F = 0
  | [], _, _ => rfl
  | .tensor _ :: Δ, F, h => by
    simp only [Ctx.sumVars, h .here, zero_add]
    exact Ctx.sumVars_zero Δ _ fun x => h (.there x)
  | .counter :: Δ, F, h => Ctx.sumVars_zero Δ _ fun x => h (.there x)

theorem Ctx.sumVars_congr : (Δ : Ctx) → {F G : ∀ {s : Shape}, Idx Δ (.tensor s) → ℝ} →
    (∀ {s : Shape} (x : Idx Δ (.tensor s)), F x = G x) → Ctx.sumVars Δ F = Ctx.sumVars Δ G
  | [], _, _, _ => rfl
  | .tensor _ :: Δ, _, _, h => by
    simp only [Ctx.sumVars, h .here]
    rw [Ctx.sumVars_congr Δ fun x => h (.there x)]
  | .counter :: Δ, _, _, h => Ctx.sumVars_congr Δ fun x => h (.there x)

/-- **A sum over variables of what `Idx.pick` passes each** is the term of the variable picked. -/
theorem Ctx.sumVars_pick {α : Shape → Type} (zero : (s : Shape) → α s) {t : Shape} (c : α t) :
    {Δ : Ctx} → (z : Idx Δ (.tensor t)) → (K : ∀ {s : Shape}, Idx Δ (.tensor s) → α s → ℝ) →
    (∀ {s : Shape} (x : Idx Δ (.tensor s)), K x (zero s) = 0) →
    Ctx.sumVars Δ (fun x => K x (Idx.pick zero z x c)) = K z c
  | _ :: Δ, .here, K, hK => by
    simp only [Ctx.sumVars, Idx.pick]
    rw [Ctx.sumVars_zero Δ _ fun x => hK (.there x), add_zero]
  | .tensor _ :: Δ, .there z, K, hK => by
    simp only [Ctx.sumVars, Idx.pick, hK .here, zero_add]
    exact Ctx.sumVars_pick zero c z (fun x => K (.there x)) fun x => hK (.there x)
  | .counter :: Δ, .there z, K, hK => by
    simp only [Ctx.sumVars, Idx.pick]
    exact Ctx.sumVars_pick zero c z (fun x => K (.there x)) fun x => hK (.there x)

/-! ## Families of environments -/

/-- A family of environments `E w`, varying with `w : W`, in which every variable holding a tensor
has a derivative `D x` at `w0`. Differentiating with respect to one variable `x` is the family in
which only `x` varies, and the backward pass of `share v body` sees the family in which the shared
value varies too, as `v` does. -/
structure Family (W : Type) [NormedAddCommGroup W] [NormedSpace ℝ W] (Δ : Ctx) where
  /-- The environment at `w`. -/
  E : W → Env Δ
  /-- Where the derivative is taken. -/
  w0 : W
  /-- The derivative of each variable's value. -/
  D : ∀ {s : Shape}, Idx Δ (.tensor s) → (W →L[ℝ] Value s)
  /-- It is the derivative. -/
  hD : ∀ {s : Shape} (x : Idx Δ (.tensor s)), HasFDerivAt (fun w => x.get (E w)) (D x) w0

/-- The cotangents `g x` of the variables, paired with their tangents along `dw`. -/
noncomputable def Family.pairG {Δ : Ctx} (F : Family W Δ) (dw : W)
    (g : ∀ {s : Shape}, Idx Δ (.tensor s) → Expr Δ s) : ℝ :=
  Ctx.sumVars Δ fun x => ∑ j, (g x).eval (F.E F.w0) j * F.D x dw j

/-- **`e` has derivatives `D i` along the family, and the backward pass computes their transpose**:
for every cotangent `ct`, `⟨ct, D dw⟩` is the sum over the variables `x` of `⟨back f x e ct, D_x dw⟩`. -/
def GradSpec {Γ Δ : Ctx} (F : Family W Δ) (f : Rename Γ Δ) {t : Shape} (e : Expr Γ t) : Prop :=
  ∃ D : Index t → (W →L[ℝ] ℝ),
    (∀ i, HasFDerivAt (fun w => e.eval (Env.pull f (F.E w)) i) (D i) F.w0) ∧
    ∀ (ct : Expr Δ t) (dw : W), ∑ i, ct.eval (F.E F.w0) i * D i dw = F.pairG dw fun x => back f x e ct

theorem Family.pairG_add {Δ : Ctx} (F : Family W Δ) (dw : W)
    (g h : ∀ {s : Shape}, Idx Δ (.tensor s) → Expr Δ s) :
    F.pairG dw (fun x => Expr.bin .add (g x) (h x)) = F.pairG dw g + F.pairG dw h := by
  unfold Family.pairG
  rw [← Ctx.sumVars_add]
  refine Ctx.sumVars_congr Δ fun x => ?_
  show ∑ j, ((g x).eval (F.E F.w0) j + (h x).eval (F.E F.w0) j) * _ = _
  simp [add_mul, Finset.sum_add_distrib]

theorem Family.pairG_congr {Δ : Ctx} (F : Family W Δ) (dw : W)
    {g h : ∀ {s : Shape}, Idx Δ (.tensor s) → Expr Δ s}
    (hgh : ∀ {s : Shape} (x : Idx Δ (.tensor s)), (g x).eval (F.E F.w0) = (h x).eval (F.E F.w0)) :
    F.pairG dw g = F.pairG dw h := by
  unfold Family.pairG
  refine Ctx.sumVars_congr Δ fun x => ?_
  rw [hgh x]

theorem Family.pairG_zero {Δ : Ctx} (F : Family W Δ) (dw : W) :
    F.pairG dw (fun {s} _ => Expr.cst s 0) = 0 :=
  Ctx.sumVars_zero Δ _ fun _ => by
    show ∑ j, (fun _ => (((0 : ℚ)) : ℝ)) j * _ = 0
    simp

/-! ## Evaluating the building blocks -/

section Eval

variable {Γ : Ctx} {s : Shape} (ρ : Env Γ)

@[simp] theorem eval_un (f : UnaryFn) (a : Expr Γ s) :
    (Expr.un f a).eval ρ = fun i => f.eval (a.eval ρ i) := rfl

@[simp] theorem eval_bin (f : BinaryFn) (a b : Expr Γ s) :
    (Expr.bin f a b).eval ρ = fun i => f.eval (a.eval ρ i) (b.eval ρ i) := rfl

@[simp] theorem eval_cst (q : ℚ) : (Expr.cst (Γ := Γ) s q).eval ρ = fun _ => (q : ℝ) := rfl

end Eval

/-! ## Entrywise functions of one argument -/

/-- The derivative of an entrywise function of one argument, as its pullback uses it. -/
noncomputable def StableHLO.UnaryFn.deriv : UnaryFn → ℝ → ℝ
  | .negate, _ => -1
  | .abs, y => (SignType.sign y : ℝ)
  | .sqrt, y => 1 / (2 * Real.sqrt y)
  | .exponential, y => Real.exp y
  | .sign, _ => 0

theorem hasDerivAt_sign {y : ℝ} (hy : y ≠ 0) :
    HasDerivAt (fun z : ℝ => (SignType.sign z : ℝ)) 0 y := by
  rcases lt_or_gt_of_ne hy with h | h
  · refine (hasDerivAt_const y (-1 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [eventually_lt_nhds h] with z hz
    simp [sign_neg hz]
  · refine (hasDerivAt_const y (1 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [eventually_gt_nhds h] with z hz
    simp [sign_pos hz]

theorem StableHLO.UnaryFn.hasDerivAt_of_ne (f : UnaryFn) {y : ℝ}
    (hy : f = .abs ∨ f = .sqrt ∨ f = .sign → y ≠ 0) : HasDerivAt f.eval (f.deriv y) y := by
  cases f with
  | negate => exact hasDerivAt_neg y
  | abs => exact hasDerivAt_abs (hy (Or.inl rfl))
  | sqrt => exact Real.hasDerivAt_sqrt (hy (Or.inr (Or.inl rfl)))
  | exponential => exact Real.hasDerivAt_exp y
  | sign => exact hasDerivAt_sign (hy (Or.inr (Or.inr rfl)))

/-- `|x|`, `Real.sqrt x` and `sign x` are not differentiable at `0`. -/
theorem StableHLO.UnaryFn.ne_zero_of_differentiableAt (f : UnaryFn) {y : ℝ}
    (hf : f = .abs ∨ f = .sqrt ∨ f = .sign) (h : DifferentiableAt ℝ f.eval y) : y ≠ 0 := by
  rintro rfl
  rcases hf with rfl | rfl | rfl
  · exact not_differentiableAt_abs_zero h
  · have h' : DifferentiableAt ℝ Real.sqrt ((fun t : ℝ => t ^ 2) 0) := by
      show DifferentiableAt ℝ (fun x => Real.sqrt x) (0 ^ 2)
      rw [zero_pow two_ne_zero]
      exact h
    have := DifferentiableAt.comp (f := fun t : ℝ => t ^ 2) (0 : ℝ) h' (by fun_prop)
    exact not_differentiableAt_abs_zero (this.congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun t => (Real.sqrt_sq_eq_abs t).symm))
  · have h' : DifferentiableAt ℝ (fun t : ℝ => (SignType.sign t : ℝ)) 0 := h
    have := (differentiableAt_id (x := (0 : ℝ))).mul h'
    exact not_differentiableAt_abs_zero (this.congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun t => (self_mul_sign t).symm))

/-- Where an entrywise function of one argument is differentiable, its derivative is `deriv`. -/
theorem StableHLO.UnaryFn.hasDerivAt (f : UnaryFn) {y : ℝ} (h : DifferentiableAt ℝ f.eval y) :
    HasDerivAt f.eval (f.deriv y) y :=
  f.hasDerivAt_of_ne fun hf => f.ne_zero_of_differentiableAt hf h

/-- **An entrywise function of one argument is differentiable** everywhere, except `|x|`,
`Real.sqrt x` and `sign x` at `0`. -/
theorem StableHLO.UnaryFn.differentiableAt_iff (f : UnaryFn) {y : ℝ} :
    DifferentiableAt ℝ f.eval y ↔ (f = .abs ∨ f = .sqrt ∨ f = .sign → y ≠ 0) :=
  ⟨fun h hf => f.ne_zero_of_differentiableAt hf h, fun h => (f.hasDerivAt_of_ne h).differentiableAt⟩

theorem eval_pullUnary {Γ : Ctx} {s : Shape} (f : UnaryFn) (a ct : Expr Γ s) (ρ : Env Γ) (i : Index s) :
    (pullUnary f a ct).eval ρ i = ct.eval ρ i * f.deriv (a.eval ρ i) := by
  cases f <;> simp [pullUnary, UnaryFn.eval, UnaryFn.deriv, BinaryFn.eval]
  ring

/-! ## Entrywise functions of two arguments -/

/-- The partial derivative of an entrywise function of two arguments in its first argument. -/
noncomputable def StableHLO.BinaryFn.derivLeft : BinaryFn → ℝ → ℝ → ℝ
  | .add, _, _ => 1
  | .subtract, _, _ => 1
  | .multiply, _, b => b
  | .divide, _, b => 1 / b

/-- The partial derivative of an entrywise function of two arguments in its second argument. -/
noncomputable def StableHLO.BinaryFn.derivRight : BinaryFn → ℝ → ℝ → ℝ
  | .add, _, _ => 1
  | .subtract, _, _ => -1
  | .multiply, a, _ => a
  | .divide, a, b => -(a * (b ^ 2)⁻¹)

theorem eval_pullLeft {Γ : Ctx} {s : Shape} (f : BinaryFn) (a b ct : Expr Γ s) (ρ : Env Γ)
    (i : Index s) :
    (pullLeft f a b ct).eval ρ i = ct.eval ρ i * f.derivLeft (a.eval ρ i) (b.eval ρ i) := by
  cases f <;> simp [pullLeft, BinaryFn.eval, BinaryFn.derivLeft]
  ring

theorem eval_pullRight {Γ : Ctx} {s : Shape} (f : BinaryFn) (a b ct : Expr Γ s) (ρ : Env Γ)
    (i : Index s) :
    (pullRight f a b ct).eval ρ i = ct.eval ρ i * f.derivRight (a.eval ρ i) (b.eval ρ i) := by
  cases f <;> simp [pullRight, BinaryFn.eval, UnaryFn.eval, BinaryFn.derivRight]
  ring

theorem StableHLO.BinaryFn.hasFDerivAt_of_ne {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (f : BinaryFn) {A B : E → ℝ} {DA DB : E →L[ℝ] ℝ} {w : E} (hA : HasFDerivAt A DA w)
    (hB : HasFDerivAt B DB w) (hb : f = .divide → B w ≠ 0) :
    HasFDerivAt (fun z => f.eval (A z) (B z))
      (f.derivLeft (A w) (B w) • DA + f.derivRight (A w) (B w) • DB) w := by
  cases f with
  | add =>
    refine (hA.add hB).congr_fderiv ?_
    simp [BinaryFn.derivLeft, BinaryFn.derivRight]
  | subtract =>
    refine (hA.sub hB).congr_fderiv ?_
    simp only [BinaryFn.derivLeft, BinaryFn.derivRight, one_smul, sub_eq_add_neg]
    congr 1
    exact (neg_one_smul ℝ DB).symm
  | multiply =>
    refine (hA.mul hB).congr_fderiv ?_
    simp [BinaryFn.derivLeft, BinaryFn.derivRight, add_comm]
  | divide =>
    have hB0 := hb rfl
    have hinv : HasFDerivAt (fun z => (B z)⁻¹) ((-(B w ^ 2)⁻¹) • DB) w :=
      (hasDerivAt_inv hB0).comp_hasFDerivAt w hB
    refine ((hA.mul hinv).congr_fderiv ?_).congr_of_eventuallyEq ?_
    · ext d
      simp [BinaryFn.derivLeft, BinaryFn.derivRight, div_eq_mul_inv]
      ring
    · filter_upwards with z
      simp [BinaryFn.eval, div_eq_mul_inv]

/-- `x / y` is not differentiable where `y = 0`: along `t ↦ (a, t)` it would make `t⁻¹`
differentiable at `0` if `a ≠ 0`, and along `t ↦ (t, t)` it is `1` but for `0 / 0 = 0` if `a = 0`. -/
theorem StableHLO.BinaryFn.ne_zero_of_differentiableAt {a b : ℝ}
    (h : DifferentiableAt ℝ (fun p : ℝ × ℝ => BinaryFn.divide.eval p.1 p.2) (a, b)) : b ≠ 0 := by
  rintro rfl
  by_cases ha : a = 0
  · subst ha
    have h' : DifferentiableAt ℝ (fun p : ℝ × ℝ => BinaryFn.divide.eval p.1 p.2)
        ((fun t : ℝ => (t, t)) 0) := h
    have hc := (DifferentiableAt.comp (f := fun t : ℝ => (t, t)) (0 : ℝ) h'
      (by fun_prop)).continuousAt
    have h1 : Filter.Tendsto (fun t : ℝ => t / t) (nhdsWithin 0 {0}ᶜ) (nhds 1) :=
      tendsto_const_nhds.congr' (eventually_nhdsWithin_of_forall fun t ht => (div_self ht).symm)
    have h2 : Filter.Tendsto (fun t : ℝ => t / t) (nhdsWithin 0 {0}ᶜ) (nhds ((0 : ℝ) / 0)) :=
      hc.tendsto.mono_left nhdsWithin_le_nhds
    have := tendsto_nhds_unique h1 h2
    norm_num at this
  · have h' : DifferentiableAt ℝ (fun p : ℝ × ℝ => BinaryFn.divide.eval p.1 p.2)
        ((fun t : ℝ => (a, t)) 0) := h
    have hd := (DifferentiableAt.comp (f := fun t : ℝ => (a, t)) (0 : ℝ) h'
      (by fun_prop)).div_const a
    have hinv : DifferentiableAt ℝ (fun t : ℝ => t⁻¹) 0 := by
      refine hd.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)
      simp only [Function.comp_def, BinaryFn.eval]
      field_simp
    exact differentiableAt_inv_iff.1 hinv rfl

/-- Where an entrywise function of two arguments is differentiable, its partial derivatives are
`derivLeft` and `derivRight`. -/
theorem StableHLO.BinaryFn.hasFDerivAt {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (f : BinaryFn) {A B : E → ℝ} {DA DB : E →L[ℝ] ℝ} {w : E} (hA : HasFDerivAt A DA w)
    (hB : HasFDerivAt B DB w)
    (hd : DifferentiableAt ℝ (fun p : ℝ × ℝ => f.eval p.1 p.2) (A w, B w)) :
    HasFDerivAt (fun z => f.eval (A z) (B z))
      (f.derivLeft (A w) (B w) • DA + f.derivRight (A w) (B w) • DB) w :=
  f.hasFDerivAt_of_ne hA hB fun hf => by
    subst hf
    exact BinaryFn.ne_zero_of_differentiableAt hd

/-- **An entrywise function of two arguments is differentiable** everywhere, except `x / y` where
`y = 0`. -/
theorem StableHLO.BinaryFn.differentiableAt_iff (f : BinaryFn) {a b : ℝ} :
    DifferentiableAt ℝ (fun p : ℝ × ℝ => f.eval p.1 p.2) (a, b) ↔ (f = .divide → b ≠ 0) := by
  refine ⟨fun h hf => ?_, fun h => ?_⟩
  · subst hf
    exact BinaryFn.ne_zero_of_differentiableAt h
  · exact (f.hasFDerivAt_of_ne (A := Prod.fst) (B := Prod.snd) (w := (a, b))
      (hasFDerivAt_fst) (hasFDerivAt_snd) h).differentiableAt

/-! ## Each operation -/

section Ops

variable {Γ Δ : Ctx} {F : Family W Δ} {f : Rename Γ Δ}

theorem gradSpec_const {t : Shape} (o : FOp [] t) : GradSpec F f (Expr.op o .nil) := by
  refine ⟨fun _ => 0, fun i => ?_, fun ct dw => ?_⟩
  · show HasFDerivAt (fun _ : W => o.meaning () i) 0 F.w0
    exact hasFDerivAt_const _ _
  · rw [F.pairG_congr dw (g := fun x => back f x (Expr.op o .nil) ct)
      (h := fun {s} _ => Expr.cst s 0) (fun x => by cases o <;> rfl), F.pairG_zero]
    simp

theorem gradSpec_var {t : Shape} (y : Idx Γ (.tensor t)) : GradSpec F f (Expr.var y) := by
  refine ⟨fun i => (ContinuousLinearMap.proj i).comp (F.D (f y)), fun i => ?_, fun ct dw => ?_⟩
  · have hy : (fun w => (Expr.var y).eval (Env.pull f (F.E w)) i) = fun w => (f y).get (F.E w) i :=
      funext fun w => congrFun (Env.get_pull f (F.E w) y) i
    rw [hy]
    exact (hasFDerivAt_apply i _).comp F.w0 (F.hD (f y))
  · show ∑ i, ct.eval (F.E F.w0) i * F.D (f y) dw i =
      Ctx.sumVars Δ fun x => ∑ j, (Idx.pick (fun s => Expr.cst s 0) (f y) x ct).eval (F.E F.w0) j *
        F.D x dw j
    exact (Ctx.sumVars_pick (fun s => Expr.cst s 0) ct (f y)
      (fun x c => ∑ j, c.eval (F.E F.w0) j * F.D x dw j) (fun _ => by simp)).symm

theorem gradSpec_unary {s : Shape} (g : UnaryFn) (a : Expr Γ s) (ha : GradSpec F f a)
    (hd : ∀ i, DifferentiableAt ℝ g.eval (a.eval (Env.pull f (F.E F.w0)) i)) :
    GradSpec F f (Expr.op (.unary g s) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => g.deriv (a.eval (Env.pull f (F.E F.w0)) i) • D i, fun i => ?_, fun ct dw => ?_⟩
  · exact (g.hasDerivAt (hd i)).comp_hasFDerivAt F.w0 (hD i)
  · show _ = F.pairG dw (fun x => back f x a (pullUnary g (a.rename f) ct))
    rw [← hb _ dw]
    simp [eval_pullUnary, Expr.eval_rename_pull, mul_assoc]

theorem gradSpec_binary {s : Shape} (g : BinaryFn) (a c : Expr Γ s) (ha : GradSpec F f a)
    (hc : GradSpec F f c)
    (hd : ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => g.eval p.1 p.2)
      (a.eval (Env.pull f (F.E F.w0)) i, c.eval (Env.pull f (F.E F.w0)) i)) :
    GradSpec F f (Expr.op (.binary g s) (.cons a (.cons c .nil))) := by
  obtain ⟨DA, hDA, hbA⟩ := ha
  obtain ⟨DC, hDC, hbC⟩ := hc
  refine ⟨fun i => g.derivLeft (a.eval (Env.pull f (F.E F.w0)) i) (c.eval (Env.pull f (F.E F.w0)) i) • DA i +
      g.derivRight (a.eval (Env.pull f (F.E F.w0)) i) (c.eval (Env.pull f (F.E F.w0)) i) • DC i,
    fun i => ?_, fun ct dw => ?_⟩
  · exact g.hasFDerivAt (hDA i) (hDC i) (hd i)
  · show _ = F.pairG dw (fun x => Expr.bin .add
        (back f x a (pullLeft g (a.rename f) (c.rename f) ct))
        (back f x c (pullRight g (a.rename f) (c.rename f) ct)))
    rw [F.pairG_add, ← hbA _ dw, ← hbC _ dw]
    simp [eval_pullLeft, eval_pullRight, Expr.eval_rename_pull, mul_add, Finset.sum_add_distrib,
      mul_assoc]

theorem gradSpec_broadcast (p t : Shape) (a : Expr Γ t) (ha : GradSpec F f a) :
    GradSpec F f (Expr.op (.broadcast p t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => D (Index.snd t i), fun i => hD _, fun ct dw => ?_⟩
  show _ = F.pairG dw (fun x => back f x a
      (.op (.sum t p) (.cons (.op (.transpose [] p t) (.cons ct .nil)) .nil)))
  rw [← hb _ dw]
  simp only [Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.fst_nil, Index.snd_nil,
    Index.append_nil]
  rw [Index.sum_append]
  simp only [Index.fst_append, Index.snd_append, Finset.sum_mul]
  exact Finset.sum_comm.symm

theorem eval_transpose (q s t : Shape) (c : Expr Γ (q ++ (s ++ t))) (ρ : Env Γ) :
    (Expr.op (.transpose q s t) (.cons c .nil)).eval ρ =
      fun i => c.eval ρ ((Index.swapEquiv q s t).symm i) := rfl

theorem gradSpec_transpose (q s t : Shape) (a : Expr Γ (q ++ (s ++ t))) (ha : GradSpec F f a) :
    GradSpec F f (Expr.op (.transpose q s t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => D ((Index.swapEquiv q s t).symm i), fun i => hD _, fun ct dw => ?_⟩
  show _ = F.pairG dw (fun x => back f x a (.op (.transpose q t s) (.cons ct .nil)))
  rw [← hb _ dw, eval_transpose]
  refine (Fintype.sum_equiv (Index.swapEquiv q s t) _ _ fun i => ?_).symm
  simp only [Equiv.symm_apply_apply]
  rfl

theorem gradSpec_sum (s t : Shape) (a : Expr Γ (s ++ t)) (ha : GradSpec F f a) :
    GradSpec F f (Expr.op (.sum s t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => ∑ j, D (Index.append t i j), fun i => ?_, fun ct dw => ?_⟩
  · show HasFDerivAt (fun w => sumIdx fun j => a.eval (Env.pull f (F.E w)) (Index.append t i j)) _ F.w0
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => hD _
  · show _ = F.pairG dw (fun x => back f x a
        (.op (.transpose [] t s) (.cons (.op (.broadcast t s) (.cons ct .nil)) .nil)))
    rw [← hb _ dw]
    simp only [Expr.eval, Exprs.eval, FOp.meaning, Index.fst_nil, Index.snd_nil, Index.append_nil]
    rw [Index.sum_append]
    simp only [Index.fst_append, Index.snd_append, FunLike.coe_sum, Finset.sum_apply,
      Finset.mul_sum]

theorem gradSpec_reshape (s t : Shape) (h : s.size = t.size) (a : Expr Γ s)
    (ha : GradSpec F f a) : GradSpec F f (Expr.op (.reshape s t h) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  let e : Index t ≃ Index s :=
    (Index.equivFin t).trans ((finCongr h.symm).trans (Index.equivFin s).symm)
  refine ⟨fun i => D (e i), fun i => hD _, fun ct dw => ?_⟩
  show _ = F.pairG dw (fun x => back f x a (.op (.reshape t s h.symm) (.cons ct .nil)))
  rw [← hb _ dw]
  simp only [Expr.eval, Exprs.eval, FOp.meaning]
  refine Fintype.sum_equiv e _ _ fun i => ?_
  have : (Index.equivFin t).symm (Fin.cast h.symm.symm (Index.equivFin s (e i))) = i := by
    simp [e, finCongr_apply]
  rw [this]

theorem sum_rev3 {α β γ : Type} [Fintype α] [Fintype β] [Fintype γ] (f : α → β → γ → ℝ) :
    ∑ a, ∑ b, ∑ c, f a b c = ∑ c, ∑ b, ∑ a, f a b c :=
  calc ∑ a, ∑ b, ∑ c, f a b c = ∑ b, ∑ a, ∑ c, f a b c := Finset.sum_comm
    _ = ∑ b, ∑ c, ∑ a, f a b c := Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ c, ∑ b, ∑ a, f a b c := Finset.sum_comm

theorem gradSpec_contract (q m k n : Shape) (a : Expr Γ (q ++ (m ++ k))) (b : Expr Γ (q ++ (k ++ n)))
    (ha : GradSpec F f a) (hb : GradSpec F f b) :
    GradSpec F f (Expr.op (.contract q m k n) (.cons a (.cons b .nil))) := by
  obtain ⟨DA, hDA, hbA⟩ := ha
  obtain ⟨DB, hDB, hbB⟩ := hb
  refine ⟨fun i => ∑ j : Index k,
      (a.eval (Env.pull f (F.E F.w0)) (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j)) •
        DB (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i)))) +
       b.eval (Env.pull f (F.E F.w0)) (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i)))) •
        DA (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j))),
    fun i => ?_, fun ct dw => ?_⟩
  · show HasFDerivAt (fun w => sumIdx fun j : Index k =>
        a.eval (Env.pull f (F.E w)) (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j)) *
        b.eval (Env.pull f (F.E w)) (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i))))) _ F.w0
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => (hDA _).mul (hDB _)
  · show _ = F.pairG dw (fun x => Expr.bin .add
        (back f x a (.op (.contract q m n k)
          (.cons ct (.cons (.op (.transpose q k n) (.cons (b.rename f) .nil)) .nil))))
        (back f x b (.op (.contract q k m n)
          (.cons (.op (.transpose q m k) (.cons (a.rename f) .nil)) (.cons ct .nil)))))
    rw [F.pairG_add,
      ← hbA _ dw, ← hbB _ dw]
    symm
    simp only [Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.sum_append, Index.fst_append,
      Expr.eval_rename_pull,
      Index.snd_append, FunLike.coe_sum, Finset.sum_apply,
      add_apply, smul_apply, smul_eq_mul,
      Finset.mul_sum, Finset.sum_mul, mul_add, Finset.sum_add_distrib]
    conv_rhs => rw [add_comm]
    congr 1
    · exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    · exact Finset.sum_congr rfl fun _ _ => by
        rw [sum_rev3]
        exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
          Finset.sum_congr rfl fun _ _ => by ring

end Ops

/-! ## Variables the backward pass does not reach -/

/-- The variables `z` and `x` differ: `Idx.pick` passes nothing from `z` to `x`. -/
def Idx.Apart {Δ : Ctx} {t s : Shape} (z : Idx Δ (.tensor t)) (x : Idx Δ (.tensor s)) : Prop :=
  ∀ {α : Shape → Type} (zero : (s : Shape) → α s) (c : α t), Idx.pick zero z x c = zero s

/-- No variable of `e`, renamed by `f`, is `x`. -/
def Misses {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ) (x : Idx Δ (.tensor sx)) : Prop :=
  ∀ {s : Shape} (y : Idx Γ (.tensor s)), Idx.Apart (f y) x

theorem Misses.lift {Γ Δ : Ctx} {sx : Shape} {k : Kind} {f : Rename Γ Δ} {x : Idx Δ (.tensor sx)}
    (h : Misses f x) : Misses (Rename.lift (k := k) f) (.there x) := by
  intro _ y α zero c
  cases y with
  | here => rfl
  | there y => exact h y zero c

theorem Misses.there {Γ Δ : Ctx} {sx : Shape} {k : Kind} {f : Rename Γ Δ} {x : Idx Δ (.tensor sx)}
    (h : Misses f x) : Misses (Δ := k :: Δ) (fun y => .there (f y)) (.there x) :=
  fun y _ zero c => h y zero c

theorem misses_here {Γ Δ : Ctx} {t : Shape} (f : Rename Γ Δ) :
    Misses (Δ := .tensor t :: Δ) (fun y => .there (f y)) .here := fun _ _ _ _ => rfl

mutual

/-- **The backward pass toward a variable `e` does not reach is `0`.** -/
theorem back_zero {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ) (x : Idx Δ (.tensor sx)) (h : Misses f x) :
    (ρ : Env Δ) → {t : Shape} → (e : Expr Γ t) → (ct : Expr Δ t) → ∀ i, (back f x e ct).eval ρ i = 0
  | ρ, _, .var y, ct, i => by
    show (Idx.pick (fun s => Expr.cst s 0) (f y) x ct).eval ρ i = 0
    rw [h y (fun s => Expr.cst s 0) ct]
    simp
  | ρ, _, .op o args, ct, i => backOp_zero f x h ρ o args ct i
  | _, _, .index .., _, _ => by simp [back]
  | ρ, _, .share v body, ct, i => by
    show (Expr.bin .add (back (Rename.lift f) (.there x) body ct.weaken)
      (back (fun y => .there (f y)) (.there x) v
        (back (Rename.lift f) .here body ct.weaken))).eval ((v.rename f).eval ρ, ρ) i = 0
    simp only [eval_bin]
    erw [back_zero (Rename.lift f) (.there x) h.lift _ body _ i,
      back_zero (Δ := Kind.tensor _ :: Δ) (fun y => .there (f y)) (.there x)
        (Misses.there (k := Kind.tensor _) h) _ v _ i]
    simp [BinaryFn.eval]
  | _, _, .loop .., _, _ => by simp [back]

/-- The backward pass through one operation toward a variable it does not reach is `0`. -/
theorem backOp_zero {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ) (x : Idx Δ (.tensor sx))
    (h : Misses f x) : (ρ : Env Δ) → {ins : List Shape} → {t : Shape} → (o : FOp ins t) →
    (args : Exprs Γ ins) → (ct : Expr Δ t) → ∀ i, (backOp f x o args ct).eval ρ i = 0
  | _, _, _, .const .., .nil, _, _ => by simp [backOp]
  | _, _, _, .eye _, .nil, _, _ => by simp [backOp]
  | ρ, _, _, .unary .., .cons a .nil, _, i => back_zero f x h ρ a _ i
  | ρ, _, _, .binary g _, .cons a (.cons c .nil), ct, i => by
    show (Expr.bin .add (back f x a (pullLeft g (a.rename f) (c.rename f) ct))
      (back f x c (pullRight g (a.rename f) (c.rename f) ct))).eval ρ i = 0
    simp only [eval_bin]
    rw [back_zero f x h ρ a _ i, back_zero f x h ρ c _ i]
    simp [BinaryFn.eval]
  | ρ, _, _, .broadcast .., .cons a .nil, _, i => back_zero f x h ρ a _ i
  | ρ, _, _, .contract q m k n, .cons a (.cons c .nil), ct, i => by
    show (Expr.bin .add
      (back f x a (.op (.contract q m n k)
        (.cons ct (.cons (.op (.transpose q k n) (.cons (c.rename f) .nil)) .nil))))
      (back f x c (.op (.contract q k m n)
        (.cons (.op (.transpose q m k) (.cons (a.rename f) .nil)) (.cons ct .nil))))).eval ρ i = 0
    simp only [eval_bin]
    rw [back_zero f x h ρ a _ i, back_zero f x h ρ c _ i]
    simp [BinaryFn.eval]
  | ρ, _, _, .transpose .., .cons a .nil, _, i => back_zero f x h ρ a _ i
  | ρ, _, _, .sum .., .cons a .nil, _, i => back_zero f x h ρ a _ i
  | ρ, _, _, .reshape .., .cons a .nil, _, i => back_zero f x h ρ a _ i

end

/-! ## Shared values -/

/-- The derivatives of a family with one more variable in front, whose derivative is `Dv`. -/
def Family.extendD {Δ : Ctx} {t : Shape} (F : Family W Δ) (Dv : W →L[ℝ] Value t) :
    {s : Shape} → Idx (.tensor t :: Δ) (.tensor s) → (W →L[ℝ] Value s)
  | _, .here => Dv
  | _, .there x => F.D x

/-- The family in which a shared value `V w` of shape `t`, with derivative `Dv`, is one more
variable in front: the environment the body of a `share` sees. -/
noncomputable def Family.extend {Δ : Ctx} {t : Shape} (F : Family W Δ) (V : W → Value t)
    (Dv : W →L[ℝ] Value t) (hv : HasFDerivAt V Dv F.w0) : Family W (.tensor t :: Δ) where
  E w := (V w, F.E w)
  w0 := F.w0
  D := F.extendD Dv
  hD x := by
    cases x with
    | here => exact hv
    | there x => exact F.hD x

theorem Env.pull_lift {Γ Δ : Ctx} {k : Kind} (f : Rename Γ Δ) (a : k.Val) (ρ : Env Δ) :
    Env.pull (Rename.lift (k := k) f) ((a, ρ) : Env (k :: Δ)) = (a, Env.pull f ρ) :=
  Env.ext fun x => by
    cases x with
    | here => exact Env.get_pull _ _ .here
    | there x => exact (Env.get_pull _ _ (.there x)).trans (Env.get_pull f ρ x).symm

theorem Env.pull_there {Γ Δ : Ctx} {k : Kind} (f : Rename Γ Δ) (a : k.Val) (ρ : Env Δ) :
    Env.pull (Δ := k :: Δ) (fun y => .there (f y)) (a, ρ) = Env.pull f ρ :=
  Env.ext fun x => (Env.get_pull _ _ x).trans (Env.get_pull f ρ x).symm

/-! ## Every program made of operations and shared values -/

mutual

/-- **The backward pass computes the transpose of the derivative**, along every family of
environments and renaming, for every program made of operations and shared values that are
differentiable at their inputs. -/
theorem back_spec : ∀ {Γ Δ : Ctx} (F : Family W Δ) (f : Rename Γ Δ) {t : Shape} (e : Expr Γ t),
    Supported e = true → DiffAt (Env.pull f (F.E F.w0)) e → GradSpec F f e
  | _, _, _, _, _, .var y, _, _ => gradSpec_var y
  | _, _, F, f, _, .op o args, hs, hm =>
    backOp_spec F f o args (by simpa [Supported] using hs) hm
  | _, _, _, _, _, .index .., hs, _ => by simp [Supported] at hs
  | _, _, _, _, _, .loop .., hs, _ => by simp [Supported] at hs
  | _, Δ, F, f, _, .share (t := t) v body, hs, hm => by
    simp only [Supported, Bool.and_eq_true] at hs
    obtain ⟨DV, hDV, -⟩ := back_spec F f v hs.1 hm.1
    let Dv : W →L[ℝ] Value t := ContinuousLinearMap.pi DV
    have hv : HasFDerivAt (fun w => v.eval (Env.pull f (F.E w))) Dv F.w0 :=
      hasFDerivAt_pi.2 fun i => hDV i
    let F' := F.extend (fun w => v.eval (Env.pull f (F.E w))) Dv hv
    have hpb : ∀ w, Env.pull (Rename.lift f) (F'.E w) =
        (v.eval (Env.pull f (F.E w)), Env.pull f (F.E w)) := fun w => Env.pull_lift f _ _
    have hpv : ∀ w, Env.pull (fun y => Idx.there (f y)) (F'.E w) = Env.pull f (F.E w) :=
      fun w => Env.pull_there f _ _
    obtain ⟨DB, hDB, hbB⟩ := back_spec F' (Rename.lift f) body hs.2 (by rw [hpb]; exact hm.2)
    obtain ⟨DV', hDV', hbV'⟩ := back_spec F' (fun y => .there (f y)) v hs.1
      (by rw [hpv]; exact hm.1)
    have hsame : ∀ i, DV' i = DV i := fun i => by
      have hfun : (fun w => v.eval (Env.pull (fun y => Idx.there (f y)) (F'.E w)) i) =
          fun w => v.eval (Env.pull f (F.E w)) i := funext fun w => by rw [hpv]
      exact (hDV' i).unique (hfun ▸ hDV i)
    refine ⟨DB, fun i => ?_, fun ct dw => ?_⟩
    · have hfun : (fun w => body.eval (Env.pull (Rename.lift f) (F'.E w)) i) =
          fun w => (Expr.share v body).eval (Env.pull f (F.E w)) i := funext fun w => by
        rw [hpb]
        rfl
      exact hfun ▸ hDB i
    have hce : ct.eval (F.E F.w0) = ct.weaken.eval (F'.E F'.w0) :=
      (Expr.eval_weaken (k := .tensor t) ct (F.E F.w0) (v.eval (Env.pull f (F.E F.w0)))).symm
    rw [hce, hbB ct.weaken dw]
    let c := back (Rename.lift f) .here body ct.weaken
    have hv0 := hbV' c dw
    have hzero : ∀ j, (back (fun y => Idx.there (f y)) .here v c).eval (F'.E F'.w0) j = 0 :=
      back_zero _ _ (misses_here f) _ v c
    have hE0 : F'.E F'.w0 = ((v.rename f).eval (F.E F.w0), F.E F.w0) := by
      show (v.eval (Env.pull f (F.E F.w0)), F.E F.w0) = _
      rw [Expr.eval_rename_pull]
    unfold Family.pairG at hv0 ⊢
    simp only [Ctx.sumVars] at hv0 ⊢
    simp only [hzero, zero_mul, Finset.sum_const_zero, zero_add] at hv0
    have hhere : ∑ j, c.eval (F'.E F'.w0) j * F'.D .here dw j =
        ∑ i, c.eval (F'.E F'.w0) i * DV' i dw := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hsame j]
      rfl
    rw [hhere, hv0, ← Ctx.sumVars_add]
    refine Ctx.sumVars_congr Δ fun x => ?_
    show _ = ∑ j, (Expr.bin .add (back (Rename.lift f) (.there x) body ct.weaken)
      (back (fun y => .there (f y)) (.there x) v c)).eval ((v.rename f).eval (F.E F.w0), F.E F.w0) j *
        F.D x dw j
    rw [← hE0]
    simp only [eval_bin]
    simp only [BinaryFn.eval, add_mul, Finset.sum_add_distrib]
    rw [add_comm]
    rfl

/-- The backward pass through an operation computes the transpose of its derivative. -/
theorem backOp_spec : ∀ {Γ Δ : Ctx} (F : Family W Δ) (f : Rename Γ Δ) {ins : List Shape}
    {t : Shape} (o : FOp ins t) (args : Exprs Γ ins), SupportedArgs args = true →
    DiffAtOp (Env.pull f (F.E F.w0)) o args → GradSpec F f (Expr.op o args)
  | _, _, _, _, _, _, .const .., .nil, _, _ => gradSpec_const _
  | _, _, _, _, _, _, .eye _, .nil, _, _ => gradSpec_const _
  | _, _, F, f, _, _, .unary g _, .cons a .nil, hs, hm =>
    gradSpec_unary g a (back_spec F f a (by simpa [SupportedArgs] using hs) hm.1) hm.2
  | _, _, F, f, _, _, .binary g _, .cons a (.cons c .nil), hs, hm => by
    simp only [SupportedArgs, Bool.and_true, Bool.and_eq_true] at hs
    exact gradSpec_binary g a c (back_spec F f a hs.1 hm.1) (back_spec F f c hs.2 hm.2.1) hm.2.2
  | _, _, F, f, _, _, .broadcast p t, .cons a .nil, hs, hm =>
    gradSpec_broadcast p t a (back_spec F f a (by simpa [SupportedArgs] using hs) hm)
  | _, _, F, f, _, _, .contract q m k n, .cons a (.cons c .nil), hs, hm => by
    simp only [SupportedArgs, Bool.and_true, Bool.and_eq_true] at hs
    exact gradSpec_contract q m k n a c (back_spec F f a hs.1 hm.1) (back_spec F f c hs.2 hm.2)
  | _, _, F, f, _, _, .transpose q s t, .cons a .nil, hs, hm =>
    gradSpec_transpose q s t a (back_spec F f a (by simpa [SupportedArgs] using hs) hm)
  | _, _, F, f, _, _, .sum s t, .cons a .nil, hs, hm =>
    gradSpec_sum s t a (back_spec F f a (by simpa [SupportedArgs] using hs) hm)
  | _, _, F, f, _, _, .reshape s t h, .cons a .nil, hs, hm =>
    gradSpec_reshape s t h a (back_spec F f a (by simpa [SupportedArgs] using hs) hm)

end

/-- The derivatives of the family in which only the innermost variable varies. -/
def Family.singleD {Γ : Ctx} {sx : Shape} :
    {s : Shape} → Idx (.tensor sx :: Γ) (.tensor s) → (Value sx →L[ℝ] Value s)
  | _, .here => ContinuousLinearMap.id ℝ (Value sx)
  | _, .there _ => 0

/-- The family in which only the innermost variable varies: `w` in front of `ρ`. -/
noncomputable def Family.single {Γ : Ctx} {sx : Shape} (ρ : Env Γ) (v : Value sx) :
    Family (Value sx) (.tensor sx :: Γ) where
  E w := (w, ρ)
  w0 := v
  D := Family.singleD
  hD x := by
    cases x with
    | here => exact hasFDerivAt_id v
    | there x => exact hasFDerivAt_const (x.get ρ) v

theorem Env.pull_id {Γ : Ctx} (ρ : Env Γ) : Env.pull (fun y => y) ρ = ρ :=
  Env.ext fun x => Env.get_pull _ _ x

/-- **The backward pass computes the gradient** of a scalar program made of operations and shared
values that are differentiable at their inputs, with respect to its innermost variable. -/
theorem back_gradient {Γ : Ctx} {sx : Shape} {ρ : Env Γ} {v : Value sx} (e : Expr (.tensor sx :: Γ) [])
    (hs : Supported e = true) (hm : DiffAt (v, ρ) e) :
    (back (fun y => y) .here e (.cst [] 1)).eval (v, ρ) =
      gradientOf (fun w => e.eval (w, ρ) ()) v := by
  obtain ⟨D, hD, hb⟩ := back_spec (Family.single ρ v) (fun y => y) e hs
    (by rw [show (Family.single ρ v).E (Family.single ρ v).w0 = (v, ρ) from rfl, Env.pull_id]
        exact hm)
  funext i
  have hD0 : HasFDerivAt (fun w => e.eval ((w, ρ) : Env (.tensor sx :: Γ)) ()) (D ()) v := by
    have := hD ()
    simp only [Family.single, Env.pull_id] at this
    exact this
  rw [gradientOf, hD0.fderiv]
  have h := hb (.cst [] 1) (Pi.single i 1)
  unfold Family.pairG at h
  simp only [Ctx.sumVars] at h
  rw [Ctx.sumVars_zero Γ _ fun _ => by simp [Family.single, Family.singleD]] at h
  simp only [Family.single, Family.singleD, ContinuousLinearMap.id_apply, Pi.single_apply, mul_ite,
    mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true, add_zero] at h
  have h' : (back (fun y => y) .here e (.cst [] 1)).eval (v, ρ) i =
      ∑ u : Unit, ((1 : ℚ) : ℝ) * (D u) (Pi.single i 1) := h.symm
  rw [h']
  simp

end Axle
