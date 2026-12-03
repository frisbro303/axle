import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Axle.Program.Backward

/-! # The backward pass computes the gradient

`back_spec`: for a program made of operations and shared values whose operations are all
differentiable at their inputs (`DiffAt`), each output coordinate has a derivative along a family of
environments, and the backward pass computes the transpose of those derivatives: for every
cotangent `ct` and direction `dw`, it adds `⟨ct, D dw⟩` to the pairing of the cotangents of the
variables with their tangents (`BackPass`). For a scalar program and `ct = 1`, this says the backward pass computes the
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

theorem Env.pull_id {Γ : Ctx} (ρ : Env Γ) : Env.pull (fun y => y) ρ = ρ :=
  Env.ext fun x => Env.get_pull _ _ x

theorem Env.pull_comp {Γ Δ Ξ : Ctx} (f : Rename Γ Δ) (g : Rename Δ Ξ) (ρ : Env Ξ) :
    Env.pull (fun z => g (f z)) ρ = Env.pull f (Env.pull g ρ) :=
  Env.ext fun x => by rw [Env.get_pull, Env.get_pull, Env.get_pull]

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


/-- The cotangents `G`, in `ρ`, paired with the tangents of the variables along `dw`. -/
noncomputable def Family.pair {Γ Ξ : Ctx} (F : Family W Γ) (ρ : Env Ξ) (G : Cot Γ Ξ) (dw : W) : ℝ :=
  Ctx.sumVars Γ fun x => ∑ j, (G x).eval ρ j * F.D x dw j

/-- **The backward pass of `e` computes the transpose of `D`**, its derivatives along the family:
from cotangents `G` and the cotangent `ct` of `e`, in an environment `ρ` whose variables have, at
`e`'s variables, the values of the family, it passes on cotangents `G'` in a larger environment
`ρ'`, whose pairing with the tangents along any `dw` adds `⟨ct, D dw⟩` to that of `G`. -/
def BackPass {Γ : Ctx} (F : Family W Γ) {t : Shape} (e : Expr Γ t) (D : Index t → (W →L[ℝ] ℝ)) :
    Prop :=
  ∀ {Ξ : Ctx} (f : Rename Γ Ξ) (ρ : Env Ξ), Env.pull f ρ = F.E F.w0 →
    ∀ (ct : Expr Ξ t) (G : Cot Γ Ξ) (r : Shape), ∃ (Ξ' : Ctx) (g : Rename Ξ Ξ') (ρ' : Env Ξ')
      (G' : Cot Γ Ξ'), Env.pull g ρ' = ρ ∧
      (∀ K : Then Γ Ξ r, (backK f e ct G K).eval ρ = (K g G').eval ρ') ∧
      ∀ dw, F.pair ρ' G' dw = F.pair ρ G dw + ∑ i, ct.eval ρ i * D i dw

/-- **`e` has derivatives `D i` along the family, and its backward pass computes their
transpose** (`BackPass`). -/
def BackSpec {Γ : Ctx} (F : Family W Γ) {t : Shape} (e : Expr Γ t) : Prop :=
  ∃ D : Index t → (W →L[ℝ] ℝ),
    (∀ i, HasFDerivAt (fun w => e.eval (F.E w) i) (D i) F.w0) ∧ BackPass F e D

/-- Changing one term of a sum over variables, by `δ`, changes the sum by `δ`. -/
theorem Ctx.sumVars_upd {α : Shape → Type} {t : Shape} (h : α t → α t) (δ : ℝ) :
    {Γ : Ctx} → (y : Idx Γ (.tensor t)) → (K : ∀ {s : Shape}, Idx Γ (.tensor s) → α s → ℝ) →
    (A : ∀ {s : Shape}, Idx Γ (.tensor s) → α s) → K y (h (A y)) = K y (A y) + δ →
    Ctx.sumVars Γ (fun z => K z (Idx.upd h y z (A z))) = Ctx.sumVars Γ (fun z => K z (A z)) + δ
  | _ :: Γ, .here, K, A, hK => by
    simp only [Ctx.sumVars, Idx.upd, hK]
    ring
  | .tensor _ :: Γ, .there y, K, A, hK => by
    simp only [Ctx.sumVars, Idx.upd]
    rw [Ctx.sumVars_upd h δ y (fun z => K (.there z)) (fun z => A (.there z)) hK]
    ring
  | .counter :: Γ, .there y, K, A, hK => by
    simp only [Ctx.sumVars, Idx.upd]
    exact Ctx.sumVars_upd h δ y (fun z => K (.there z)) (fun z => A (.there z)) hK

theorem Family.pair_add {Γ Ξ : Ctx} (F : Family W Γ) (ρ : Env Ξ) (G : Cot Γ Ξ) {t : Shape}
    (y : Idx Γ (.tensor t)) (c : Expr Ξ t) (dw : W) :
    F.pair ρ (Cot.add G y c) dw = F.pair ρ G dw + ∑ i, c.eval ρ i * F.D y dw i := by
  unfold Family.pair Cot.add
  exact Ctx.sumVars_upd (α := Expr Ξ) (fun a => Expr.bin .add a c) (∑ i, c.eval ρ i * F.D y dw i) y
    (fun z a => ∑ j, a.eval ρ j * F.D z dw j) (fun z => G z) (by
      show ∑ j, ((G y).eval ρ j + c.eval ρ j) * _ = _
      simp [add_mul, Finset.sum_add_distrib])

theorem Family.pair_zero {Γ Ξ : Ctx} (F : Family W Γ) (ρ : Env Ξ) (dw : W) :
    F.pair ρ Cot.zero dw = 0 :=
  Ctx.sumVars_zero Γ _ fun _ => by
    show ∑ j, (fun _ => (((0 : ℚ)) : ℝ)) j * _ = 0
    simp

theorem Family.pair_weaken {Γ Ξ : Ctx} {k : Kind} (F : Family W Γ) (a : k.Val) (ρ : Env Ξ)
    (G : Cot Γ Ξ) (dw : W) :
    F.pair ((a, ρ) : Env (k :: Ξ)) (fun y => (G y).weaken) dw = F.pair ρ G dw :=
  Ctx.sumVars_congr Γ fun x => by
    rw [Expr.eval_weaken]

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

/-- Differentiable once: what `DiffAt` asks, Mathlib's `DifferentiableAt`. -/
def Smoothness.differentiable : Smoothness where
  un f y := DifferentiableAt ℝ f.eval y
  bin f a b := DifferentiableAt ℝ (fun p : ℝ × ℝ => f.eval p.1 p.2) (a, b)
  un_total f _ hf := f.differentiableAt_iff.2 fun h => by
    rcases hf with rfl | rfl <;> rcases h with h | h | h <;> cases h
  bin_total f _ _ hf := f.differentiableAt_iff.2 fun h => absurd h hf

/-- **Every operation of `e` is differentiable at its inputs**, in the environment `ρ`, as Mathlib
defines it (`DifferentiableAt`). Only entrywise functions can fail to be, `|x|`, `Real.sqrt x` and
`sign x` where `x = 0`, and `x / y` where `y = 0`. The others are differentiable everywhere. -/
abbrev DiffAt {Γ : Ctx} (ρ : Env Γ) {t : Shape} (e : Expr Γ t) : Prop := DiffWith .differentiable ρ e

/-- One operation applied to `args` is differentiable at them, and so are the arguments. -/
abbrev DiffAtOp {Γ : Ctx} (ρ : Env Γ) {ins : List Shape} {t : Shape} (o : FOp ins t)
    (args : Exprs Γ ins) : Prop := DiffWithOp .differentiable ρ o args

/-! ## Each operation -/

section Ops

variable {Γ : Ctx} {F : Family W Γ}

/-- The backward pass of `e` that passes the cotangent `P f ct` to the backward pass of its
argument `a`, whose derivatives `Da` give `e`'s derivatives `De` by the identity `hP`. -/
theorem backPass_one {t s : Shape} {e : Expr Γ t} {a : Expr Γ s} {Da De : _}
    (P : ∀ {Ξ : Ctx}, Rename Γ Ξ → Expr Ξ t → Expr Ξ s)
    (hK : ∀ {Ξ : Ctx} (f : Rename Γ Ξ) (ct : Expr Ξ t) (G : Cot Γ Ξ) (r : Shape) (K : Then Γ Ξ r),
      backK f e ct G K = backK f a (P f ct) G K)
    (hP : ∀ {Ξ : Ctx} (f : Rename Γ Ξ) (ρ : Env Ξ), Env.pull f ρ = F.E F.w0 → ∀ ct dw,
      ∑ i, ct.eval ρ i * De i dw = ∑ j, (P f ct).eval ρ j * Da j dw)
    (ha : BackPass F a Da) : BackPass F e De := by
  intro Ξ f ρ hρ ct G r
  obtain ⟨Ξ', g, ρ', G', hg, hev, hp⟩ := ha f ρ hρ (P f ct) G r
  exact ⟨Ξ', g, ρ', G', hg, fun K => by rw [hK]; exact hev K,
    fun dw => by rw [hp, hP f ρ hρ]⟩

/-- The backward pass of `e` that passes the cotangents `Pa f ct` and `Pb f ct` to the backward
passes of its arguments `a` and `b`, one after the other. -/
theorem backPass_two {t sa sb : Shape} {e : Expr Γ t} {a : Expr Γ sa} {b : Expr Γ sb}
    {Da Db De : _}
    (Pa : ∀ {Ξ : Ctx}, Rename Γ Ξ → Expr Ξ t → Expr Ξ sa)
    (Pb : ∀ {Ξ : Ctx}, Rename Γ Ξ → Expr Ξ t → Expr Ξ sb)
    (hK : ∀ {Ξ : Ctx} (f : Rename Γ Ξ) (ct : Expr Ξ t) (G : Cot Γ Ξ) (r : Shape) (K : Then Γ Ξ r),
      backK f e ct G K = backK f a (Pa f ct) G fun h G1 =>
        backK (fun y => h (f y)) b ((Pb f ct).rename h) G1 fun h' G2 => K (fun z => h' (h z)) G2)
    (hP : ∀ {Ξ : Ctx} (f : Rename Γ Ξ) (ρ : Env Ξ), Env.pull f ρ = F.E F.w0 → ∀ ct dw,
      ∑ i, ct.eval ρ i * De i dw =
        ∑ j, (Pa f ct).eval ρ j * Da j dw + ∑ j, (Pb f ct).eval ρ j * Db j dw)
    (ha : BackPass F a Da) (hb : BackPass F b Db) : BackPass F e De := by
  intro Ξ f ρ hρ ct G r
  obtain ⟨Ξ1, h, ρ1, G1, hh, hev1, hp1⟩ := ha f ρ hρ (Pa f ct) G r
  have hρ1 : Env.pull (fun y => h (f y)) ρ1 = F.E F.w0 := by rw [Env.pull_comp, hh, hρ]
  obtain ⟨Ξ2, h', ρ2, G2, hh', hev2, hp2⟩ := hb (fun y => h (f y)) ρ1 hρ1 ((Pb f ct).rename h) G1 r
  refine ⟨Ξ2, fun z => h' (h z), ρ2, G2, by rw [Env.pull_comp, hh', hh], fun K => ?_, fun dw => ?_⟩
  · rw [hK, hev1]
    exact hev2 _
  · rw [hp2, hp1, add_assoc, hP f ρ hρ]
    simp only [Expr.eval_rename_pull, hh]

theorem backSpec_const {t : Shape} (o : FOp [] t) : BackSpec F (Expr.op o .nil) := by
  refine ⟨fun _ => 0, fun i => ?_, fun f ρ _ ct G r =>
    ⟨_, fun z => z, ρ, G, Env.pull_id ρ, fun K => by cases o <;> rfl, fun dw => by simp⟩⟩
  show HasFDerivAt (fun _ : W => o.meaning () i) 0 F.w0
  exact hasFDerivAt_const _ _

theorem backSpec_var {t : Shape} (y : Idx Γ (.tensor t)) : BackSpec F (Expr.var y) := by
  refine ⟨fun i => (ContinuousLinearMap.proj i).comp (F.D y), fun i => ?_, fun f ρ _ ct G r =>
    ⟨_, fun z => z, ρ, Cot.add G y ct, Env.pull_id ρ, fun K => rfl,
      fun dw => by rw [F.pair_add]; rfl⟩⟩
  show HasFDerivAt (fun w => y.get (F.E w) i) _ F.w0
  exact (hasFDerivAt_apply i _).comp F.w0 (F.hD y)

theorem backSpec_unary {s : Shape} (g : UnaryFn) (a : Expr Γ s) (ha : BackSpec F a)
    (hd : ∀ i, DifferentiableAt ℝ g.eval (a.eval (F.E F.w0) i)) :
    BackSpec F (Expr.op (.unary g s) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => g.deriv (a.eval (F.E F.w0) i) • D i,
    fun i => by
      show HasFDerivAt (fun w => g.eval (a.eval (F.E w) i)) _ F.w0
      exact (g.hasDerivAt (hd i)).comp_hasFDerivAt F.w0 (hD i),
    backPass_one (fun f ct => pullUnary g (a.rename f) ct) (fun _ _ _ _ _ => rfl)
      (fun f ρ hρ ct dw => ?_) hb⟩
  simp only [eval_pullUnary, Expr.eval_rename_pull, hρ, smul_apply,
    smul_eq_mul]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem backSpec_binary {s : Shape} (g : BinaryFn) (a c : Expr Γ s) (ha : BackSpec F a)
    (hc : BackSpec F c)
    (hd : ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => g.eval p.1 p.2)
      (a.eval (F.E F.w0) i, c.eval (F.E F.w0) i)) :
    BackSpec F (Expr.op (.binary g s) (.cons a (.cons c .nil))) := by
  obtain ⟨DA, hDA, hbA⟩ := ha
  obtain ⟨DC, hDC, hbC⟩ := hc
  refine ⟨fun i => g.derivLeft (a.eval (F.E F.w0) i) (c.eval (F.E F.w0) i) • DA i +
      g.derivRight (a.eval (F.E F.w0) i) (c.eval (F.E F.w0) i) • DC i,
    fun i => g.hasFDerivAt (hDA i) (hDC i) (hd i),
    backPass_two (fun f ct => pullLeft g (a.rename f) (c.rename f) ct)
      (fun f ct => pullRight g (a.rename f) (c.rename f) ct) (fun _ _ _ _ _ => rfl)
      (fun f ρ hρ ct dw => ?_) hbA hbC⟩
  simp only [eval_pullLeft, eval_pullRight, Expr.eval_rename_pull, hρ,
    add_apply, smul_apply, smul_eq_mul, mul_add,
    Finset.sum_add_distrib]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => by ring

theorem backSpec_broadcast (p t : Shape) (a : Expr Γ t) (ha : BackSpec F a) :
    BackSpec F (Expr.op (.broadcast p t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => D (Index.snd t i), fun i => hD _,
    backPass_one (fun _ (ct : Expr _ (p ++ t)) =>
        (.op (.sum t p) (.cons (.op (.transpose [] p t) (.cons ct .nil)) .nil) : Expr _ t))
      (fun _ _ _ _ _ => rfl) (fun f ρ _ ct dw => ?_) hb⟩
  simp only [Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.fst_nil, Index.snd_nil,
    Index.append_nil]
  rw [Index.sum_append (s := p) (t := t)]
  simp only [Index.fst_append, Index.snd_append, Finset.sum_mul]
  exact Finset.sum_comm.symm

theorem eval_transpose (q s t : Shape) {Ξ : Ctx} (c : Expr Ξ (q ++ (s ++ t))) (ρ : Env Ξ) :
    (Expr.op (.transpose q s t) (.cons c .nil)).eval ρ =
      fun i => c.eval ρ ((Index.swapEquiv q s t).symm i) := rfl

theorem backSpec_transpose (q s t : Shape) (a : Expr Γ (q ++ (s ++ t))) (ha : BackSpec F a) :
    BackSpec F (Expr.op (.transpose q s t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => D ((Index.swapEquiv q s t).symm i), fun i => hD _,
    backPass_one (fun _ ct => .op (.transpose q t s) (.cons ct .nil)) (fun _ _ _ _ _ => rfl)
      (fun f ρ _ ct dw => ?_) hb⟩
  rw [eval_transpose]
  refine (Fintype.sum_equiv (Index.swapEquiv q s t) _ _ fun i => ?_).symm
  simp only [Equiv.symm_apply_apply]
  rfl

theorem backSpec_sum (s t : Shape) (a : Expr Γ (s ++ t)) (ha : BackSpec F a) :
    BackSpec F (Expr.op (.sum s t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => ∑ j, D (Index.append t i j), fun i => ?_,
    backPass_one (fun _ (ct : Expr _ s) =>
        (.op (.transpose [] t s) (.cons (.op (.broadcast t s) (.cons ct .nil)) .nil) : Expr _ (s ++ t)))
      (fun _ _ _ _ _ => rfl) (fun f ρ _ ct dw => ?_) hb⟩
  · show HasFDerivAt (fun w => sumIdx fun j => a.eval (F.E w) (Index.append t i j)) _ F.w0
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => hD _
  · simp only [Expr.eval, Exprs.eval, FOp.meaning, Index.fst_nil, Index.snd_nil, Index.append_nil]
    rw [Index.sum_append (s := s) (t := t)]
    simp only [Index.fst_append, Index.snd_append, FunLike.coe_sum, Finset.sum_apply,
      Finset.mul_sum]

theorem backSpec_reshape (s t : Shape) (h : s.size = t.size) (a : Expr Γ s)
    (ha : BackSpec F a) : BackSpec F (Expr.op (.reshape s t h) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  let e : Index t ≃ Index s :=
    (Index.equivFin t).trans ((finCongr h.symm).trans (Index.equivFin s).symm)
  refine ⟨fun i => D (e i), fun i => hD _,
    backPass_one (fun _ ct => .op (.reshape t s h.symm) (.cons ct .nil)) (fun _ _ _ _ _ => rfl)
      (fun f ρ _ ct dw => ?_) hb⟩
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

theorem Index.sum_blocks {x y : Shape} (sw : Bool) (f : Index (Shape.blocks sw x y) → ℝ) :
    ∑ z, f z = ∑ i, ∑ j, f (Index.blocks sw i j) := by
  cases sw
  · exact Index.sum_append f
  · exact (Index.sum_append f).trans Finset.sum_comm

theorem eval_pullContractLeft (q m k n : Shape) (lt rt : Bool) {Ξ : Ctx}
    (b : Expr Ξ (q ++ Shape.blocks rt k n)) (ct : Expr Ξ (q ++ (m ++ n))) (ρ : Env Ξ)
    (p : Index q) (i : Index m) (l : Index k) :
    (pullContractLeft q m k n lt rt b ct).eval ρ
        (Index.append (Shape.blocks lt m k) p (Index.blocks lt i l)) =
      ∑ j : Index n, ct.eval ρ (Index.append (m ++ n) p (Index.append n i j)) *
        b.eval ρ (Index.append (Shape.blocks rt k n) p (Index.blocks rt l j)) := by
  cases lt <;> cases rt <;>
    simp only [pullContractLeft, Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.blocks,
      Shape.blocks, Index.fst_append, Index.snd_append, mul_comm]

theorem eval_pullContractRight (q m k n : Shape) (lt rt : Bool) {Ξ : Ctx}
    (a : Expr Ξ (q ++ Shape.blocks lt m k)) (ct : Expr Ξ (q ++ (m ++ n))) (ρ : Env Ξ)
    (p : Index q) (l : Index k) (j : Index n) :
    (pullContractRight q m k n lt rt a ct).eval ρ
        (Index.append (Shape.blocks rt k n) p (Index.blocks rt l j)) =
      ∑ i : Index m, a.eval ρ (Index.append (Shape.blocks lt m k) p (Index.blocks lt i l)) *
        ct.eval ρ (Index.append (m ++ n) p (Index.append n i j)) := by
  cases lt <;> cases rt <;>
    simp only [pullContractRight, Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.blocks,
      Shape.blocks, Index.fst_append, Index.snd_append, mul_comm]

theorem backSpec_contract (q m k n : Shape) (lt rt : Bool) (a : Expr Γ (q ++ Shape.blocks lt m k))
    (b : Expr Γ (q ++ Shape.blocks rt k n)) (ha : BackSpec F a) (hb : BackSpec F b) :
    BackSpec F (Expr.op (.contract q m k n lt rt) (.cons a (.cons b .nil))) := by
  obtain ⟨DA, hDA, hbA⟩ := ha
  obtain ⟨DB, hDB, hbB⟩ := hb
  let ia (p : Index q) (i : Index m) (l : Index k) : Index (q ++ Shape.blocks lt m k) :=
    Index.append (Shape.blocks lt m k) p (Index.blocks lt i l)
  let ib (p : Index q) (l : Index k) (j : Index n) : Index (q ++ Shape.blocks rt k n) :=
    Index.append (Shape.blocks rt k n) p (Index.blocks rt l j)
  let A := a.eval (F.E F.w0)
  let B := b.eval (F.E F.w0)
  refine ⟨fun x => ∑ l : Index k,
      (A (ia (Index.fst (m ++ n) x) (Index.fst n (Index.snd (m ++ n) x)) l) •
          DB (ib (Index.fst (m ++ n) x) l (Index.snd n (Index.snd (m ++ n) x))) +
        B (ib (Index.fst (m ++ n) x) l (Index.snd n (Index.snd (m ++ n) x))) •
          DA (ia (Index.fst (m ++ n) x) (Index.fst n (Index.snd (m ++ n) x)) l)),
    fun x => ?_,
    backPass_two (fun f ct => pullContractLeft q m k n lt rt (b.rename f) ct)
      (fun f ct => pullContractRight q m k n lt rt (a.rename f) ct)
      (fun _ _ _ _ _ => rfl) (fun f ρ hρ ct dw => ?_) hbA hbB⟩
  · show HasFDerivAt (fun w => sumIdx fun l : Index k =>
        a.eval (F.E w) (ia (Index.fst (m ++ n) x) (Index.fst n (Index.snd (m ++ n) x)) l) *
        b.eval (F.E w) (ib (Index.fst (m ++ n) x) l (Index.snd n (Index.snd (m ++ n) x)))) _ F.w0
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun l _ => (hDA _).mul (hDB _)
  · have hA : ∀ y, (a.rename f).eval ρ y = A y := fun y => by rw [Expr.eval_rename_pull, hρ]
    have hB : ∀ y, (b.rename f).eval ρ y = B y := fun y => by rw [Expr.eval_rename_pull, hρ]
    rw [Index.sum_append (s := q) (t := m ++ n), Index.sum_append (s := q) (t := Shape.blocks lt m k),
      Index.sum_append (s := q) (t := Shape.blocks rt k n)]
    simp only [Index.sum_blocks, Index.sum_append (s := m) (t := n)]
    simp only [eval_pullContractLeft, eval_pullContractRight, hA, hB, Index.fst_append,
      Index.snd_append, FunLike.coe_sum, Finset.sum_apply, add_apply, smul_apply, smul_eq_mul,
      Finset.mul_sum, Finset.sum_mul, mul_add, Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    simp only [Finset.sum_add_distrib]
    rw [add_comm]
    congr 1
    · exact Finset.sum_congr rfl fun _ _ => by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    · rw [sum_rev3]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
        Finset.sum_congr rfl fun _ _ => by ring

end Ops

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

/-! ## Every program made of operations and shared values -/

theorem Family.pair_ext {Γ Ξ : Ctx} {t : Shape} (F : Family W Γ) (V : W → Value t)
    (Dv : W →L[ℝ] Value t) (hv : HasFDerivAt V Dv F.w0) (a : Value t) (ρ : Env Ξ) (G : Cot Γ Ξ)
    (dw : W) : (F.extend V Dv hv).pair ((a, ρ) : Env (.tensor t :: Ξ)) (Cot.ext G) dw = F.pair ρ G dw := by
  show ∑ j, (fun _ => (((0 : ℚ)) : ℝ)) j * _ + _ = _
  simp only [Rat.cast_zero, zero_mul, Finset.sum_const_zero, zero_add]
  exact F.pair_weaken (k := .tensor t) a ρ G dw

mutual

/-- **The backward pass computes the transpose of the derivative**, along every family of
environments, for every program made of operations and shared values that are differentiable at
their inputs. -/
theorem back_spec : ∀ {Γ : Ctx} (F : Family W Γ) {t : Shape} (e : Expr Γ t),
    DiffAt (F.E F.w0) e → BackSpec F e
  | _, _, _, .var y, _ => backSpec_var y
  | _, F, _, .op o args, hm => backOpSpec F o args hm
  | _, _, _, .index .., hm => hm.elim
  | _, _, _, .loop .., hm => hm.elim
  | Γ, F, _, .share (t := t) v body, hm => by
    obtain ⟨DV, hDV, hpV⟩ := back_spec F v hm.1
    let Dv : W →L[ℝ] Value t := ContinuousLinearMap.pi DV
    have hv : HasFDerivAt (fun w => v.eval (F.E w)) Dv F.w0 := hasFDerivAt_pi.2 fun i => hDV i
    let F' := F.extend (fun w => v.eval (F.E w)) Dv hv
    obtain ⟨DB, hDB, hpB⟩ := back_spec F' body hm.2
    refine ⟨DB, fun i => hDB i, ?_⟩
    intro Ξ f ρ hρ ct G r
    let ρ1 : Env (.tensor t :: Ξ) := ((v.rename f).eval ρ, ρ)
    have hρ1 : Env.pull (Rename.lift f) ρ1 = F'.E F'.w0 := by
      show Env.pull (Rename.lift f) ρ1 = (v.eval (F.E F.w0), F.E F.w0)
      rw [Env.pull_lift, Expr.eval_rename_pull, hρ]
    obtain ⟨Ξ1, g, ρ2, G1, hg, hev1, hp1⟩ := hpB (Rename.lift f) ρ1 hρ1 ct.weaken (Cot.ext G) r
    let ρ3 : Env (.tensor t :: Ξ1) := ((G1 .here).eval ρ2, ρ2)
    have hthere : Env.pull (Δ := .tensor t :: Ξ) (fun y => Idx.there y) ρ1 = ρ :=
      (Env.pull_there (fun y => y) _ ρ).trans (Env.pull_id ρ)
    have hρ3 : Env.pull (fun y => Idx.there (g (Idx.there (f y)))) ρ3 = F.E F.w0 := by
      rw [Env.pull_there (fun y => g (.there (f y))),
        Env.pull_comp (fun y => Idx.there (f y)) g, hg, Env.pull_there f, hρ]
    obtain ⟨Ξ2, g', ρ4, G2, hg', hev2, hp2⟩ :=
      hpV (fun y => .there (g (.there (f y)))) ρ3 hρ3 (.var .here) (fun y => (G1 (.there y)).weaken) r
    refine ⟨Ξ2, fun z => g' (.there (g (.there z))), ρ4, G2, ?_, fun K => ?_, fun dw => ?_⟩
    · rw [Env.pull_comp (fun z => Idx.there (g (Idx.there z))) g', hg',
        Env.pull_there (fun z => g (.there z)), Env.pull_comp (fun z => Idx.there z) g, hg, hthere]
    · show (backK (Rename.lift f) body ct.weaken (Cot.ext G) fun g G1 =>
          Expr.share (G1 .here) (backK (fun y => .there (g (.there (f y)))) v (.var .here)
            (fun y => (G1 (.there y)).weaken) fun g' G2 => K (fun z => g' (.there (g (.there z)))) G2)).eval
          ρ1 = _
      rw [hev1]
      exact hev2 _
    · rw [hp2, show F.pair ρ3 (fun y => (G1 (.there y)).weaken) dw = F.pair ρ2 (fun y => G1 (.there y)) dw
        from F.pair_weaken (k := .tensor t) _ ρ2 _ dw]
      have hp1' := hp1 dw
      rw [Family.pair_ext] at hp1'
      have hct : ∀ i, ct.weaken.eval ρ1 i = ct.eval ρ i := fun i =>
        congrFun (Expr.eval_weaken (k := .tensor t) ct ρ _) i
      simp only [hct] at hp1'
      rw [← hp1']
      show _ = ∑ j, (G1 .here).eval ρ2 j * DV j dw + F.pair ρ2 (fun y => G1 (.there y)) dw
      rw [add_comm]
      rfl

/-- The backward pass through an operation computes the transpose of its derivative. -/
theorem backOpSpec : ∀ {Γ : Ctx} (F : Family W Γ) {ins : List Shape} {t : Shape} (o : FOp ins t)
    (args : Exprs Γ ins), DiffAtOp (F.E F.w0) o args →
    BackSpec F (Expr.op o args)
  | _, _, _, _, .const .., .nil, _ => backSpec_const _
  | _, _, _, _, .eye _, .nil, _ => backSpec_const _
  | _, F, _, _, .unary g _, .cons a .nil, hm =>
    backSpec_unary g a (back_spec F a hm.1) hm.2
  | _, F, _, _, .binary g _, .cons a (.cons c .nil), hm => by
    exact backSpec_binary g a c (back_spec F a hm.1) (back_spec F c hm.2.1) hm.2.2
  | _, F, _, _, .broadcast p t, .cons a .nil, hm =>
    backSpec_broadcast p t a (back_spec F a hm)
  | _, F, _, _, .contract q m k n lt rt, .cons a (.cons c .nil), hm => by
    exact backSpec_contract q m k n lt rt a c (back_spec F a hm.1) (back_spec F c hm.2)
  | _, F, _, _, .transpose q s t, .cons a .nil, hm =>
    backSpec_transpose q s t a (back_spec F a hm)
  | _, F, _, _, .sum s t, .cons a .nil, hm =>
    backSpec_sum s t a (back_spec F a hm)
  | _, F, _, _, .reshape s t h, .cons a .nil, hm =>
    backSpec_reshape s t h a (back_spec F a hm)

end

theorem Cot.collect_eval {Δ Ξ : Ctx} {sx : Shape} (x : Idx Δ (.tensor sx)) (ρ : Env Ξ)
    (i : Index sx) : {Γ : Ctx} → (f : Rename Γ Δ) → (G : Cot Γ Ξ) →
    (Cot.collect x f G).eval ρ i =
      Ctx.sumVars Γ fun z => (Idx.pick (fun s => Expr.cst s 0) (f z) x (G z)).eval ρ i
  | [], _, _ => by simp [Cot.collect, Ctx.sumVars]
  | .tensor _ :: _, f, G => by
    simp only [Cot.collect, Ctx.sumVars, eval_bin, BinaryFn.eval]
    rw [Cot.collect_eval x ρ i (fun z => f (.there z)) (fun z => G (.there z))]
  | .counter :: _, f, G => Cot.collect_eval x ρ i (fun z => f (.there z)) (fun z => G (.there z))

/-- The cotangent of the innermost variable, read from the cotangents of every variable. -/
theorem Cot.collect_here {Γ Ξ : Ctx} {sx : Shape} (G : Cot (.tensor sx :: Γ) Ξ) (ρ : Env Ξ)
    (i : Index sx) : (Cot.collect .here (fun y => y) G).eval ρ i = (G .here).eval ρ i := by
  rw [Cot.collect_eval]
  simp only [Ctx.sumVars, Idx.pick]
  rw [Ctx.sumVars_zero Γ _ fun _ => by simp, add_zero]


/-- **The backward pass computes the gradient** of a scalar program made of operations and shared
values that are differentiable at their inputs, with respect to its innermost variable. -/
theorem back_gradient {Γ : Ctx} {sx : Shape} {ρ : Env Γ} {v : Value sx} (e : Expr (.tensor sx :: Γ) [])
    (hm : DiffAt (v, ρ) e) :
    (back (fun y => y) .here e (.cst [] 1)).eval (v, ρ) =
      gradientOf (fun w => e.eval (w, ρ) ()) v := by
  obtain ⟨D, hD, hp⟩ := back_spec (Family.single ρ v) e hm
  funext i
  have hD0 : HasFDerivAt (fun w => e.eval ((w, ρ) : Env (.tensor sx :: Γ)) ()) (D ()) v := hD ()
  rw [gradientOf, hD0.fderiv]
  obtain ⟨Ξ', g, ρ', G', -, hev, hpair⟩ := hp (fun y => y) (v, ρ) (Env.pull_id _) (.cst [] 1)
    Cot.zero sx
  show (backK (fun y => y) e (.cst [] 1) Cot.zero fun _ G => Cot.collect .here (fun y => y) G).eval
    (v, ρ) i = _
  rw [hev, Cot.collect_here]
  have h := hpair (Pi.single i 1)
  rw [Family.pair_zero, zero_add] at h
  unfold Family.pair at h
  simp only [Ctx.sumVars] at h
  rw [Ctx.sumVars_zero Γ _ fun _ => by simp [Family.single, Family.singleD]] at h
  simp only [Family.single, Family.singleD, ContinuousLinearMap.id_apply, Pi.single_apply, mul_ite,
    mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true, add_zero] at h
  rw [h]
  show ∑ x : Unit, _ = _
  simp

end Axle
