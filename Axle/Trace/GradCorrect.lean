import Axle.Trace.Grad
import Axle.Trace.Jit

/-! # The backward pass computes the gradient

`back_spec`: for a program made of operations (`Supported`) whose operations are all
differentiable at their inputs (`Smooth`), each output coordinate has a derivative with respect to
`x`, and the backward pass computes the transpose of those derivatives: for every cotangent `ct`
and direction `dv`, `⟨back e ct, dv⟩ = ⟨ct, D dv⟩`. For a scalar program and `ct = 1`, this says the
backward pass computes the gradient (`back_gradient`). The proof goes operation by operation: each
operation's derivative, by Mathlib's calculus, and its pullback, by rearranging sums. -/

namespace Axle

open StableHLO

variable (x : Ident) (sx : Shape) (ρ : NEnv) (v : Value sx)

/-- `e` has derivatives `D i` at `v` with respect to `x`, coordinate by coordinate, and the backward
pass computes their transpose. -/
def GradSpec {t : Shape} (e : Expr t) : Prop :=
  ∃ D : Index t → (Value sx →L[ℝ] ℝ),
    (∀ i, HasFDerivAt (fun w => e.eval (ρ.set sx x w) i) (D i) v) ∧
    ∀ (ct : Expr t) (dv : Value sx),
      ∑ j, (back x sx e ct).eval (ρ.set sx x v) j * dv j =
        ∑ i, ct.eval (ρ.set sx x v) i * D i dv

/-! ## Evaluating the building blocks -/

section Eval

variable {s : Shape} (ρ : NEnv)

@[simp] theorem eval_un (f : UnaryFn) (a : Expr s) :
    (Expr.un f a).eval ρ = fun i => f.eval (a.eval ρ i) := rfl

@[simp] theorem eval_bin (f : BinaryFn) (a b : Expr s) :
    (Expr.bin f a b).eval ρ = fun i => f.eval (a.eval ρ i) (b.eval ρ i) := rfl

@[simp] theorem eval_cst (q : ℚ) : (Expr.cst s q).eval ρ = fun _ => (q : ℝ) := rfl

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

theorem StableHLO.UnaryFn.hasDerivAt (f : UnaryFn) {y : ℝ} (hy : f = .abs ∨ f = .sqrt ∨ f = .sign → y ≠ 0) :
    HasDerivAt f.eval (f.deriv y) y := by
  cases f with
  | negate => exact hasDerivAt_neg y
  | abs => exact hasDerivAt_abs (hy (Or.inl rfl))
  | sqrt => exact Real.hasDerivAt_sqrt (hy (Or.inr (Or.inl rfl)))
  | exponential => exact Real.hasDerivAt_exp y
  | sign => exact hasDerivAt_sign (hy (Or.inr (Or.inr rfl)))

theorem eval_pullUnary {s : Shape} (f : UnaryFn) (a ct : Expr s) (ρ : NEnv) (i : Index s) :
    (pullUnary f a ct).eval ρ i = ct.eval ρ i * f.deriv (a.eval ρ i) := by
  cases f <;> simp [pullUnary, UnaryFn.eval, UnaryFn.deriv, BinaryFn.eval]
  all_goals ring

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

theorem eval_pullLeft {s : Shape} (f : BinaryFn) (a b ct : Expr s) (ρ : NEnv) (i : Index s) :
    (pullLeft f a b ct).eval ρ i = ct.eval ρ i * f.derivLeft (a.eval ρ i) (b.eval ρ i) := by
  cases f <;> simp [pullLeft, BinaryFn.eval, BinaryFn.derivLeft]
  all_goals ring

theorem eval_pullRight {s : Shape} (f : BinaryFn) (a b ct : Expr s) (ρ : NEnv) (i : Index s) :
    (pullRight f a b ct).eval ρ i = ct.eval ρ i * f.derivRight (a.eval ρ i) (b.eval ρ i) := by
  cases f <;> simp [pullRight, BinaryFn.eval, UnaryFn.eval, BinaryFn.derivRight]
  all_goals ring

theorem StableHLO.BinaryFn.hasFDerivAt {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] (f : BinaryFn)
    {A B : E → ℝ} {DA DB : E →L[ℝ] ℝ} {w : E} (hA : HasFDerivAt A DA w) (hB : HasFDerivAt B DB w)
    (hb : f = .divide → B w ≠ 0) :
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

/-! ## Each operation -/

section Ops

variable {x sx ρ v}

theorem gradSpec_arg (t : Shape) (n : Ident) : GradSpec x sx ρ v (Expr.arg (s := t) n) := by
  by_cases h : t = sx ∧ n = x
  · obtain ⟨rfl, rfl⟩ := h
    refine ⟨fun i => ContinuousLinearMap.proj i, fun i => ?_, fun ct dv => ?_⟩
    · have : (fun w : Value t => (Expr.arg (s := t) n).eval (ρ.set t n w) i) = fun w => w i := by
        funext w
        simp [Expr.eval, NEnv.set]
      rw [this]
      exact hasFDerivAt_apply i v
    · simp [back, ContinuousLinearMap.proj_apply]
  · refine ⟨fun _ => 0, fun i => ?_, fun ct dv => ?_⟩
    · have : (fun w : Value sx => (Expr.arg (s := t) n).eval (ρ.set sx x w) i) =
          fun _ => ρ.val t n i := by
        funext w
        simp [Expr.eval, NEnv.set, h]
      rw [this]
      exact hasFDerivAt_const _ _
    · simp [back, h]

theorem gradSpec_const {t : Shape} (o : FOp [] t) :
    GradSpec x sx ρ v (Expr.op o .nil) := by
  refine ⟨fun _ => 0, fun i => ?_, fun ct dv => ?_⟩
  · show HasFDerivAt (fun _ : Value sx => o.meaning () i) 0 v
    exact hasFDerivAt_const _ _
  · cases o <;> simp [back, backOp]

theorem gradSpec_unary {s : Shape} (f : UnaryFn) (a : Expr s) (ha : GradSpec x sx ρ v a)
    (hd : f = .abs ∨ f = .sqrt ∨ f = .sign → ∀ i, a.eval (ρ.set sx x v) i ≠ 0) :
    GradSpec x sx ρ v (Expr.op (.unary f s) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => f.deriv (a.eval (ρ.set sx x v) i) • D i, fun i => ?_, fun ct dv => ?_⟩
  · exact (f.hasDerivAt (fun h => hd h i)).comp_hasFDerivAt v (hD i)
  · show ∑ j, (backOp x sx (.unary f s) (.cons a .nil) ct).eval _ j * dv j = _
    simp only [backOp]
    rw [hb]
    simp [eval_pullUnary, mul_assoc]

theorem gradSpec_binary {s : Shape} (f : BinaryFn) (a b : Expr s) (ha : GradSpec x sx ρ v a)
    (hb : GradSpec x sx ρ v b) (hd : f = .divide → ∀ i, b.eval (ρ.set sx x v) i ≠ 0) :
    GradSpec x sx ρ v (Expr.op (.binary f s) (.cons a (.cons b .nil))) := by
  obtain ⟨DA, hDA, hbA⟩ := ha
  obtain ⟨DB, hDB, hbB⟩ := hb
  refine ⟨fun i => f.derivLeft (a.eval (ρ.set sx x v) i) (b.eval (ρ.set sx x v) i) • DA i +
      f.derivRight (a.eval (ρ.set sx x v) i) (b.eval (ρ.set sx x v) i) • DB i,
    fun i => ?_, fun ct dv => ?_⟩
  · exact f.hasFDerivAt (hDA i) (hDB i) (fun h => hd h i)
  · show ∑ j, (backOp x sx (.binary f s) (.cons a (.cons b .nil)) ct).eval (ρ.set sx x v) j *
        dv j = _
    simp only [backOp, eval_bin, BinaryFn.eval, add_mul, Finset.sum_add_distrib]
    rw [hbA, hbB]
    simp [eval_pullLeft, eval_pullRight, mul_add, Finset.sum_add_distrib, mul_assoc]

theorem gradSpec_broadcast (p t : Shape) (a : Expr t) (ha : GradSpec x sx ρ v a) :
    GradSpec x sx ρ v (Expr.op (.broadcast p t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => D (Index.snd t i), fun i => hD _, fun ct dv => ?_⟩
  show ∑ j, (backOp x sx (.broadcast p t) (.cons a .nil) ct).eval (ρ.set sx x v) j * dv j = _
  simp only [backOp]
  rw [hb]
  simp only [Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.fst_append, Index.snd_append]
  rw [Index.sum_append]
  simp only [Index.snd_append, Finset.sum_mul]
  exact Finset.sum_comm

theorem gradSpec_transpose (s t : Shape) (a : Expr (s ++ t)) (ha : GradSpec x sx ρ v a) :
    GradSpec x sx ρ v (Expr.op (.transpose s t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => D (Index.append t (Index.snd s i) (Index.fst s i)), fun i => hD _,
    fun ct dv => ?_⟩
  show ∑ j, (backOp x sx (.transpose s t) (.cons a .nil) ct).eval (ρ.set sx x v) j * dv j = _
  simp only [backOp]
  rw [hb]
  simp only [Expr.eval, Exprs.eval, FOp.meaning]
  rw [Index.sum_append, Index.sum_append]
  simp only [Index.fst_append, Index.snd_append]
  exact Finset.sum_comm

theorem gradSpec_sum (s t : Shape) (a : Expr (s ++ t)) (ha : GradSpec x sx ρ v a) :
    GradSpec x sx ρ v (Expr.op (.sum s t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => ∑ j, D (Index.append t i j), fun i => ?_, fun ct dv => ?_⟩
  · show HasFDerivAt (fun w => sumIdx fun j => a.eval (ρ.set sx x w) (Index.append t i j)) _ v
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => hD _
  · show ∑ j, (backOp x sx (.sum s t) (.cons a .nil) ct).eval (ρ.set sx x v) j * dv j = _
    simp only [backOp]
    rw [hb]
    simp only [Expr.eval, Exprs.eval, FOp.meaning]
    rw [Index.sum_append]
    simp only [Index.fst_append, Index.snd_append, ContinuousLinearMap.coe_sum', Finset.sum_apply,
      Finset.mul_sum]

theorem gradSpec_reshape (s t : Shape) (h : s.size = t.size) (a : Expr s)
    (ha : GradSpec x sx ρ v a) : GradSpec x sx ρ v (Expr.op (.reshape s t h) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  let e : Index t ≃ Index s :=
    (Index.equivFin t).trans ((finCongr h.symm).trans (Index.equivFin s).symm)
  refine ⟨fun i => D (e i), fun i => hD _, fun ct dv => ?_⟩
  show ∑ j, (backOp x sx (.reshape s t h) (.cons a .nil) ct).eval (ρ.set sx x v) j * dv j = _
  simp only [backOp]
  rw [hb]
  simp only [Expr.eval, Exprs.eval, FOp.meaning]
  refine (Fintype.sum_equiv e _ _ fun i => ?_).symm
  have : (Index.equivFin t).symm (Fin.cast h.symm.symm (Index.equivFin s (e i))) = i := by
    simp [e, finCongr_apply]
  rw [this]

theorem gradSpec_contract (m k n : Shape) (a : Expr (m ++ k)) (b : Expr (k ++ n))
    (ha : GradSpec x sx ρ v a) (hb : GradSpec x sx ρ v b) :
    GradSpec x sx ρ v (Expr.op (.contract m k n) (.cons a (.cons b .nil))) := by
  obtain ⟨DA, hDA, hbA⟩ := ha
  obtain ⟨DB, hDB, hbB⟩ := hb
  refine ⟨fun i => ∑ j : Index k,
      (a.eval (ρ.set sx x v) (Index.append k (Index.fst n i) j) • DB (Index.append n j (Index.snd n i)) +
        b.eval (ρ.set sx x v) (Index.append n j (Index.snd n i)) •
          DA (Index.append k (Index.fst n i) j)),
    fun i => ?_, fun ct dv => ?_⟩
  · show HasFDerivAt (fun w => sumIdx fun j : Index k =>
        a.eval (ρ.set sx x w) (Index.append k (Index.fst n i) j) *
          b.eval (ρ.set sx x w) (Index.append n j (Index.snd n i))) _ v
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => (hDA _).mul (hDB _)
  · show ∑ j, (backOp x sx (.contract m k n) (.cons a (.cons b .nil)) ct).eval (ρ.set sx x v) j *
        dv j = _
    simp only [backOp, eval_bin, BinaryFn.eval, add_mul, Finset.sum_add_distrib]
    rw [hbA, hbB]
    simp only [Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.sum_append, Index.fst_append,
      Index.snd_append, ContinuousLinearMap.coe_sum', Finset.sum_apply,
      ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply, smul_eq_mul,
      Finset.mul_sum, Finset.sum_mul, mul_add, Finset.sum_add_distrib]
    rw [add_comm]
    congr 1
    · conv_rhs => arg 2; ext I; rw [Finset.sum_comm]
      conv_rhs => rw [Finset.sum_comm]
      conv_rhs => arg 2; ext J; rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun J _ => Finset.sum_congr rfl fun L _ =>
        Finset.sum_congr rfl fun I _ => by ring
    · conv_rhs => arg 2; ext I; rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun I _ => Finset.sum_congr rfl fun J _ =>
        Finset.sum_congr rfl fun L _ => by ring

end Ops

/-! ## Every program made of operations -/

section Programs

variable {x sx ρ v}

mutual

/-- **The backward pass computes the transpose of the derivative**, for every program made of
operations that are differentiable at their inputs. -/
theorem back_spec : ∀ {t : Shape} (e : Expr t), Supported e = true → Smooth (ρ.set sx x v) e →
    GradSpec x sx ρ v e
  | _, .arg n, _, _ => gradSpec_arg _ n
  | _, .op o args, hs, hm => backOp_spec o args (by simpa [Supported] using hs) hm
  | _, .index .., hs, _ => by simp [Supported] at hs
  | _, .share .., hs, _ => by simp [Supported] at hs
  | _, .loop .., hs, _ => by simp [Supported] at hs

theorem backOp_spec : ∀ {ins : List Shape} {t : Shape} (o : FOp ins t) (args : Exprs ins),
    SupportedArgs args = true → SmoothOp (ρ.set sx x v) o args →
      GradSpec x sx ρ v (Expr.op o args)
  | _, _, .const .., .nil, _, _ => gradSpec_const _
  | _, _, .eye _, .nil, _, _ => gradSpec_const _
  | _, _, .unary f _, .cons a .nil, hs, hm =>
    gradSpec_unary f a (back_spec a (by simpa [SupportedArgs] using hs) hm.1) hm.2
  | _, _, .binary f _, .cons a (.cons b .nil), hs, hm => by
    simp only [SupportedArgs, Bool.and_true, Bool.and_eq_true] at hs
    exact gradSpec_binary f a b (back_spec a hs.1 hm.1) (back_spec b hs.2 hm.2.1) hm.2.2
  | _, _, .broadcast p t, .cons a .nil, hs, hm =>
    gradSpec_broadcast p t a (back_spec a (by simpa [SupportedArgs] using hs) hm)
  | _, _, .contract m k n, .cons a (.cons b .nil), hs, hm => by
    simp only [SupportedArgs, Bool.and_true, Bool.and_eq_true] at hs
    exact gradSpec_contract m k n a b (back_spec a hs.1 hm.1) (back_spec b hs.2 hm.2)
  | _, _, .transpose s t, .cons a .nil, hs, hm =>
    gradSpec_transpose s t a (back_spec a (by simpa [SupportedArgs] using hs) hm)
  | _, _, .sum s t, .cons a .nil, hs, hm =>
    gradSpec_sum s t a (back_spec a (by simpa [SupportedArgs] using hs) hm)
  | _, _, .reshape s t h, .cons a .nil, hs, hm =>
    gradSpec_reshape s t h a (back_spec a (by simpa [SupportedArgs] using hs) hm)

end

/-- **The backward pass computes the gradient** of a scalar program made of operations that are
differentiable at their inputs. -/
theorem back_gradient (e : Expr []) (hs : Supported e = true) (hm : Smooth (ρ.set sx x v) e) :
    (back x sx e (.cst [] 1)).eval (ρ.set sx x v) =
      gradientOf (fun w => e.eval (ρ.set sx x w) ()) v := by
  obtain ⟨D, hD, hb⟩ := back_spec e hs hm
  funext i
  rw [gradientOf, (hD ()).fderiv]
  have h := hb (.cst [] 1) (Pi.single i 1)
  simp only [eval_cst, Rat.cast_one, one_mul, Pi.single_apply, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, if_true] at h
  rw [h]
  show (∑ u : Unit, (D u) (Pi.single i 1)) = _
  simp

end Programs

/-! ## `grad` -/

/-- **`grad` computes the gradient**: for a faithful scalar program `f` made of operations, at
values where every operation is differentiable at its inputs, `grad f x c₁ … cₙ` on exact values is
Mathlib's gradient of `f` in its first argument, the others held at `c₁ … cₙ`. -/
theorem grad_value {F : (Shape → Type) → Type} {s : Shape} {cs : List Shape}
    [Traceable (F Tracer) (s :: cs) []] (f : ∀ {A : Shape → Type} [ArrayOps A], F A)
    (hf : Faithful @f) (hs : Supported (trace (f (A := Tracer))) = true) (x : Value s)
    (c : Arrays Value cs)
    (hm : Smooth (inputEnv (s :: cs) 0 (x, c.toValues)) (trace (f (A := Tracer)))) :
    ∃ g : ValueFn (s :: cs) (Value []), HEq g (f (A := Value)) ∧
      ArraysFn.uncurry cs (Arr.grad (A := Value) (F := F) (cs := cs) @f x) c =
        gradientOf (fun w => ValueFn.uncurry (s :: cs) g (w, c.toValues) ()) x := by
  obtain ⟨g, hg, hfg⟩ := hf
  refine ⟨g, hfg, ?_⟩
  rw [Arr.grad, ArraysFn.uncurry_curry]
  show Tracer.gradValue (trace (f (A := Tracer))) (x, c.toValues) = _
  simp only [Tracer.gradValue, gradBody, hs, if_true]
  refine (back_gradient (x := .input 0) (ρ := inputEnv cs 1 c.toValues) _ hs hm).trans ?_
  rw [← hg]
  congr 1
  funext w
  exact (congrArg (fun v : Value [] => v ())
    (ValueFn.uncurry_curry (R := Value []) (s :: cs) (meaningAt f) (w, c.toValues))).symm

/-- **`grad` computes the gradient**, for a program of one argument: `grad f x` on exact values is
Mathlib's gradient of `f` at `x`, wherever every operation of `f` is differentiable at its
inputs. -/
theorem grad_value_one {s : Shape} (f : ∀ {A : Shape → Type} [ArrayOps A], A s → A [])
    (hf : Faithful @f) (hs : Supported (f (Expr.arg (.input 0))) = true) (x : Value s)
    (hm : Smooth ((default : NEnv).set s (.input 0) x) (f (Expr.arg (.input 0)))) :
    Arr.grad (A := Value) (F := fun A => A s → A []) (cs := []) @f x = gradientOf (fun w => f w ()) x := by
  obtain ⟨g, hg, hgrad⟩ := grad_value (F := fun A => A s → A []) f hf hs x () hm
  have hg : g = fun w => f w := eq_of_heq hg
  subst hg
  exact hgrad

end Axle
