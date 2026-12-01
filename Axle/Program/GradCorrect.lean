import Axle.Program.Grad

/-! # The backward pass computes the gradient

`back_spec`: for a program made of operations (`Supported`) whose operations are all
differentiable at their inputs (`DiffAt`), each output coordinate has a derivative with respect to
`x`, and the backward pass computes the transpose of those derivatives: for every cotangent `ct`
and direction `dv`, `⟨back e ct, dv⟩ = ⟨ct, D dv⟩`. For a scalar program and `ct = 1`, this says the
backward pass computes the gradient (`back_gradient`). The proof goes operation by operation: each
operation's derivative, by Mathlib's calculus, and its pullback, by rearranging sums. -/

namespace Axle

open StableHLO

variable {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- A family of environments `E w`, varying with `w : W`, in which every variable has a derivative
`D t n` at `w0`. Differentiating with respect to one variable `x` is the family `ρ.set sx x w`, and
the backward pass of `share b v body` sees the family in which `b` varies too, as `v` does. -/
structure Family (W : Type) [NormedAddCommGroup W] [NormedSpace ℝ W] where
  /-- The environment at `w`. -/
  E : W → NEnv
  /-- Where the derivative is taken. -/
  w0 : W
  /-- The derivative of each variable's value. -/
  D : (t : Shape) → Ident → (W →L[ℝ] Value t)
  /-- It is the derivative. -/
  hD : ∀ t n, HasFDerivAt (fun w => (E w).val t n) (D t n) w0

/-- The cotangents `g p` of the variables `V`, paired with their tangents along `dw`. -/
noncomputable def Family.pairG (F : Family W) (V : List (Shape × Ident)) (dw : W)
    (g : (p : Shape × Ident) → Expr p.1) : ℝ :=
  (V.map fun p => ∑ j, (g p).eval (F.E F.w0) j * F.D p.1 p.2 dw j).sum

/-- **`e` has derivatives `D i` along the family, and the backward pass computes their transpose**,
for the variables `V` that vary: for every cotangent `ct` that reads none of the variables `e`
binds, `⟨ct, D dw⟩` is the sum over `V` of `⟨back p e ct, D_p dw⟩`. -/
def GradSpec (F : Family W) (V : List (Shape × Ident)) {t : Shape} (e : Expr t) : Prop :=
  ∃ D : Index t → (W →L[ℝ] ℝ),
    (∀ i, HasFDerivAt (fun w => e.eval (F.E w) i) (D i) F.w0) ∧
    ∀ ct : Expr t, (∀ q ∈ e.binders, ct.reads q.1 q.2 = false) → ∀ dw : W,
      ∑ i, ct.eval (F.E F.w0) i * D i dw = F.pairG V dw fun p => back p.2 p.1 e ct

theorem Family.pairG_add (F : Family W) (V : List (Shape × Ident)) (dw : W)
    (g h : (p : Shape × Ident) → Expr p.1) :
    F.pairG V dw (fun p => Expr.bin .add (g p) (h p)) = F.pairG V dw g + F.pairG V dw h := by
  unfold Family.pairG
  rw [← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun p _ => ?_
  show ∑ x, ((g p).eval (F.E F.w0) x + (h p).eval (F.E F.w0) x) * _ = _
  simp [add_mul, Finset.sum_add_distrib]

theorem Family.pairG_congr (F : Family W) (V : List (Shape × Ident)) (dw : W)
    {g h : (p : Shape × Ident) → Expr p.1} (hgh : ∀ p, g p = h p) :
    F.pairG V dw g = F.pairG V dw h := by
  have : g = h := funext hgh
  subst this
  rfl

theorem Family.pairG_zero (F : Family W) (V : List (Shape × Ident)) (dw : W) :
    F.pairG V dw (fun p => Expr.cst p.1 0) = 0 := by
  simp only [Family.pairG]
  apply List.sum_eq_zero
  intro r hr
  obtain ⟨p, -, rfl⟩ := List.mem_map.mp hr
  show ∑ j, (fun _ => (((0 : ℚ)) : ℝ)) j * _ = 0
  simp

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

/-! ## What the backward pass reads -/

section Reads

variable {t : Shape} {b : Ident}

@[simp] theorem reads_un {s : Shape} (f : UnaryFn) (a : Expr s) :
    (Expr.un f a).reads t b = a.reads t b := by
  simp [Expr.un, Expr.reads, Exprs.reads]

@[simp] theorem reads_bin {s : Shape} (f : BinaryFn) (a c : Expr s) :
    (Expr.bin f a c).reads t b = (a.reads t b || c.reads t b) := by
  simp [Expr.bin, Expr.reads, Exprs.reads]

@[simp] theorem reads_cst {s : Shape} (q : ℚ) : (Expr.cst s q).reads t b = false := by
  simp [Expr.cst, Expr.reads, Exprs.reads]

@[simp] theorem reads_op1 {s u : Shape} (o : FOp [s] u) (a : Expr s) :
    (Expr.op o (.cons a .nil)).reads t b = a.reads t b := by
  simp [Expr.reads, Exprs.reads]

@[simp] theorem reads_op2 {s s' u : Shape} (o : FOp [s, s'] u) (a : Expr s) (c : Expr s') :
    (Expr.op o (.cons a (.cons c .nil))).reads t b = (a.reads t b || c.reads t b) := by
  simp [Expr.reads, Exprs.reads]

@[simp] theorem binders_op1 {s u : Shape} (o : FOp [s] u) (a : Expr s) :
    (Expr.op o (.cons a .nil)).binders = a.binders := by
  simp [Expr.binders, Exprs.binders]

@[simp] theorem binders_op2 {s s' u : Shape} (o : FOp [s, s'] u) (a : Expr s) (c : Expr s') :
    (Expr.op o (.cons a (.cons c .nil))).binders = a.binders ++ c.binders := by
  simp [Expr.binders, Exprs.binders]

theorem reads_pullUnary {s : Shape} (f : UnaryFn) (a ct : Expr s) (h1 : ct.reads t b = false)
    (h2 : a.reads t b = false) : (pullUnary f a ct).reads t b = false := by
  cases f <;> simp [pullUnary, h1, h2]

theorem reads_pullLeft {s : Shape} (f : BinaryFn) (a c ct : Expr s) (h1 : ct.reads t b = false)
    (h2 : a.reads t b = false) (h3 : c.reads t b = false) : (pullLeft f a c ct).reads t b = false := by
  cases f <;> simp [pullLeft, h1, h2, h3]

theorem reads_pullRight {s : Shape} (f : BinaryFn) (a c ct : Expr s) (h1 : ct.reads t b = false)
    (h2 : a.reads t b = false) (h3 : c.reads t b = false) :
    (pullRight f a c ct).reads t b = false := by
  cases f <;> simp [pullRight, h1, h2, h3]

end Reads

/-! ## Each operation -/

section Ops

variable {F : Family W} {V : List (Shape × Ident)}

theorem gradSpec_const {t : Shape} (o : FOp [] t) : GradSpec F V (Expr.op o .nil) := by
  refine ⟨fun _ => 0, fun i => ?_, fun ct _ dw => ?_⟩
  · show HasFDerivAt (fun _ : W => o.meaning () i) 0 F.w0
    exact hasFDerivAt_const _ _
  · rw [F.pairG_congr V dw (g := fun p => back p.2 p.1 (Expr.op o .nil) ct)
      (h := fun p => Expr.cst p.1 0) (fun p => by cases o <;> rfl), F.pairG_zero]
    simp

theorem gradSpec_unary {s : Shape} (f : UnaryFn) (a : Expr s) (ha : GradSpec F V a)
    (hw : ∀ q ∈ a.binders, a.reads q.1 q.2 = false)
    (hd : ∀ i, DifferentiableAt ℝ f.eval (a.eval (F.E F.w0) i)) :
    GradSpec F V (Expr.op (.unary f s) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => f.deriv (a.eval (F.E F.w0) i) • D i, fun i => ?_, fun ct hct dw => ?_⟩
  · exact (f.hasDerivAt (hd i)).comp_hasFDerivAt F.w0 (hD i)
  · simp only [binders_op1] at hct
    show _ = F.pairG V dw (fun p => back p.2 p.1 a (pullUnary f a ct))
    rw [← hb _ (fun q hq => reads_pullUnary f a ct (hct q hq) (hw q hq)) dw]
    simp [eval_pullUnary, mul_assoc]

theorem gradSpec_binary {s : Shape} (f : BinaryFn) (a c : Expr s) (ha : GradSpec F V a)
    (hc : GradSpec F V c)
    (hw : ∀ q ∈ a.binders ++ c.binders, (a.reads q.1 q.2 || c.reads q.1 q.2) = false)
    (hd : ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => f.eval p.1 p.2)
      (a.eval (F.E F.w0) i, c.eval (F.E F.w0) i)) :
    GradSpec F V (Expr.op (.binary f s) (.cons a (.cons c .nil))) := by
  obtain ⟨DA, hDA, hbA⟩ := ha
  obtain ⟨DC, hDC, hbC⟩ := hc
  refine ⟨fun i => f.derivLeft (a.eval (F.E F.w0) i) (c.eval (F.E F.w0) i) • DA i +
      f.derivRight (a.eval (F.E F.w0) i) (c.eval (F.E F.w0) i) • DC i,
    fun i => ?_, fun ct hct dw => ?_⟩
  · exact f.hasFDerivAt (hDA i) (hDC i) (hd i)
  · simp only [binders_op2] at hct
    simp only [Bool.or_eq_false_iff] at hw
    show _ = F.pairG V dw (fun p => Expr.bin .add (back p.2 p.1 a (pullLeft f a c ct))
        (back p.2 p.1 c (pullRight f a c ct)))
    rw [F.pairG_add,
      ← hbA _ (fun q hq => reads_pullLeft f a c ct (hct q (List.mem_append_left _ hq))
        (hw q (List.mem_append_left _ hq)).1 (hw q (List.mem_append_left _ hq)).2) dw,
      ← hbC _ (fun q hq => reads_pullRight f a c ct (hct q (List.mem_append_right _ hq))
        (hw q (List.mem_append_right _ hq)).1 (hw q (List.mem_append_right _ hq)).2) dw]
    simp [eval_pullLeft, eval_pullRight, mul_add, Finset.sum_add_distrib, mul_assoc]

theorem gradSpec_broadcast (p t : Shape) (a : Expr t) (ha : GradSpec F V a) :
    GradSpec F V (Expr.op (.broadcast p t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => D (Index.snd t i), fun i => hD _, fun ct hct dw => ?_⟩
  simp only [binders_op1] at hct
  show _ = F.pairG V dw (fun q => back q.2 q.1 a
      (.op (.sum t p) (.cons (.op (.transpose [] p t) (.cons ct .nil)) .nil)))
  rw [← hb _ (fun q hq => by simp [hct q hq]) dw]
  simp only [Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.fst_nil, Index.snd_nil,
    Index.append_nil]
  rw [Index.sum_append]
  simp only [Index.fst_append, Index.snd_append, Finset.sum_mul]
  exact Finset.sum_comm.symm

theorem eval_transpose (q s t : Shape) (c : Expr (q ++ (s ++ t))) (ρ : NEnv) :
    (Expr.op (.transpose q s t) (.cons c .nil)).eval ρ =
      fun i => c.eval ρ ((Index.swapEquiv q s t).symm i) := rfl

theorem gradSpec_transpose (q s t : Shape) (a : Expr (q ++ (s ++ t))) (ha : GradSpec F V a) :
    GradSpec F V (Expr.op (.transpose q s t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => D ((Index.swapEquiv q s t).symm i), fun i => hD _, fun ct hct dw => ?_⟩
  simp only [binders_op1] at hct
  show _ = F.pairG V dw (fun p => back p.2 p.1 a (.op (.transpose q t s) (.cons ct .nil)))
  rw [← hb _ (fun r hr => by simp [hct r hr]) dw, eval_transpose]
  refine (Fintype.sum_equiv (Index.swapEquiv q s t) _ _ fun i => ?_).symm
  simp only [Equiv.symm_apply_apply]
  rfl

theorem gradSpec_sum (s t : Shape) (a : Expr (s ++ t)) (ha : GradSpec F V a) :
    GradSpec F V (Expr.op (.sum s t) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  refine ⟨fun i => ∑ j, D (Index.append t i j), fun i => ?_, fun ct hct dw => ?_⟩
  · show HasFDerivAt (fun w => sumIdx fun j => a.eval (F.E w) (Index.append t i j)) _ F.w0
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => hD _
  · simp only [binders_op1] at hct
    show _ = F.pairG V dw (fun p => back p.2 p.1 a
        (.op (.transpose [] t s) (.cons (.op (.broadcast t s) (.cons ct .nil)) .nil)))
    rw [← hb _ (fun r hr => by simp [hct r hr]) dw]
    simp only [Expr.eval, Exprs.eval, FOp.meaning, Index.fst_nil, Index.snd_nil, Index.append_nil]
    rw [Index.sum_append]
    simp only [Index.fst_append, Index.snd_append, ContinuousLinearMap.coe_sum', Finset.sum_apply,
      Finset.mul_sum]

theorem gradSpec_reshape (s t : Shape) (h : s.size = t.size) (a : Expr s)
    (ha : GradSpec F V a) : GradSpec F V (Expr.op (.reshape s t h) (.cons a .nil)) := by
  obtain ⟨D, hD, hb⟩ := ha
  let e : Index t ≃ Index s :=
    (Index.equivFin t).trans ((finCongr h.symm).trans (Index.equivFin s).symm)
  refine ⟨fun i => D (e i), fun i => hD _, fun ct hct dw => ?_⟩
  simp only [binders_op1] at hct
  show _ = F.pairG V dw (fun p => back p.2 p.1 a (.op (.reshape t s h.symm) (.cons ct .nil)))
  rw [← hb _ (fun r hr => by simp [hct r hr]) dw]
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

theorem sum_list_single {V : List (Shape × Ident)} (hV : V.Nodup) (q : Shape × Ident) (X : ℝ)
    (f : Shape × Ident → ℝ) (hf : ∀ p, f p = if p = q then X else 0) :
    (V.map f).sum = if q ∈ V then X else 0 := by
  induction V with
  | nil => simp
  | cons p V ih =>
    rw [List.nodup_cons] at hV
    simp only [List.map_cons, List.sum_cons, ih hV.2, hf, List.mem_cons]
    by_cases hp : p = q
    · subst hp
      simp [hV.1]
    · simp [hp, Ne.symm hp]

theorem gradSpec_arg (hV : V.Nodup) (h0 : ∀ s n, (s, n) ∉ V → F.D s n = 0) (t : Shape) (n : Ident) :
    GradSpec F V (Expr.arg (s := t) n) := by
  refine ⟨fun i => (ContinuousLinearMap.proj i).comp (F.D t n), fun i => ?_, fun ct _ dw => ?_⟩
  · exact (hasFDerivAt_apply i _).comp F.w0 (F.hD t n)
  · rw [Family.pairG, sum_list_single hV (t, n) (∑ j, ct.eval (F.E F.w0) j * F.D t n dw j) _
      fun p => ?_]
    · by_cases hm : (t, n) ∈ V
      · simp [hm]
      · simp [hm, h0 t n hm]
    · by_cases hp : p = (t, n)
      · subst hp
        simp [back]
      · have : ¬(t = p.1 ∧ n = p.2) := fun h => hp (Prod.ext h.1.symm h.2.symm)
        simp [back, this, hp]

theorem gradSpec_contract (q m k n : Shape) (a : Expr (q ++ (m ++ k))) (b : Expr (q ++ (k ++ n)))
    (ha : GradSpec F V a) (hb : GradSpec F V b)
    (hw : ∀ r ∈ a.binders ++ b.binders, (a.reads r.1 r.2 || b.reads r.1 r.2) = false) :
    GradSpec F V (Expr.op (.contract q m k n) (.cons a (.cons b .nil))) := by
  obtain ⟨DA, hDA, hbA⟩ := ha
  obtain ⟨DB, hDB, hbB⟩ := hb
  refine ⟨fun i => ∑ j : Index k,
      (a.eval (F.E F.w0) (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j)) •
        DB (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i)))) +
       b.eval (F.E F.w0) (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i)))) •
        DA (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j))),
    fun i => ?_, fun ct hct dw => ?_⟩
  · show HasFDerivAt (fun w => sumIdx fun j : Index k =>
        a.eval (F.E w) (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j)) *
        b.eval (F.E w) (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i))))) _ F.w0
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => (hDA _).mul (hDB _)
  · simp only [binders_op2] at hct
    simp only [Bool.or_eq_false_iff] at hw
    show _ = F.pairG V dw (fun p => Expr.bin .add
        (back p.2 p.1 a (.op (.contract q m n k)
          (.cons ct (.cons (.op (.transpose q k n) (.cons b .nil)) .nil))))
        (back p.2 p.1 b (.op (.contract q k m n)
          (.cons (.op (.transpose q m k) (.cons a .nil)) (.cons ct .nil)))))
    rw [F.pairG_add,
      ← hbA _ (fun r hr => by
        simp [hct r (List.mem_append_left _ hr), (hw r (List.mem_append_left _ hr)).2]) dw,
      ← hbB _ (fun r hr => by
        simp [hct r (List.mem_append_right _ hr), (hw r (List.mem_append_right _ hr)).1]) dw]
    symm
    simp only [Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, Index.sum_append, Index.fst_append,
      Index.snd_append, FunLike.coe_sum, Finset.sum_apply,
      ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply, smul_eq_mul,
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

/-! ## Variables an expression does not read -/

section Unread

mutual

/-- The backward pass toward a variable `e` does not read is `0`. -/
theorem back_zero (b : Ident) (t : Shape) : (ρ : NEnv) → {s : Shape} → (e : Expr s) → (ct : Expr s) →
    e.reads t b = false → (back b t e ct).eval ρ = 0
  | ρ, s, .arg n, ct, h => by
    simp only [Expr.reads, decide_eq_false_iff_not] at h
    have h' : ¬(s = t ∧ n = b) := h
    simp only [back, h', dite_false]
    rfl
  | ρ, _, .op o args, ct, h => backOp_zero b t ρ o args ct (by simpa [Expr.reads] using h)
  | ρ, _, .index .., ct, _ => rfl
  | ρ, _, .share (t := t') c v body, ct, h => by
    simp only [Expr.reads, Bool.or_eq_false_iff, Bool.and_eq_false_iff, Bool.not_eq_false',
      decide_eq_true_eq] at h
    by_cases hc : t' = t ∧ c = b
    · simp only [back, hc, and_self, if_true]
      rfl
    · simp only [back, hc, if_false]
      have hb : body.reads t b = false := by
        rcases h.2 with h' | h'
        · exact absurd h' hc
        · exact h'
      funext i
      show BinaryFn.eval .add ((back b t body ct).eval _ i)
        ((back b t v (back c t' body ct)).eval _ i) = 0
      rw [back_zero b t _ body ct hb, back_zero b t _ v _ h.1]
      simp [BinaryFn.eval]
  | ρ, _, .loop .., ct, _ => rfl

/-- The backward pass through one operation toward a variable its arguments do not read is `0`. -/
theorem backOp_zero (b : Ident) (t : Shape) : (ρ : NEnv) → {ins : List Shape} → {s : Shape} →
    (o : FOp ins s) → (args : Exprs ins) → (ct : Expr s) → Exprs.reads t b args = false →
    (backOp b t o args ct).eval ρ = 0
  | _, _, _, .const .., .nil, _, _ => rfl
  | _, _, _, .eye _, .nil, _, _ => rfl
  | ρ, _, _, .unary f _, .cons a .nil, ct, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact back_zero b t ρ a _ h
  | ρ, _, _, .binary f _, .cons a (.cons c .nil), ct, h => by
    simp only [Exprs.reads, Bool.or_false, Bool.or_eq_false_iff] at h
    funext i
    show BinaryFn.eval .add ((back b t a _).eval ρ i) ((back b t c _).eval ρ i) = 0
    rw [back_zero b t ρ a _ h.1, back_zero b t ρ c _ h.2]
    simp [BinaryFn.eval]
  | ρ, _, _, .broadcast .., .cons a .nil, ct, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact back_zero b t ρ a _ h
  | ρ, _, _, .contract .., .cons a (.cons c .nil), ct, h => by
    simp only [Exprs.reads, Bool.or_false, Bool.or_eq_false_iff] at h
    funext i
    show BinaryFn.eval .add ((back b t a _).eval ρ i) ((back b t c _).eval ρ i) = 0
    rw [back_zero b t ρ a _ h.1, back_zero b t ρ c _ h.2]
    simp [BinaryFn.eval]
  | ρ, _, _, .transpose .., .cons a .nil, ct, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact back_zero b t ρ a _ h
  | ρ, _, _, .sum .., .cons a .nil, ct, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact back_zero b t ρ a _ h
  | ρ, _, _, .reshape .., .cons a .nil, ct, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact back_zero b t ρ a _ h

end

mutual

/-- Setting a variable `e` does not read does not change whether its operations are differentiable. -/
theorem diffAt_set (t : Shape) (b : Ident) (u : Value t) : (ρ : NEnv) → {s : Shape} → (e : Expr s) →
    e.reads t b = false → (DiffAt (ρ.set t b u) e ↔ DiffAt ρ e)
  | _, _, .arg _, _ => Iff.rfl
  | ρ, _, .op o args, h => diffAtOp_set t b u ρ o args (by simpa [Expr.reads] using h)
  | _, _, .index .., _ => Iff.rfl
  | ρ, _, .share (t := t') c v body, h => by
    simp only [Expr.reads, Bool.or_eq_false_iff, Bool.and_eq_false_iff, Bool.not_eq_false',
      decide_eq_true_eq] at h
    show (DiffAt (ρ.set t b u) v ∧ DiffAt ((ρ.set t b u).set t' c (v.eval (ρ.set t b u))) body) ↔
      (DiffAt ρ v ∧ DiffAt (ρ.set t' c (v.eval ρ)) body)
    rw [Expr.eval_set t b u ρ v h.1, diffAt_set t b u ρ v h.1]
    by_cases hc : t' = t ∧ c = b
    · obtain ⟨rfl, rfl⟩ := hc
      rw [NEnv.set_set_same]
    · rw [NEnv.set_set_comm _ _ _ hc]
      have hb : body.reads t b = false := by
        rcases h.2 with h' | h'
        · exact absurd h' hc
        · exact h'
      rw [diffAt_set t b u _ body hb]
  | _, _, .loop .., _ => Iff.rfl

/-- Setting a variable the arguments do not read does not change whether an operation is
differentiable at them. -/
theorem diffAtOp_set (t : Shape) (b : Ident) (u : Value t) : (ρ : NEnv) → {ins : List Shape} →
    {s : Shape} → (o : FOp ins s) → (args : Exprs ins) → Exprs.reads t b args = false →
    (DiffAtOp (ρ.set t b u) o args ↔ DiffAtOp ρ o args)
  | _, _, _, .const .., .nil, _ => Iff.rfl
  | _, _, _, .eye _, .nil, _ => Iff.rfl
  | ρ, _, _, .unary f _, .cons a .nil, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    simp only [DiffAtOp, diffAt_set t b u ρ a h, Expr.eval_set t b u ρ a h]
  | ρ, _, _, .binary f _, .cons a (.cons c .nil), h => by
    simp only [Exprs.reads, Bool.or_false, Bool.or_eq_false_iff] at h
    simp only [DiffAtOp, diffAt_set t b u ρ a h.1, diffAt_set t b u ρ c h.2,
      Expr.eval_set t b u ρ a h.1, Expr.eval_set t b u ρ c h.2]
  | ρ, _, _, .broadcast .., .cons a .nil, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact diffAt_set t b u ρ a h
  | ρ, _, _, .contract .., .cons a (.cons c .nil), h => by
    simp only [Exprs.reads, Bool.or_false, Bool.or_eq_false_iff] at h
    simp only [DiffAtOp, diffAt_set t b u ρ a h.1, diffAt_set t b u ρ c h.2]
  | ρ, _, _, .transpose .., .cons a .nil, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact diffAt_set t b u ρ a h
  | ρ, _, _, .sum .., .cons a .nil, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact diffAt_set t b u ρ a h
  | ρ, _, _, .reshape .., .cons a .nil, h => by
    simp only [Exprs.reads, Bool.or_false] at h
    exact diffAt_set t b u ρ a h

end

mutual

/-- The backward pass reads only what its cotangent and expression read. -/
theorem back_reads (t : Shape) (b : Ident) (x : Ident) (sx : Shape) : {s : Shape} → (e : Expr s) →
    (ct : Expr s) → ct.reads t b = false → e.reads t b = false → (back x sx e ct).reads t b = false
  | s, .arg n, ct, h1, _ => by
    simp only [back]
    split
    · next h => obtain ⟨rfl, rfl⟩ := h; exact h1
    · simp
  | _, .op o args, ct, h1, h2 => backOp_reads t b x sx o args ct h1 (by simpa [Expr.reads] using h2)
  | _, .index .., _, _, _ => by simp [back]
  | _, .share (t := t') c v body, ct, h1, h2 => by
    simp only [Expr.reads, Bool.or_eq_false_iff, Bool.and_eq_false_iff, Bool.not_eq_false',
      decide_eq_true_eq] at h2
    simp only [back]
    split
    · simp
    · simp only [Expr.reads, h2.1, Bool.false_or, Bool.and_eq_false_iff, Bool.not_eq_false',
        decide_eq_true_eq, reads_bin, Bool.or_eq_false_iff]
      by_cases hc : t' = t ∧ c = b
      · exact Or.inl hc
      · have hb : body.reads t b = false := by
          rcases h2.2 with h' | h'
          · exact absurd h' hc
          · exact h'
        exact Or.inr ⟨back_reads t b x sx body ct h1 hb,
          back_reads t b x sx v _ (back_reads t b c t' body ct h1 hb) h2.1⟩
  | _, .loop .., _, _, _ => by simp [back]

/-- The backward pass through an operation reads only what its cotangent and arguments read. -/
theorem backOp_reads (t : Shape) (b : Ident) (x : Ident) (sx : Shape) : {ins : List Shape} →
    {s : Shape} → (o : FOp ins s) → (args : Exprs ins) → (ct : Expr s) → ct.reads t b = false →
    Exprs.reads t b args = false → (backOp x sx o args ct).reads t b = false
  | _, _, .const .., .nil, _, _, _ => by simp [backOp]
  | _, _, .eye _, .nil, _, _, _ => by simp [backOp]
  | _, _, .unary f _, .cons a .nil, ct, h1, h2 => by
    simp only [Exprs.reads, Bool.or_false] at h2
    exact back_reads t b x sx a _ (reads_pullUnary f a ct h1 h2) h2
  | _, _, .binary f _, .cons a (.cons c .nil), ct, h1, h2 => by
    simp only [Exprs.reads, Bool.or_false, Bool.or_eq_false_iff] at h2
    simp only [backOp, reads_bin, Bool.or_eq_false_iff]
    exact ⟨back_reads t b x sx a _ (reads_pullLeft f a c ct h1 h2.1 h2.2) h2.1,
      back_reads t b x sx c _ (reads_pullRight f a c ct h1 h2.1 h2.2) h2.2⟩
  | _, _, .broadcast .., .cons a .nil, ct, h1, h2 => by
    simp only [Exprs.reads, Bool.or_false] at h2
    exact back_reads t b x sx a _ (by simp [h1]) h2
  | _, _, .contract .., .cons a (.cons c .nil), ct, h1, h2 => by
    simp only [Exprs.reads, Bool.or_false, Bool.or_eq_false_iff] at h2
    simp only [backOp, reads_bin, Bool.or_eq_false_iff]
    exact ⟨back_reads t b x sx a _ (by simp [h1, h2.2]) h2.1,
      back_reads t b x sx c _ (by simp [h1, h2.1]) h2.2⟩
  | _, _, .transpose .., .cons a .nil, ct, h1, h2 => by
    simp only [Exprs.reads, Bool.or_false] at h2
    exact back_reads t b x sx a _ (by simp [h1]) h2
  | _, _, .sum .., .cons a .nil, ct, h1, h2 => by
    simp only [Exprs.reads, Bool.or_false] at h2
    exact back_reads t b x sx a _ (by simp [h1]) h2
  | _, _, .reshape .., .cons a .nil, ct, h1, h2 => by
    simp only [Exprs.reads, Bool.or_false] at h2
    exact back_reads t b x sx a _ (by simp [h1]) h2

end

end Unread

/-! ## Shared values -/

section Share

/-- The family in which `b` of shape `t` varies too, as `v` does: the environment a `share b v`
sees. -/
noncomputable def Family.extend (F : Family W) (t : Shape) (b : Ident) (v : Expr t)
    (Dv : W →L[ℝ] Value t) (hv : HasFDerivAt (fun w => v.eval (F.E w)) Dv F.w0) : Family W where
  E w := (F.E w).set t b (v.eval (F.E w))
  w0 := F.w0
  D s n := if h : s = t ∧ n = b then h.1 ▸ Dv else F.D s n
  hD s n := by
    by_cases h : s = t ∧ n = b
    · obtain ⟨rfl, rfl⟩ := h
      simp only [and_self, dite_true, NEnv.set_val_same]
      exact hv
    · simp only [h, dite_false, NEnv.set_val_ne _ _ h]
      exact F.hD s n

theorem Family.pairG_congr_mem (F : Family W) (V : List (Shape × Ident)) (dw : W)
    {g h : (p : Shape × Ident) → Expr p.1}
    (hgh : ∀ p ∈ V, ∑ j, (g p).eval (F.E F.w0) j * F.D p.1 p.2 dw j =
      ∑ j, (h p).eval (F.E F.w0) j * F.D p.1 p.2 dw j) :
    F.pairG V dw g = F.pairG V dw h := by
  unfold Family.pairG
  congr 1
  exact List.map_congr_left hgh

theorem Family.pairG_append (F : Family W) (V : List (Shape × Ident)) (q : Shape × Ident) (dw : W)
    (g : (p : Shape × Ident) → Expr p.1) :
    F.pairG (V ++ [q]) dw g = F.pairG V dw g + ∑ j, (g q).eval (F.E F.w0) j * F.D q.1 q.2 dw j := by
  simp [Family.pairG]

end Share

/-! ## Every program made of operations and shared values -/

section Programs

mutual

/-- **The backward pass computes the transpose of the derivative**, along every family of
environments, for every program made of operations and shared values that are differentiable at
their inputs, whose bound variables are distinct, unread outside their binder, and not among the
varying variables. -/
theorem back_spec : ∀ (F : Family W) (V : List (Shape × Ident)) {t : Shape} (e : Expr t),
    V.Nodup → (∀ s n, (s, n) ∉ V → F.D s n = 0) → (∀ q ∈ e.binders, q ∉ V) →
    e.binders.Nodup → (∀ q ∈ e.binders, e.reads q.1 q.2 = false) →
    Supported e = true → DiffAt (F.E F.w0) e → GradSpec F V e
  | F, V, _, .arg n, hV, h0, _, _, _, _, _ => gradSpec_arg hV h0 _ n
  | F, V, _, .op o args, hV, h0, hf, hn, hw, hs, hm =>
    backOp_spec F V o args hV h0 hf hn hw (by simpa [Supported] using hs) hm
  | _, _, _, .index .., _, _, _, _, _, hs, _ => by simp [Supported] at hs
  | _, _, _, .loop .., _, _, _, _, _, hs, _ => by simp [Supported] at hs
  | F, V, _, .share (t := t) b v body, hV, h0, hf, hn, hw, hs, hm => by
    simp only [Supported, Bool.and_eq_true] at hs
    have hnc : ((t, b) :: (v.binders ++ body.binders)).Nodup := hn
    rw [List.nodup_cons, List.nodup_append] at hnc
    obtain ⟨hbnot, hnv, hnb, -⟩ := hnc
    have hwq : ∀ q ∈ (t, b) :: (v.binders ++ body.binders),
        (v.reads q.1 q.2 || (!decide (t = q.1 ∧ b = q.2) && body.reads q.1 q.2)) = false := hw
    have hfq : ∀ q ∈ (t, b) :: (v.binders ++ body.binders), q ∉ V := hf
    have hvb : v.reads t b = false := by
      have := hwq (t, b) List.mem_cons_self
      simp only [Bool.or_eq_false_iff] at this
      exact this.1
    have hne : ∀ q ∈ v.binders ++ body.binders, q ≠ (t, b) := fun q hq h => hbnot (h ▸ hq)
    have hbody_r : ∀ q ∈ v.binders ++ body.binders, body.reads q.1 q.2 = false := fun q hq => by
      have := hwq q (List.mem_cons_of_mem _ hq)
      have hd : decide (t = q.1 ∧ b = q.2) = false := by
        simp only [decide_eq_false_iff_not]
        exact fun h => hne q hq (Prod.ext h.1.symm h.2.symm)
      simp only [hd, Bool.not_false, Bool.true_and, Bool.or_eq_false_iff] at this
      exact this.2
    have hv_r : ∀ q ∈ v.binders ++ body.binders, v.reads q.1 q.2 = false := fun q hq => by
      have := hwq q (List.mem_cons_of_mem _ hq)
      simp only [Bool.or_eq_false_iff] at this
      exact this.1
    have htbV : (t, b) ∉ V := hfq (t, b) List.mem_cons_self
    obtain ⟨DV, hDV, -⟩ := back_spec F V v hV h0
      (fun q hq => hfq q (List.mem_cons_of_mem _ (List.mem_append_left _ hq))) hnv
      (fun q hq => hv_r q (List.mem_append_left _ hq)) hs.1 hm.1
    let Dv : W →L[ℝ] Value t := ContinuousLinearMap.pi DV
    have hv : HasFDerivAt (fun w => v.eval (F.E w)) Dv F.w0 := hasFDerivAt_pi.2 fun i => hDV i
    let F' := F.extend t b v Dv hv
    let V' := V ++ [(t, b)]
    have hV' : V'.Nodup := by
      have := List.Nodup.concat htbV hV
      simpa [List.concat_eq_append] using this
    have h0' : ∀ s n, (s, n) ∉ V' → F'.D s n = 0 := by
      intro s n hsn
      have hst : ¬(s = t ∧ n = b) := fun h => hsn (by
        obtain ⟨rfl, rfl⟩ := h
        simp [V'])
      show (if h : s = t ∧ n = b then h.1 ▸ Dv else F.D s n) = 0
      rw [dif_neg hst]
      exact h0 s n fun h => hsn (List.mem_append_left _ h)
    have hf' : ∀ q ∈ v.binders ++ body.binders, q ∉ V' := fun q hq => by
      simp only [V', List.mem_append, List.mem_singleton, not_or]
      exact ⟨hfq q (List.mem_cons_of_mem _ hq), hne q hq⟩
    obtain ⟨DB, hDB, hbB⟩ := back_spec F' V' body hV' h0'
      (fun q hq => hf' q (List.mem_append_right _ hq)) hnb
      (fun q hq => hbody_r q (List.mem_append_right _ hq)) hs.2 hm.2
    have hmv' : DiffAt (F'.E F'.w0) v := (diffAt_set t b _ (F.E F.w0) v hvb).2 hm.1
    obtain ⟨DV', hDV', hbV'⟩ := back_spec F' V' v hV' h0'
      (fun q hq => hf' q (List.mem_append_left _ hq)) hnv
      (fun q hq => hv_r q (List.mem_append_left _ hq)) hs.1 hmv'
    have hsame : ∀ i, DV' i = DV i := fun i => by
      have hfun : (fun w => v.eval (F'.E w) i) = fun w => v.eval (F.E w) i := funext fun w => by
        show v.eval ((F.E w).set t b (v.eval (F.E w))) i = _
        rw [Expr.eval_set t b _ _ v hvb]
      exact (hDV' i).unique (hfun ▸ hDV i)
    refine ⟨DB, fun i => hDB i, fun ct hct dw => ?_⟩
    have hctq : ∀ q ∈ (t, b) :: (v.binders ++ body.binders), ct.reads q.1 q.2 = false := hct
    have hctb : ct.reads t b = false := hctq (t, b) List.mem_cons_self
    have hce : ct.eval (F.E F.w0) = ct.eval (F'.E F'.w0) :=
      (Expr.eval_set t b _ (F.E F.w0) ct hctb).symm
    rw [hce, hbB ct (fun q hq => hctq q (List.mem_cons_of_mem _ (List.mem_append_right _ hq))) dw,
      F'.pairG_append]
    have hD' : F'.D t b = Dv := by
      show (if h : t = t ∧ b = b then h.1 ▸ Dv else F.D t b) = Dv
      rw [dif_pos ⟨rfl, rfl⟩]
    have hcb : ∀ q ∈ v.binders, (back b t body ct).reads q.1 q.2 = false := fun q hq =>
      back_reads q.1 q.2 b t body ct (hctq q (List.mem_cons_of_mem _ (List.mem_append_left _ hq)))
        (hbody_r q (List.mem_append_left _ hq))
    have hvterm := hbV' (back b t body ct) hcb dw
    rw [F'.pairG_append, back_zero b t _ v _ hvb] at hvterm
    simp only [Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero] at hvterm
    have hterm : ∑ j, (back b t body ct).eval (F'.E F'.w0) j * F'.D t b dw j =
        F'.pairG V dw fun p => back p.2 p.1 v (back b t body ct) := by
      rw [← hvterm, hD']
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hsame j]
      rfl
    rw [hterm, ← F'.pairG_add]
    unfold Family.pairG
    congr 1
    refine List.map_congr_left fun p hp => ?_
    have hpne : ¬(t = p.1 ∧ b = p.2) := fun h => htbV (by
      rw [show p = (t, b) from Prod.ext h.1.symm h.2.symm] at hp
      exact hp)
    have hD : F'.D p.1 p.2 = F.D p.1 p.2 := by
      show (if h : p.1 = t ∧ p.2 = b then h.1 ▸ Dv else F.D p.1 p.2) = _
      rw [dif_neg fun h => hpne ⟨h.1.symm, h.2.symm⟩]
    rw [hD]
    simp only [back, hpne, if_false]
    rfl

/-- The backward pass through an operation computes the transpose of its derivative. -/
theorem backOp_spec : ∀ (F : Family W) (V : List (Shape × Ident)) {ins : List Shape} {t : Shape}
    (o : FOp ins t) (args : Exprs ins), V.Nodup → (∀ s n, (s, n) ∉ V → F.D s n = 0) →
    (∀ q ∈ (Expr.op o args).binders, q ∉ V) → (Expr.op o args).binders.Nodup →
    (∀ q ∈ (Expr.op o args).binders, (Expr.op o args).reads q.1 q.2 = false) →
    SupportedArgs args = true → DiffAtOp (F.E F.w0) o args → GradSpec F V (Expr.op o args)
  | _, _, _, _, .const .., .nil, _, _, _, _, _, _, _ => gradSpec_const _
  | _, _, _, _, .eye _, .nil, _, _, _, _, _, _, _ => gradSpec_const _
  | F, V, _, _, .unary f _, .cons a .nil, hV, h0, hf, hn, hw, hs, hm => by
    simp only [binders_op1, reads_op1] at hf hn hw
    exact gradSpec_unary f a
      (back_spec F V a hV h0 hf hn hw (by simpa [SupportedArgs] using hs) hm.1) hw hm.2
  | F, V, _, _, .binary f _, .cons a (.cons c .nil), hV, h0, hf, hn, hw, hs, hm => by
    simp only [binders_op2, reads_op2] at hf hn hw
    simp only [SupportedArgs, Bool.and_true, Bool.and_eq_true] at hs
    have hn' := List.nodup_append.1 hn
    exact gradSpec_binary f a c
      (back_spec F V a hV h0 (fun q hq => hf q (List.mem_append_left _ hq)) hn'.1
        (fun q hq => (Bool.or_eq_false_iff.1 (hw q (List.mem_append_left _ hq))).1) hs.1 hm.1)
      (back_spec F V c hV h0 (fun q hq => hf q (List.mem_append_right _ hq)) hn'.2.1
        (fun q hq => (Bool.or_eq_false_iff.1 (hw q (List.mem_append_right _ hq))).2) hs.2 hm.2.1)
      hw hm.2.2
  | F, V, _, _, .broadcast p t, .cons a .nil, hV, h0, hf, hn, hw, hs, hm => by
    simp only [binders_op1, reads_op1] at hf hn hw
    exact gradSpec_broadcast p t a
      (back_spec F V a hV h0 hf hn hw (by simpa [SupportedArgs] using hs) hm)
  | F, V, _, _, .contract q m k n, .cons a (.cons c .nil), hV, h0, hf, hnd, hw, hs, hm => by
    simp only [binders_op2, reads_op2] at hf hnd hw
    simp only [SupportedArgs, Bool.and_true, Bool.and_eq_true] at hs
    have hn' := List.nodup_append.1 hnd
    exact gradSpec_contract q m k n a c
      (back_spec F V a hV h0 (fun r hr => hf r (List.mem_append_left _ hr)) hn'.1
        (fun r hr => (Bool.or_eq_false_iff.1 (hw r (List.mem_append_left _ hr))).1) hs.1 hm.1)
      (back_spec F V c hV h0 (fun r hr => hf r (List.mem_append_right _ hr)) hn'.2.1
        (fun r hr => (Bool.or_eq_false_iff.1 (hw r (List.mem_append_right _ hr))).2) hs.2 hm.2)
      hw
  | F, V, _, _, .transpose q s t, .cons a .nil, hV, h0, hf, hn, hw, hs, hm => by
    simp only [binders_op1, reads_op1] at hf hn hw
    exact gradSpec_transpose q s t a
      (back_spec F V a hV h0 hf hn hw (by simpa [SupportedArgs] using hs) hm)
  | F, V, _, _, .sum s t, .cons a .nil, hV, h0, hf, hn, hw, hs, hm => by
    simp only [binders_op1, reads_op1] at hf hn hw
    exact gradSpec_sum s t a (back_spec F V a hV h0 hf hn hw (by simpa [SupportedArgs] using hs) hm)
  | F, V, _, _, .reshape s t h, .cons a .nil, hV, h0, hf, hn, hw, hs, hm => by
    simp only [binders_op1, reads_op1] at hf hn hw
    exact gradSpec_reshape s t h a
      (back_spec F V a hV h0 hf hn hw (by simpa [SupportedArgs] using hs) hm)

end

/-- The family in which only `x` varies: `ρ` with `x` set to `w`. -/
noncomputable def Family.single (ρ : NEnv) (sx : Shape) (x : Ident) (v : Value sx) :
    Family (Value sx) where
  E w := ρ.set sx x w
  w0 := v
  D t n := if h : t = sx ∧ n = x then h.1 ▸ ContinuousLinearMap.id ℝ (Value sx) else 0
  hD t n := by
    by_cases h : t = sx ∧ n = x
    · obtain ⟨rfl, rfl⟩ := h
      simp only [and_self, dite_true, NEnv.set_val_same]
      exact hasFDerivAt_id v
    · simp only [h, dite_false, NEnv.set_val_ne _ _ h]
      exact hasFDerivAt_const _ _

/-- **The backward pass computes the gradient** of a scalar program made of operations and shared
values that are differentiable at their inputs, whose shared variables are bound once and not read
outside their binder, other than `x`. -/
theorem back_gradient {x : Ident} {sx : Shape} {ρ : NEnv} {v : Value sx} (e : Expr [])
    (hs : Supported e = true) (hw : WellBound e = true) (hx : (sx, x) ∉ e.binders)
    (hm : DiffAt (ρ.set sx x v) e) :
    (back x sx e (.cst [] 1)).eval (ρ.set sx x v) =
      gradientOf (fun w => e.eval (ρ.set sx x w) ()) v := by
  simp only [WellBound, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    Bool.not_eq_eq_eq_not, Bool.not_true] at hw
  have h0 : ∀ s n, (s, n) ∉ [(sx, x)] → (Family.single ρ sx x v).D s n = 0 := by
    intro s n hsn
    have hst : ¬(s = sx ∧ n = x) := fun h => hsn (by obtain ⟨rfl, rfl⟩ := h; simp)
    show (if h : s = sx ∧ n = x then _ else 0) = 0
    rw [dif_neg hst]
  have hf : ∀ q ∈ e.binders, q ∉ [(sx, x)] := fun q hq h => hx (by
    rw [List.mem_singleton] at h
    exact h ▸ hq)
  obtain ⟨D, hD, hb⟩ := back_spec (Family.single ρ sx x v) [(sx, x)] e (List.nodup_singleton _)
    h0 hf hw.1 hw.2 hs hm
  funext i
  have hD0 : HasFDerivAt (fun w => e.eval (ρ.set sx x w) ()) (D ()) v := hD ()
  rw [gradientOf, hD0.fderiv]
  have h := hb (.cst [] 1) (fun q _ => by simp) (Pi.single i 1)
  have hid : (Family.single ρ sx x v).D sx x = ContinuousLinearMap.id ℝ (Value sx) := by
    show (if h : sx = sx ∧ x = x then h.1 ▸ ContinuousLinearMap.id ℝ (Value sx) else 0) = _
    rw [dif_pos ⟨rfl, rfl⟩]
  simp only [Family.pairG, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    hid, ContinuousLinearMap.id_apply, Pi.single_apply, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, if_true] at h
  have h' : (back x sx e (.cst [] 1)).eval (ρ.set sx x v) i =
      ∑ u : Unit, ((1 : ℚ) : ℝ) * (D u) (Pi.single i 1) := h.symm
  rw [h']
  simp

end Programs

end Axle
