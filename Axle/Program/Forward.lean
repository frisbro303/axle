import Axle.Program.GradCorrect

/-! # Forward-mode differentiation

`tan f T e` is the tangent of the program `e`: its derivative along a direction, given the
tangents `T` of its variables. `e` has the variables `Γ` in scope, and the tangents the variables
`Δ`, into which `f` renames `Γ`. Each operation contributes its derivative applied to the tangents
of its arguments, the same formulas as the backward pass's pullbacks (`pullUnary`, `pullLeft`,
`pullRight`), which multiply entrywise. A shared value's tangent is computed once, as one more
variable in front of its value.

`tan_spec`: for a program made of operations and shared values (`Supported`) that are
differentiable at their inputs (`DiffAt`), along every family of environments, `e` has derivatives,
and `tan` computes them applied to the direction, given the tangents of its variables. -/

namespace Axle

open StableHLO

/-- Under `share`, the scope of the body, `t :: Γ`, renamed into the tangent's scope, which has the
shared value's tangent, then the value, in front of `Δ`. -/
def Rename.share {Γ Δ : Ctx} {t : Shape} (f : Rename Γ Δ) :
    Rename (.tensor t :: Γ) (.tensor t :: .tensor t :: Δ) :=
  fun x => match x.split with
    | .inl h => h ▸ (Idx.there .here : Idx (.tensor t :: .tensor t :: Δ) (.tensor t))
    | .inr y => .there (.there (f y))

/-- The tangents of the body of `share`: the shared value's is the innermost variable, and the
others are the tangents `T`, in the longer scope. -/
def tangentsShare {Γ Δ : Ctx} {t : Shape} (T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s) :
    ∀ {s : Shape}, Idx (.tensor t :: Γ) (.tensor s) → Expr (.tensor t :: .tensor t :: Δ) s :=
  fun x => match x.split with
    | .inl h => (Kind.tensor.inj h) ▸ (Expr.var .here : Expr (.tensor t :: .tensor t :: Δ) t)
    | .inr y => (T y).weaken.weaken

mutual

/-- **The tangent of `e`**, given the tangents `T` of its variables, with `f` renaming its
variables into theirs. Programs that are not made of operations alone (`Supported`) get `0`. -/
def tan {Γ Δ : Ctx} (f : Rename Γ Δ) (T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s) :
    {t : Shape} → Expr Γ t → Expr Δ t
  | _, .var y => T y
  | _, .op o args => tanOp f T o args
  | t, .index .. => .cst t 0
  | _, .share v body =>
    .share (v.rename f) (.share (tan f T v).weaken (tan (Rename.share f) (tangentsShare T) body))
  | t, .loop .. => .cst t 0

/-- The tangent of one operation applied to `args`. -/
def tanOp {Γ Δ : Ctx} (f : Rename Γ Δ) (T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s) :
    {ins : List Shape} → {t : Shape} → FOp ins t → Exprs Γ ins → Expr Δ t
  | _, _, .const s _, _ => .cst s 0
  | _, _, .eye n, _ => .cst [n, n] 0
  | _, _, .unary g _, .cons a .nil => pullUnary g (a.rename f) (tan f T a)
  | _, _, .binary g _, .cons a (.cons b .nil) =>
    .bin .add (pullLeft g (a.rename f) (b.rename f) (tan f T a))
      (pullRight g (a.rename f) (b.rename f) (tan f T b))
  | _, _, .broadcast p t, .cons a .nil => .op (.broadcast p t) (.cons (tan f T a) .nil)
  | _, _, .contract q m k n, .cons a (.cons b .nil) =>
    .bin .add (.op (.contract q m k n) (.cons (tan f T a) (.cons (b.rename f) .nil)))
      (.op (.contract q m k n) (.cons (a.rename f) (.cons (tan f T b) .nil)))
  | _, _, .transpose q s t, .cons a .nil => .op (.transpose q s t) (.cons (tan f T a) .nil)
  | _, _, .sum s t, .cons a .nil => .op (.sum s t) (.cons (tan f T a) .nil)
  | _, _, .reshape s t h, .cons a .nil => .op (.reshape s t h) (.cons (tan f T a) .nil)

end

variable {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- **`e` has derivatives `D i` along the family, and `tan` computes them along `dw`**, given that
the tangents `T` of its variables are their derivatives along `dw`. -/
def TanSpec {Γ Δ : Ctx} (F : Family W Δ) (f : Rename Γ Δ) (dw : W)
    (T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s) {t : Shape} (e : Expr Γ t) : Prop :=
  ∃ D : Index t → (W →L[ℝ] ℝ),
    (∀ i, HasFDerivAt (fun w => e.eval (Env.pull f (F.E w)) i) (D i) F.w0) ∧
    ∀ i, (tan f T e).eval (F.E F.w0) i = D i dw

/-- The derivatives of the family the body of a `share` sees: the shared value's tangent, which does
not vary, then the value, whose derivative is `Dv`, in front of the family's variables. -/
def Family.shareD {Δ : Ctx} {t : Shape} (F : Family W Δ) (Dv : W →L[ℝ] Value t) :
    {s : Shape} → Idx (.tensor t :: .tensor t :: Δ) (.tensor s) → (W →L[ℝ] Value s)
  | _, .here => 0
  | _, .there .here => Dv
  | _, .there (.there x) => F.D x

/-- The family the body of a `share` sees: the shared value's tangent `c`, then its value `V w`, in
front of the family's environment. -/
noncomputable def Family.share {Δ : Ctx} {t : Shape} (F : Family W Δ) (c : Value t) (V : W → Value t)
    (Dv : W →L[ℝ] Value t) (hv : HasFDerivAt V Dv F.w0) : Family W (.tensor t :: .tensor t :: Δ) where
  E w := (c, V w, F.E w)
  w0 := F.w0
  D := F.shareD Dv
  hD x := by
    cases x with
    | here => exact hasFDerivAt_const c F.w0
    | there x =>
      cases x with
      | here => exact hv
      | there x => exact F.hD x

theorem Env.pull_share {Γ Δ : Ctx} {t : Shape} (f : Rename Γ Δ) (c a : Value t) (ρ : Env Δ) :
    Env.pull (Rename.share (t := t) f) ((c, a, ρ) : Env (.tensor t :: .tensor t :: Δ)) =
      (a, Env.pull f ρ) :=
  Env.ext fun x => by
    rw [Env.get_pull]
    cases x with
    | here => rfl
    | there x => exact (Env.get_pull f ρ x).symm

section Ops

variable {Γ Δ : Ctx} {F : Family W Δ} {f : Rename Γ Δ} {dw : W}
  {T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s}

theorem tanSpec_const {t : Shape} (o : FOp [] t) : TanSpec F f dw T (Expr.op o .nil) := by
  refine ⟨fun _ => 0, fun i => ?_, fun i => ?_⟩
  · show HasFDerivAt (fun _ : W => o.meaning () i) 0 F.w0
    exact hasFDerivAt_const _ _
  · cases o <;> simp [tan, tanOp]

theorem tanSpec_unary {s : Shape} (g : UnaryFn) (a : Expr Γ s) (ha : TanSpec F f dw T a)
    (hd : ∀ i, DifferentiableAt ℝ g.eval (a.eval (Env.pull f (F.E F.w0)) i)) :
    TanSpec F f dw T (Expr.op (.unary g s) (.cons a .nil)) := by
  obtain ⟨D, hD, ht⟩ := ha
  refine ⟨fun i => g.deriv (a.eval (Env.pull f (F.E F.w0)) i) • D i, fun i => ?_, fun i => ?_⟩
  · exact (g.hasDerivAt (hd i)).comp_hasFDerivAt F.w0 (hD i)
  · show (pullUnary g (a.rename f) (tan f T a)).eval (F.E F.w0) i = _
    rw [eval_pullUnary, ht, Expr.eval_rename_pull]
    simp [mul_comm]

theorem tanSpec_binary {s : Shape} (g : BinaryFn) (a c : Expr Γ s) (ha : TanSpec F f dw T a)
    (hc : TanSpec F f dw T c)
    (hd : ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => g.eval p.1 p.2)
      (a.eval (Env.pull f (F.E F.w0)) i, c.eval (Env.pull f (F.E F.w0)) i)) :
    TanSpec F f dw T (Expr.op (.binary g s) (.cons a (.cons c .nil))) := by
  obtain ⟨DA, hDA, htA⟩ := ha
  obtain ⟨DC, hDC, htC⟩ := hc
  refine ⟨fun i => g.derivLeft (a.eval (Env.pull f (F.E F.w0)) i) (c.eval (Env.pull f (F.E F.w0)) i) • DA i +
      g.derivRight (a.eval (Env.pull f (F.E F.w0)) i) (c.eval (Env.pull f (F.E F.w0)) i) • DC i,
    fun i => ?_, fun i => ?_⟩
  · exact g.hasFDerivAt (hDA i) (hDC i) (hd i)
  · show (Expr.bin .add (pullLeft g (a.rename f) (c.rename f) (tan f T a))
      (pullRight g (a.rename f) (c.rename f) (tan f T c))).eval (F.E F.w0) i = _
    simp only [eval_bin, BinaryFn.eval]
    rw [eval_pullLeft, eval_pullRight, htA, htC, Expr.eval_rename_pull, Expr.eval_rename_pull]
    simp [mul_comm]

theorem tanSpec_broadcast (p t : Shape) (a : Expr Γ t) (ha : TanSpec F f dw T a) :
    TanSpec F f dw T (Expr.op (.broadcast p t) (.cons a .nil)) := by
  obtain ⟨D, hD, ht⟩ := ha
  exact ⟨fun i => D (Index.snd t i), fun i => hD _, fun i => ht _⟩

theorem tanSpec_transpose (q s t : Shape) (a : Expr Γ (q ++ (s ++ t))) (ha : TanSpec F f dw T a) :
    TanSpec F f dw T (Expr.op (.transpose q s t) (.cons a .nil)) := by
  obtain ⟨D, hD, ht⟩ := ha
  exact ⟨fun i => D ((Index.swapEquiv q s t).symm i), fun i => hD _, fun i => ht _⟩

theorem tanSpec_sum (s t : Shape) (a : Expr Γ (s ++ t)) (ha : TanSpec F f dw T a) :
    TanSpec F f dw T (Expr.op (.sum s t) (.cons a .nil)) := by
  obtain ⟨D, hD, ht⟩ := ha
  refine ⟨fun i => ∑ j, D (Index.append t i j), fun i => ?_, fun i => ?_⟩
  · show HasFDerivAt (fun w => sumIdx fun j => a.eval (Env.pull f (F.E w)) (Index.append t i j)) _ F.w0
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => hD _
  · show sumIdx (fun j => (tan f T a).eval (F.E F.w0) (Index.append t i j)) = _
    simp only [sumIdx_eq, ht, FunLike.coe_sum, Finset.sum_apply]

theorem tanSpec_reshape (s t : Shape) (h : s.size = t.size) (a : Expr Γ s)
    (ha : TanSpec F f dw T a) : TanSpec F f dw T (Expr.op (.reshape s t h) (.cons a .nil)) := by
  obtain ⟨D, hD, ht⟩ := ha
  exact ⟨fun i => D ((Index.equivFin s).symm (Fin.cast h.symm (Index.equivFin t i))),
    fun i => hD _, fun i => ht _⟩

theorem tanSpec_contract (q m k n : Shape) (a : Expr Γ (q ++ (m ++ k))) (b : Expr Γ (q ++ (k ++ n)))
    (ha : TanSpec F f dw T a) (hb : TanSpec F f dw T b) :
    TanSpec F f dw T (Expr.op (.contract q m k n) (.cons a (.cons b .nil))) := by
  obtain ⟨DA, hDA, htA⟩ := ha
  obtain ⟨DB, hDB, htB⟩ := hb
  refine ⟨fun i => ∑ j : Index k,
      (a.eval (Env.pull f (F.E F.w0)) (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j)) •
        DB (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i)))) +
       b.eval (Env.pull f (F.E F.w0)) (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i)))) •
        DA (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j))),
    fun i => ?_, fun i => ?_⟩
  · show HasFDerivAt (fun w => sumIdx fun j : Index k =>
        a.eval (Env.pull f (F.E w)) (Index.append (m ++ k) (Index.fst (m ++ n) i)
          (Index.append k (Index.fst n (Index.snd (m ++ n) i)) j)) *
        b.eval (Env.pull f (F.E w)) (Index.append (k ++ n) (Index.fst (m ++ n) i)
          (Index.append n j (Index.snd n (Index.snd (m ++ n) i))))) _ F.w0
    simp only [sumIdx_eq]
    exact HasFDerivAt.fun_sum fun j _ => (hDA _).mul (hDB _)
  · show (Expr.bin .add (.op (.contract q m k n) (.cons (tan f T a) (.cons (b.rename f) .nil)))
      (.op (.contract q m k n) (.cons (a.rename f) (.cons (tan f T b) .nil)))).eval (F.E F.w0) i = _
    simp only [eval_bin, BinaryFn.eval, Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq, htA, htB,
      Expr.eval_rename_pull, FunLike.coe_sum, Finset.sum_apply, add_apply, smul_apply, smul_eq_mul,
      ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring

end Ops

mutual

/-- **The tangent computes the derivative along the direction**, along every family of
environments, for every program made of operations and shared values that are differentiable at
their inputs, given that the tangents of its variables are their derivatives. -/
theorem tan_spec : ∀ {Γ Δ : Ctx} (F : Family W Δ) (f : Rename Γ Δ) (dw : W)
    (T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s),
    (∀ {s : Shape} (y : Idx Γ (.tensor s)), (T y).eval (F.E F.w0) = F.D (f y) dw) →
    {t : Shape} → (e : Expr Γ t) → Supported e = true → DiffAt (Env.pull f (F.E F.w0)) e →
    TanSpec F f dw T e
  | _, _, F, f, dw, T, hT, _, .var y, _, _ => by
    refine ⟨fun i => (ContinuousLinearMap.proj i).comp (F.D (f y)), fun i => ?_, fun i => ?_⟩
    · have hy : (fun w => (Expr.var y).eval (Env.pull f (F.E w)) i) = fun w => (f y).get (F.E w) i :=
        funext fun w => congrFun (Env.get_pull f (F.E w) y) i
      rw [hy]
      exact (hasFDerivAt_apply i _).comp F.w0 (F.hD (f y))
    · show (T y).eval (F.E F.w0) i = _
      rw [hT y]
      rfl
  | _, _, F, f, dw, T, hT, _, .op o args, hs, hm =>
    tanOp_spec F f dw T hT o args (by simpa [Supported] using hs) hm
  | _, _, _, _, _, _, _, _, .index .., hs, _ => by simp [Supported] at hs
  | _, _, _, _, _, _, _, _, .loop .., hs, _ => by simp [Supported] at hs
  | _, Δ, F, f, dw, T, hT, _, .share (t := t) v body, hs, hm => by
    simp only [Supported, Bool.and_eq_true] at hs
    obtain ⟨DV, hDV, htV⟩ := tan_spec F f dw T hT v hs.1 hm.1
    let Dv : W →L[ℝ] Value t := ContinuousLinearMap.pi DV
    have hv : HasFDerivAt (fun w => v.eval (Env.pull f (F.E w))) Dv F.w0 :=
      hasFDerivAt_pi.2 fun i => hDV i
    let c : Value t := (tan f T v).eval (F.E F.w0)
    let F' := F.share c (fun w => v.eval (Env.pull f (F.E w))) Dv hv
    have hpb : ∀ w, Env.pull (Rename.share f) (F'.E w) =
        (v.eval (Env.pull f (F.E w)), Env.pull f (F.E w)) := fun w => Env.pull_share f _ _ _
    have hT' : ∀ {s : Shape} (y : Idx (.tensor t :: _) (.tensor s)),
        (tangentsShare T y).eval (F'.E F'.w0) = F'.D (Rename.share f y) dw := by
      intro s y
      cases y with
      | here =>
        show c = Dv dw
        funext i
        exact htV i
      | there y =>
        show ((T y).weaken.weaken).eval (F'.E F'.w0) = F.D (f y) dw
        show ((T y).weaken.weaken).eval ((c, (v.eval (Env.pull f (F.E F.w0)), F.E F.w0)) :
          Env (.tensor t :: .tensor t :: Δ)) = _
        exact (Expr.eval_weaken (k := .tensor t) (T y).weaken _ _).trans
          ((Expr.eval_weaken (k := .tensor t) (T y) _ _).trans (hT y))
    obtain ⟨DB, hDB, htB⟩ := tan_spec F' (Rename.share f) dw (tangentsShare T) hT' body hs.2
      (by rw [hpb]; exact hm.2)
    refine ⟨DB, fun i => ?_, fun i => ?_⟩
    · have hfun : (fun w => body.eval (Env.pull (Rename.share f) (F'.E w)) i) =
          fun w => (Expr.share v body).eval (Env.pull f (F.E w)) i := funext fun w => by
        rw [hpb]
        rfl
      exact hfun ▸ hDB i
    · rw [← htB i]
      show (tan (Rename.share f) (tangentsShare T) body).eval
        (((tan f T v).weaken.eval (((v.rename f).eval (F.E F.w0), F.E F.w0) : Env (.tensor t :: Δ)),
          (v.rename f).eval (F.E F.w0), F.E F.w0) : Env (.tensor t :: .tensor t :: Δ)) i = _
      rw [Expr.eval_weaken (k := .tensor t), Expr.eval_rename_pull]
      rfl

/-- The tangent of an operation computes its derivative along the direction. -/
theorem tanOp_spec : ∀ {Γ Δ : Ctx} (F : Family W Δ) (f : Rename Γ Δ) (dw : W)
    (T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s),
    (∀ {s : Shape} (y : Idx Γ (.tensor s)), (T y).eval (F.E F.w0) = F.D (f y) dw) →
    {ins : List Shape} → {t : Shape} → (o : FOp ins t) → (args : Exprs Γ ins) →
    SupportedArgs args = true → DiffAtOp (Env.pull f (F.E F.w0)) o args →
    TanSpec F f dw T (Expr.op o args)
  | _, _, _, _, _, _, _, _, _, .const .., .nil, _, _ => tanSpec_const _
  | _, _, _, _, _, _, _, _, _, .eye _, .nil, _, _ => tanSpec_const _
  | _, _, F, f, dw, T, hT, _, _, .unary g _, .cons a .nil, hs, hm =>
    tanSpec_unary g a (tan_spec F f dw T hT a (by simpa [SupportedArgs] using hs) hm.1) hm.2
  | _, _, F, f, dw, T, hT, _, _, .binary g _, .cons a (.cons c .nil), hs, hm => by
    simp only [SupportedArgs, Bool.and_true, Bool.and_eq_true] at hs
    exact tanSpec_binary g a c (tan_spec F f dw T hT a hs.1 hm.1) (tan_spec F f dw T hT c hs.2 hm.2.1)
      hm.2.2
  | _, _, F, f, dw, T, hT, _, _, .broadcast p t, .cons a .nil, hs, hm =>
    tanSpec_broadcast p t a (tan_spec F f dw T hT a (by simpa [SupportedArgs] using hs) hm)
  | _, _, F, f, dw, T, hT, _, _, .contract q m k n, .cons a (.cons c .nil), hs, hm => by
    simp only [SupportedArgs, Bool.and_true, Bool.and_eq_true] at hs
    exact tanSpec_contract q m k n a c (tan_spec F f dw T hT a hs.1 hm.1)
      (tan_spec F f dw T hT c hs.2 hm.2)
  | _, _, F, f, dw, T, hT, _, _, .transpose q s t, .cons a .nil, hs, hm =>
    tanSpec_transpose q s t a (tan_spec F f dw T hT a (by simpa [SupportedArgs] using hs) hm)
  | _, _, F, f, dw, T, hT, _, _, .sum s t, .cons a .nil, hs, hm =>
    tanSpec_sum s t a (tan_spec F f dw T hT a (by simpa [SupportedArgs] using hs) hm)
  | _, _, F, f, dw, T, hT, _, _, .reshape s t h, .cons a .nil, hs, hm =>
    tanSpec_reshape s t h a (tan_spec F f dw T hT a (by simpa [SupportedArgs] using hs) hm)

end

end Axle
