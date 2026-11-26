import Axle.Derivative.Reverse

/-! # The gradient of a scalar program

`gradTerm t` is the program computing the gradient of a scalar-valued program `t` with respect to
all of its inputs: reverse mode seeded with `1`. `gradTerm_correct`: along every direction `D`, the
derivative of `t` is the inner product of the gradient with `D`. -/

namespace Axle

/-- The gradient program of a scalar program (`none` if it has loops). -/
def gradTerm {ins : List Shape} (t : Term (Shape.kinds ins) [[]]) :
    Option (Term (Shape.kinds ins) ins) :=
  (t.revK (.tensor [] :: Shape.kinds ins) (fun v => .there v) (.cons .here .nil)
      (CotMap.empty _) fun _ _ c => materialize ins c fun _ _ xs => some (.ret xs)).map
    (.op (.constant [] 1) (fun j => absurd j.isLt (by simp [Op.indices])) .nil)

/-- `x + τ • D`, for each tensor. -/
def Values.line : (ss : List Shape) → Values ss → Values ss → ℝ → Values ss
  | [], _, _, _ => ()
  | _ :: ss, x, D, τ => (fun i => x.1 i + τ * D.1 i, Values.line ss x.2 D.2 τ)

theorem Env.hasDeriv_line : (ss : List Shape) → (x D : Values ss) →
    Env.HasDeriv (Shape.kinds ss) (fun τ => Env.ofValues (Values.line ss x D τ)) (Env.ofValues D)
  | [], _, _ => trivial
  | _ :: ss, x, D =>
    ⟨fun i => by
      show HasDerivAt (fun τ => x.1 i + τ * D.1 i) (D.1 i) 0
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (D.1 i)).const_add (x.1 i),
      Env.hasDeriv_line ss x.2 D.2⟩

theorem Values.line_zero : (ss : List Shape) → (x D : Values ss) → Values.line ss x D 0 = x
  | [], _, _ => rfl
  | _ :: ss, x, D => by
    show ((fun i => x.1 i + 0 * D.1 i), Values.line ss x.2 D.2 0) = x
    rw [Values.line_zero ss x.2 D.2]
    exact Prod.ext (funext fun i => by simp) rfl

theorem Env.dot_ofValues : (ss : List Shape) → (A : Env (Shape.kinds ss)) → (D : Values ss) →
    Env.dot (Shape.kinds ss) A (Env.ofValues D) = Values.dot ss (Env.toValues ss A) D
  | [], _, _ => rfl
  | _ :: ss, (a, A), D => by
    show (∑ i, a i * D.1 i) + Env.dot (Shape.kinds ss) A (Env.ofValues D.2) =
      (∑ i, a i * D.1 i) + Values.dot ss (Env.toValues ss A) D.2
    rw [Env.dot_ofValues ss A D.2]

theorem CotMap.dot_empty {Δ : Scope} (σ : Env Δ) : (Γ : Scope) → (d : Env Γ) →
    Env.dot Γ ((CotMap.empty Γ : CotMap Γ Δ).val σ) d = 0
  | [], _ => rfl
  | .tensor _ :: Γ, d => by
    show (∑ i, (0 : Value _) i * d.1 i) + Env.dot Γ ((CotMap.empty Γ : CotMap Γ Δ).val σ) d.2 = 0
    rw [CotMap.dot_empty σ Γ d.2]; simp
  | .counter :: Γ, d => CotMap.dot_empty σ Γ d.2

instance : Unique (Index []) := inferInstanceAs (Unique Unit)

/-- **The gradient is correct.** If `t` is differentiable at `x`, its gradient program's result
`G` satisfies: for every direction `D`, the derivative of `τ ↦ t(x + τ D)` at `0` is `⟨G, D⟩`. -/
theorem gradTerm_correct {ins : List Shape} (t : Term (Shape.kinds ins) [[]]) {g : Term (Shape.kinds ins) ins}
    (hg : gradTerm t = some g) (x D : Values ins) (hdef : t.Defined (Env.ofValues x)) :
    HasDerivAt (fun τ => (t.meaning (Env.ofValues (Values.line ins x D τ))).1 ())
      (Values.dot ins (g.meaning (Env.ofValues x)) D) 0 := by
  simp only [gradTerm, Option.map_eq_some_iff] at hg
  obtain ⟨u, hu, rfl⟩ := hg
  set σ : Env (.tensor [] :: Shape.kinds ins) := (fun _ => ((1 : ℚ) : ℝ), Env.ofValues x)
  have hline := Env.hasDeriv_line ins x D
  obtain ⟨A, hA, hderiv⟩ := t.revK_spec _ _ _ _ _ (fun τ => Env.ofValues (Values.line ins x D τ))
    (Env.ofValues D) σ (fun A => Env.toValues ins A) hline (fun v => by rw [Values.line_zero]; rfl)
    (by rw [Values.line_zero]; exact hdef)
    (fun Δ' g' c' σ' u' _ hK => materialize_spec ins c' _ σ' id
      (fun _ _ xs σ'' u'' _ h => by simp only [Option.some.injEq] at h; subst h; rfl) hK) hu
  show HasDerivAt _ (Values.dot ins (u.meaning σ) D) 0
  rw [hA, ← Env.dot_ofValues, ← sub_zero (Env.dot _ A _), ← CotMap.dot_empty σ (Shape.kinds ins) (Env.ofValues D)]
  convert hderiv using 1
  · funext τ
    show _ = (∑ i : Index [], ((1 : ℚ) : ℝ) * (t.meaning _).1 i) + 0
    simp only [Rat.cast_one, one_mul, add_zero, Fintype.sum_unique]
    rfl
  · exact CotMap.dot_empty σ _ _

end Axle
