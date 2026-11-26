import Axle.Derivative.Basic
import Axle.Operation.Table

/-! # Derivatives of entrywise operations and constants -/

namespace Axle

variable {s : Shape}

/-- The constants: their derivative is `0`, and they have no inputs. -/
noncomputable def constDerivative {out : Shape} (o : Op [] [out]) : Derivative o where
  defined _ _ := True
  jvp _ _ _ := (0, ())
  jvpLaw ι x _ _ _ := ⟨fun i => by
    show HasDerivAt (fun τ => (o.meaning ι (x τ)).1 i) 0 0
    have : ∀ τ, x τ = () := fun _ => rfl
    simp only [this]; exact hasDerivAt_const _ _, trivial⟩
  vjp _ _ _ := ()
  adjoint _ _ _ _ _ := by simp [Values.dot]

noncomputable def addDerivative (s : Shape) : Derivative (.add s) where
  defined _ _ := True
  jvp _ _ d := (fun i => d.1 i + d.2.1 i, ())
  jvpLaw _ _ _ hx _ := ⟨fun i => (hx.1 i).add (hx.2.1 i), trivial⟩
  vjp _ _ y := (y.1, y.1, ())
  adjoint _ _ y d _ := by
    show (∑ i, y.1 i * (d.1 i + d.2.1 i)) + 0 = (∑ i, y.1 i * d.1 i) + ((∑ i, y.1 i * d.2.1 i) + 0)
    simp only [add_zero, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring

noncomputable def multiplyDerivative (s : Shape) : Derivative (.multiply s) where
  defined _ _ := True
  jvp _ x d := (fun i => d.1 i * x.2.1 i + x.1 i * d.2.1 i, ())
  jvpLaw _ _ _ hx _ := ⟨fun i => (hx.1 i).mul (hx.2.1 i), trivial⟩
  vjp _ x y := (fun i => y.1 i * x.2.1 i, fun i => x.1 i * y.1 i, ())
  adjoint _ x y d _ := by
    show (∑ i, y.1 i * (d.1 i * x.2.1 i + x.1 i * d.2.1 i)) + 0 =
      (∑ i, (y.1 i * x.2.1 i) * d.1 i) + ((∑ i, (x.1 i * y.1 i) * d.2.1 i) + 0)
    simp only [add_zero, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring

noncomputable def negateDerivative (s : Shape) : Derivative (.negate s) where
  defined _ _ := True
  jvp _ _ d := (fun i => -d.1 i, ())
  jvpLaw _ _ _ hx _ := ⟨fun i => (hx.1 i).neg, trivial⟩
  vjp _ _ y := (fun i => -y.1 i, ())
  adjoint _ _ y d _ := by
    show (∑ i, y.1 i * -d.1 i) + 0 = (∑ i, -y.1 i * d.1 i) + 0
    simp only [add_zero]
    exact Finset.sum_congr rfl fun i _ => by ring

noncomputable def divideDerivative (s : Shape) : Derivative (.divide s) where
  defined _ x := ∀ i, x.2.1 i ≠ 0
  jvp _ x d := (fun i => (d.1 i * x.2.1 i - x.1 i * d.2.1 i) / x.2.1 i ^ 2, ())
  jvpLaw _ _ _ hx h := ⟨fun i => (hx.1 i).div (hx.2.1 i) (h i), trivial⟩
  vjp _ x y := (fun i => y.1 i / x.2.1 i, fun i => -((y.1 i / x.2.1 i) * (x.1 i / x.2.1 i)), ())
  adjoint _ x y d h := by
    show (∑ i, y.1 i * ((d.1 i * x.2.1 i - x.1 i * d.2.1 i) / x.2.1 i ^ 2)) + 0 =
      (∑ i, (y.1 i / x.2.1 i) * d.1 i) +
        ((∑ i, -((y.1 i / x.2.1 i) * (x.1 i / x.2.1 i)) * d.2.1 i) + 0)
    simp only [add_zero, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hx := h i
    field_simp
    ring

noncomputable def sqrtDerivative (s : Shape) : Derivative (.sqrt s) where
  defined _ x := ∀ i, 0 < x.1 i
  jvp _ x d := (fun i => d.1 i / (2 * Real.sqrt (x.1 i)), ())
  jvpLaw _ _ _ hx h := ⟨fun i => (hx.1 i).sqrt (h i).ne', trivial⟩
  vjp _ x y := (fun i => y.1 i / (Real.sqrt (x.1 i) + Real.sqrt (x.1 i)), ())
  adjoint _ x y d h := by
    show (∑ i, y.1 i * (d.1 i / (2 * Real.sqrt (x.1 i)))) + 0 =
      (∑ i, (y.1 i / (Real.sqrt (x.1 i) + Real.sqrt (x.1 i))) * d.1 i) + 0
    simp only [add_zero]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hx : 0 < Real.sqrt (x.1 i) := Real.sqrt_pos.mpr (h i)
    field_simp
    ring

noncomputable def absDerivative (s : Shape) : Derivative (.abs s) where
  defined _ x := ∀ i, x.1 i ≠ 0
  jvp _ x d := (fun i => (if 0 ≤ x.1 i then 1 else -1) * d.1 i, ())
  jvpLaw _ _ _ hx h := ⟨fun i => hasDerivAt_abs_comp (hx.1 i) (h i), trivial⟩
  vjp _ x y := (fun i => (if 0 ≤ x.1 i then 1 else -1) * y.1 i, ())
  adjoint _ x y d _ := by
    show (∑ i, y.1 i * ((if 0 ≤ x.1 i then 1 else -1) * d.1 i)) + 0 =
      (∑ i, ((if 0 ≤ x.1 i then 1 else -1) * y.1 i) * d.1 i) + 0
    simp only [add_zero]
    exact Finset.sum_congr rfl fun i _ => by ring

noncomputable def signDerivative (s : Shape) : Derivative (.sign s) where
  defined _ x := ∀ i, x.1 i ≠ 0
  jvp _ _ _ := (0, ())
  jvpLaw _ _ _ hx h := ⟨fun i => hasDerivAt_sign_comp (hx.1 i) (h i), trivial⟩
  vjp _ _ _ := (fun _ => ((0 : ℚ) : ℝ), ())
  adjoint _ _ y d _ := by
    show (∑ i, y.1 i * (0 : Value s) i) + 0 = (∑ i, ((0 : ℚ) : ℝ) * d.1 i) + 0
    simp

end Axle
