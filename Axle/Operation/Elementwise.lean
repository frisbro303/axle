import Axle.Operation.Rounding

/-! # Entrywise operations

`add`, `multiply`, `negate`, `divide`, `sqrt`, `abs`, `sign`, and the constants `constant` and
`identity`: their meanings and rounding rules. Arithmetic ones round once per entry; `negate`,
`abs` and `sign` are exact. -/

namespace Axle

variable {s : Shape}

/-! ## Builders -/

/-- A one-input entrywise operation `f` that rounds once per entry. `prop x E` bounds how an
input error `E` at `x` propagates through `f` (under `safe x E`). -/
noncomputable def Rounding.rounded₁ (s : Shape) (f : ℝ → ℝ) (prop : ℝ → ℝ → ℝ) (safe : ℝ → ℝ → Prop)
    (hprop : ∀ X x E, |X - x| ≤ E → safe x E → |f X - f x| ≤ prop x E)
    (hnn : ∀ x E, 0 ≤ E → 0 ≤ prop x E) :
    Rounding 0 [s] [s] (fun _ v => (fun i => f (v.1 i), ())) where
  allowed u _ X C := ∀ i, ∃ δ, |δ| ≤ u ∧ C.1 i = f (X.1 i) * (1 + δ)
  dimSafe _ := True
  dataSafe _ x E := ∀ i, safe (x.1 i) (E.1 i)
  bound u _ x E := (fun i => (1 + u) * prop (x.1 i) (E.1 i) + u * |f (x.1 i)|, ())
  bound_nonneg u hu _ _ x E hE := ⟨fun i => by
    have := hnn (x.1 i) (E.1 i) (hE.1 i); positivity, trivial⟩
  law u _ _ _ X x E C hC hX hs := ⟨fun i => by
    obtain ⟨δ, hδ, e⟩ := hC i
    rw [e]; exact abs_round_sub_le hδ (hprop _ _ _ (hX.1 i) (hs i)), trivial⟩

/-- A one-input entrywise operation `f` computed exactly. -/
noncomputable def Rounding.exact₁ (s : Shape) (f : ℝ → ℝ) (prop : ℝ → ℝ → ℝ) (safe : ℝ → ℝ → Prop)
    (hprop : ∀ X x E, |X - x| ≤ E → safe x E → |f X - f x| ≤ prop x E)
    (hnn : ∀ x E, 0 ≤ E → 0 ≤ prop x E) :
    Rounding 0 [s] [s] (fun _ v => (fun i => f (v.1 i), ())) where
  allowed _ _ X C := ∀ i, C.1 i = f (X.1 i)
  dimSafe _ := True
  dataSafe _ x E := ∀ i, safe (x.1 i) (E.1 i)
  bound _ _ x E := (fun i => prop (x.1 i) (E.1 i), ())
  bound_nonneg _ _ _ _ _ _ hE := ⟨fun i => hnn _ _ (hE.1 i), trivial⟩
  law _ _ _ _ X x E C hC hX hs := ⟨fun i => by rw [hC i]; exact hprop _ _ _ (hX.1 i) (hs i), trivial⟩

/-- A two-input entrywise operation `f` that rounds once per entry. -/
noncomputable def Rounding.rounded₂ (s : Shape) (f : ℝ → ℝ → ℝ) (prop : ℝ → ℝ → ℝ → ℝ → ℝ)
    (safe : ℝ → ℝ → ℝ → ℝ → Prop)
    (hprop : ∀ X x Ex Y y Ey, |X - x| ≤ Ex → |Y - y| ≤ Ey → safe x Ex y Ey →
      |f X Y - f x y| ≤ prop x Ex y Ey)
    (hnn : ∀ x Ex y Ey, 0 ≤ Ex → 0 ≤ Ey → 0 ≤ prop x Ex y Ey) :
    Rounding 0 [s, s] [s] (fun _ v => (fun i => f (v.1 i) (v.2.1 i), ())) where
  allowed u _ X C := ∀ i, ∃ δ, |δ| ≤ u ∧ C.1 i = f (X.1 i) (X.2.1 i) * (1 + δ)
  dimSafe _ := True
  dataSafe _ x E := ∀ i, safe (x.1 i) (E.1 i) (x.2.1 i) (E.2.1 i)
  bound u _ x E :=
    (fun i => (1 + u) * prop (x.1 i) (E.1 i) (x.2.1 i) (E.2.1 i) + u * |f (x.1 i) (x.2.1 i)|, ())
  bound_nonneg u hu _ _ x E hE := ⟨fun i => by
    have := hnn (x.1 i) (E.1 i) (x.2.1 i) (E.2.1 i) (hE.1 i) (hE.2.1 i); positivity, trivial⟩
  law u _ _ _ X x E C hC hX hs := ⟨fun i => by
    obtain ⟨δ, hδ, e⟩ := hC i
    rw [e]; exact abs_round_sub_le hδ (hprop _ _ _ _ _ _ (hX.1 i) (hX.2.1 i) (hs i)), trivial⟩

/-! ## The operations -/

/-- `x + y`, rounded. -/
noncomputable def addRounding (s : Shape) := Rounding.rounded₂ s (· + ·) (fun _ Ex _ Ey => Ex + Ey)
  (fun _ _ _ _ => True)
  (fun X x Ex Y y Ey hX hY _ => by
    rw [show X + Y - (x + y) = (X - x) + (Y - y) by ring]
    exact (abs_add_le _ _).trans (add_le_add hX hY))
  (fun _ _ _ _ h1 h2 => add_nonneg h1 h2)

/-- `x * y`, rounded. -/
noncomputable def multiplyRounding (s : Shape) := Rounding.rounded₂ s (· * ·) prodErr (fun _ _ _ _ => True)
  (fun _ _ _ _ _ _ hX hY _ => abs_mul_sub_mul_le hX hY)
  (fun _ _ _ _ h1 h2 => by unfold prodErr; positivity)

/-- `x / y`, rounded; needs the divisor's error below its size. -/
noncomputable def divideRounding (s : Shape) := Rounding.rounded₂ s (· / ·)
  (fun x Ex y Ey => prodErr x Ex y⁻¹ (Ey / (max (|y| - Ey) 0 * |y|)))
  (fun _ _ y Ey => Ey < |y|)
  (fun X x Ex Y y Ey hX hY hs => by
    simp only [div_eq_mul_inv]
    rw [max_eq_left (by linarith)]
    exact abs_mul_sub_mul_le hX (abs_inv_sub_inv_le hY hs))
  (fun x Ex y Ey h1 h2 => by
    unfold prodErr
    have : 0 ≤ Ey / (max (|y| - Ey) 0 * |y|) :=
      div_nonneg h2 (mul_nonneg (le_max_right _ _) (abs_nonneg _))
    positivity)

/-- `√x`, rounded; needs `x > 0` (where it is differentiable and the error propagates). -/
noncomputable def sqrtRounding (s : Shape) := Rounding.rounded₁ s Real.sqrt (fun x E => E / Real.sqrt x)
  (fun x _ => 0 < x)
  (fun _ _ _ hX hx => abs_sqrt_sub_sqrt_le hX hx)
  (fun _ _ h => div_nonneg h (Real.sqrt_nonneg _))

/-- `-x`, exact. -/
noncomputable def negateRounding (s : Shape) := Rounding.exact₁ s (fun x => -x) (fun _ E => E)
  (fun _ _ => True)
  (fun X x E hX _ => by rw [show -X - -x = -(X - x) by ring, abs_neg]; exact hX)
  (fun _ _ h => h)

/-- `|x|`, exact. -/
noncomputable def absRounding (s : Shape) := Rounding.exact₁ s (fun x => |x|) (fun _ E => E)
  (fun _ _ => True)
  (fun _ _ _ hX _ => (abs_abs_sub_abs_le_abs_sub _ _).trans hX)
  (fun _ _ h => h)

/-- The sign (`1` where `x ≥ 0`, else `-1`), exact; needs the error below `|x|` so the sign
cannot flip. -/
noncomputable def signRounding (s : Shape) := Rounding.exact₁ s (fun x => if 0 ≤ x then 1 else -1)
  (fun _ _ => 0) (fun x E => E < |x|)
  (fun X x E hX hs => by
    rcases le_or_gt 0 x with hx | hx
    · have : 0 ≤ X := by
        rw [abs_of_nonneg hx] at hs; have := neg_abs_le (X - x); linarith
      simp [hx, this]
    · have : ¬ 0 ≤ X := by
        rw [abs_of_neg hx] at hs; have := le_abs_self (X - x); linarith
      simp [not_le.mpr hx, this])
  (fun _ _ _ => le_rfl)

end Axle
