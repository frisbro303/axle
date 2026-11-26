import Axle.Operation.Rounding

/-! # Constants

`constant s c` (every entry the rational `c`) and `identity n`. A rational literal is converted to
the nearest `Float32` (within `2u`, `FloatSemantics.toReal_ofRat`); the identity is exact. -/

namespace Axle

/-- The meaning of `constant s c`. -/
noncomputable def constantMeaning (s : Shape) (c : ℚ) : Value s := fun _ => (c : ℝ)

/-- How `constant` rounds: one conversion of `c`, within `2u`. -/
noncomputable def constantRounding (s : Shape) (c : ℚ) :
    Rounding 0 [] [s] (fun _ _ => (constantMeaning s c, ())) where
  allowed u _ _ C := ∀ i, ∃ δ, |δ| ≤ 2 * u ∧ C.1 i = c * (1 + δ)
  dimSafe _ := True
  dataSafe _ _ _ := True
  bound u _ _ _ := (fun _ => 2 * u * |(c : ℝ)|, ())
  bound_nonneg u hu _ _ _ _ _ := ⟨fun _ => by positivity, trivial⟩
  law u _ _ _ _ _ _ C hC _ _ := ⟨fun i => by
    obtain ⟨δ, hδ, e⟩ := hC i
    simp only [constantMeaning, e]
    rw [show (c : ℝ) * (1 + δ) - c = c * δ by ring, abs_mul]
    nlinarith [abs_nonneg (c : ℝ)], trivial⟩

/-- The meaning of `identity n`. -/
noncomputable def identityMeaning (n : ℕ) : Value [n, n] := Value.ofMatrix 1

/-- `identity` is exact. -/
noncomputable def identityRounding (n : ℕ) :
    Rounding 0 [] [[n, n]] (fun _ _ => (identityMeaning n, ())) where
  allowed _ _ _ C := C.1 = identityMeaning n
  dimSafe _ := True
  dataSafe _ _ _ := True
  bound _ _ _ _ := (0, ())
  bound_nonneg _ _ _ _ _ _ _ := ⟨fun _ => le_rfl, trivial⟩
  law _ _ _ _ _ _ _ C hC _ _ := ⟨fun i => by simp [hC], trivial⟩

end Axle
