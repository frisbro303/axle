import Mathlib
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.GCongr

namespace Axle

/-- Higham's `γₙ = n·u / (1 - n·u)`: the error factor of `n` accumulated roundings of size `u`. -/
noncomputable def gamma (u : ℝ) (n : ℕ) : ℝ := n * u / (1 - n * u)

theorem gamma_nonneg {u : ℝ} (hu : 0 ≤ u) {n : ℕ} (h : (n : ℝ) * u < 1) : 0 ≤ gamma u n := by
  unfold gamma
  exact div_nonneg (by positivity) (by linarith)

/-- More roundings, more error. -/
theorem gamma_mono {u : ℝ} (hu : 0 ≤ u) {a b : ℕ} (hab : a ≤ b) (h : (b : ℝ) * u < 1) :
    gamma u a ≤ gamma u b := by
  have hab' : (a : ℝ) ≤ b := by exact_mod_cast hab
  have h1 : (a : ℝ) * u ≤ b * u := mul_le_mul_of_nonneg_right hab' hu
  unfold gamma
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith

/-- One more rounding on top of `γₖ` stays within `γₖ₊₁`. -/
theorem gamma_succ {u : ℝ} (hu : 0 ≤ u) (k : ℕ) (hk : ((k + 1 : ℕ) : ℝ) * u < 1) :
    gamma u k + u + gamma u k * u ≤ gamma u (k + 1) := by
  unfold gamma
  push_cast at *
  have h1 : 0 < 1 - (k + 1) * u := by linarith
  have h0 : 0 < 1 - k * u := by nlinarith
  rw [show k * u / (1 - k * u) + u + k * u / (1 - k * u) * u
      = (k + 1) * u / (1 - k * u) by field_simp; ring]
  exact div_le_div_of_nonneg_left (by positivity) h1 (by nlinarith)

theorem u_le_gamma {u : ℝ} (hu : 0 ≤ u) {t : ℕ} (ht : 1 ≤ t) (h : (t : ℝ) * u < 1) :
    u ≤ gamma u t := by
  have ht' : (1 : ℝ) ≤ t := by exact_mod_cast ht
  unfold gamma
  rw [le_div_iff₀ (by linarith)]
  nlinarith [mul_le_mul_of_nonneg_right ht' hu, mul_nonneg (mul_nonneg (by linarith : (0:ℝ) ≤ t) hu) hu]

/-- The standard model of floating-point arithmetic: every operation is the exact real one,
    rounded with relative error at most `u`. It is assumed of the hardware, not proved. -/
structure RoundingModel where
  /-- The unit roundoff. -/
  u : ℝ
  /-- The unit roundoff is nonnegative. -/
  u_nonneg : 0 ≤ u
  /-- Rounding a real to the nearest representable float, seen as a real. -/
  fl : ℝ → ℝ
  /-- Rounding has relative error at most `u`. -/
  fl_rel : ∀ x, ∃ δ, |δ| ≤ u ∧ fl x = x * (1 + δ)
  /-- Rounding a value that is already a float changes nothing. -/
  fl_idem : ∀ x, fl (fl x) = fl x

/-- `γₙ` for this model's unit roundoff. -/
noncomputable def RoundingModel.γ (R : RoundingModel) (n : ℕ) : ℝ := gamma R.u n

/-- The unit roundoff of IEEE binary32 (`Float32`) under round-to-nearest: `2⁻²⁴`. -/
noncomputable def u32 : ℝ := (1 / 2) ^ 24

/-- The `Float32` nearest (up to double rounding) to a rational: `num / den` in `Float`, then
rounded to `Float32`. Literals are converted this way both in Lean and for the backend. -/
def ratToF32 (q : ℚ) : Float32 := (Float.ofInt q.num / Float.ofNat q.den).toFloat32

/-- How `Float32` realizes a rounding model (with `R.u = u32`).
This is the only trusted assumption about `Float32`. -/
structure FloatSemantics (R : RoundingModel) where
  /-- The real number a float stands for. -/
  toReal : Float32 → ℝ
  /-- `0` is exact. -/
  toReal_zero : toReal 0 = 0
  /-- Addition is the rounded real sum. -/
  toReal_add : ∀ x y, toReal (x + y) = R.fl (toReal x + toReal y)
  /-- Multiplication is the rounded real product. -/
  toReal_mul : ∀ x y, toReal (x * y) = R.fl (toReal x * toReal y)
  /-- `1` is exact. -/
  toReal_one : toReal 1 = 1
  /-- Negation is exact. -/
  toReal_neg : ∀ x, toReal (-x) = -toReal x
  /-- Division is the rounded real quotient. -/
  toReal_div : ∀ x y, toReal (x / y) = R.fl (toReal x / toReal y)
  /-- Square root is the rounded real square root. -/
  toReal_sqrt : ∀ x, toReal x.sqrt = R.fl (Real.sqrt (toReal x))
  /-- Sign tests agree with the real value. -/
  toReal_nonneg_iff : ∀ x : Float32, 0 ≤ x ↔ 0 ≤ toReal x
  /-- A rational literal converts to within `2u` of its value (`ℚ → Float → Float32`, each
  step correctly rounded). -/
  toReal_ofRat : ∀ q : ℚ, ∃ δ, |δ| ≤ 2 * R.u ∧ toReal (ratToF32 q) = q * (1 + δ)

end Axle
