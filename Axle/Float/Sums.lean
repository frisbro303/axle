import Axle.Float.Model
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-! # Rounded sums and products

A backend such as XLA may sum in any order, in blocks, in parallel, or with fused multiply-adds.
`FlSum` describes every such evaluation of a sum, and the lemmas here bound how far any of them is
from the exact sum (Higham's `γₙ` bounds), together with the error lemmas for one rounded
product, reciprocal and square root. -/

namespace Axle

open Matrix

/-- `FlSum u f s x`: `x` is a possible floating-point value of `∑ k ∈ s, f k`. The terms are
added in any order and grouping (any binary tree), each addition rounded with relative error at
most `u`, and each term may carry one rounding of its own (a rounded product `a*b`; a fused
multiply-add is the case `δ = 0`). -/
inductive FlSum (u : ℝ) {ι : Type*} [DecidableEq ι] (f : ι → ℝ) : Finset ι → ℝ → Prop
  | empty : FlSum u f ∅ 0
  | single (k : ι) (δ : ℝ) (hδ : |δ| ≤ u) : FlSum u f {k} (f k * (1 + δ))
  | split (s t : Finset ι) (x y δ : ℝ) (hst : Disjoint s t) (hsne : s.Nonempty) (htne : t.Nonempty)
      (hx : FlSum u f s x) (hy : FlSum u f t y) (hδ : |δ| ≤ u) :
      FlSum u f (s ∪ t) ((x + y) * (1 + δ))

/-- One rounding on top of an error: if `|x - y| ≤ E`, then `|x(1+δ) - y| ≤ (1+u)E + u|y|`. -/
theorem abs_round_sub_le {x y E u δ : ℝ} (hδ : |δ| ≤ u) (hx : |x - y| ≤ E) :
    |x * (1 + δ) - y| ≤ (1 + u) * E + u * |y| := by
  have hxy : |x| ≤ |y| + E := by have := abs_sub_abs_le_abs_sub x y; linarith
  have hE : 0 ≤ E := (abs_nonneg _).trans hx
  calc |x * (1 + δ) - y| = |(x - y) + x * δ| := by congr 1; ring
    _ ≤ |x - y| + |x| * |δ| := by rw [← abs_mul]; exact abs_add_le _ _
    _ ≤ E + (|y| + E) * u := add_le_add hx (mul_le_mul hxy hδ (abs_nonneg _) (by linarith [abs_nonneg y]))
    _ = (1 + u) * E + u * |y| := by ring

/-- The error of a product of two approximations: if `|X - x| ≤ Ex` and `|Y - y| ≤ Ey`,
    then `|XY - xy| ≤ prodErr x Ex y Ey`. -/
def prodErr (x Ex y Ey : ℝ) : ℝ := Ex * (|y| + Ey) + |x| * Ey

theorem abs_mul_sub_mul_le {X x Ex Y y Ey : ℝ} (hX : |X - x| ≤ Ex) (hY : |Y - y| ≤ Ey) :
    |X * Y - x * y| ≤ prodErr x Ex y Ey := by
  have hY' : |Y| ≤ |y| + Ey := by have := abs_sub_abs_le_abs_sub Y y; linarith
  have hEx : 0 ≤ Ex := (abs_nonneg _).trans hX
  calc |X * Y - x * y| = |(X - x) * Y + x * (Y - y)| := by congr 1; ring
    _ ≤ |X - x| * |Y| + |x| * |Y - y| := by rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
    _ ≤ Ex * (|y| + Ey) + |x| * Ey :=
        add_le_add (mul_le_mul hX hY' (abs_nonneg _) hEx) (mul_le_mul_of_nonneg_left hY (abs_nonneg _))

/-- Higham's summation bound, for every order: a float sum of `n` terms is within
    `γₙ · ∑|fₖ|` of the exact sum, whichever tree it was summed along. -/
theorem FlSum.error {u : ℝ} {ι : Type*} [DecidableEq ι] {f : ι → ℝ} {s : Finset ι} {x : ℝ}
    (h : FlSum u f s x) (hu : 0 ≤ u) (hcard : (s.card : ℝ) * u < 1) :
    |x - ∑ k ∈ s, f k| ≤ gamma u s.card * ∑ k ∈ s, |f k| := by
  induction h with
  | empty => simp
  | single k δ hδ =>
    have hγ := u_le_gamma hu (t := 1) le_rfl (by simpa using hcard)
    simp only [Finset.sum_singleton, Finset.card_singleton]
    have := abs_round_sub_le hδ (show |f k - f k| ≤ 0 by simp)
    have := mul_le_mul_of_nonneg_right hγ (abs_nonneg (f k))
    linarith
  | split s t x y δ hst hsne htne hx hy hδ ihx ihy =>
    rw [Finset.card_union_of_disjoint hst] at hcard ⊢
    rw [Finset.sum_union hst, Finset.sum_union hst]
    have hcs := hsne.card_pos
    have hct := htne.card_pos
    obtain ⟨k, hk⟩ : ∃ k, s.card + t.card = k + 1 := ⟨s.card + t.card - 1, by omega⟩
    rw [hk] at hcard ⊢
    have hku : (k : ℝ) * u < 1 := by push_cast at hcard; linarith
    have hsu : (s.card : ℝ) * u < 1 := lt_of_le_of_lt
      (mul_le_mul_of_nonneg_right (by exact_mod_cast (by omega : s.card ≤ k)) hu) hku
    have htu : (t.card : ℝ) * u < 1 := lt_of_le_of_lt
      (mul_le_mul_of_nonneg_right (by exact_mod_cast (by omega : t.card ≤ k)) hu) hku
    have gs : gamma u s.card ≤ gamma u k := gamma_mono hu (by omega) hku
    have gt : gamma u t.card ≤ gamma u k := gamma_mono hu (by omega) hku
    have step := gamma_succ hu k hcard
    have Ex := ihx hsu
    have Ey := ihy htu
    have hS : |∑ k ∈ s, f k + ∑ k ∈ t, f k| ≤ ∑ k ∈ s, |f k| + ∑ k ∈ t, |f k| :=
      (abs_add_le _ _).trans
        (add_le_add (Finset.abs_sum_le_sum_abs _ _) (Finset.abs_sum_le_sum_abs _ _))
    have hTs : 0 ≤ ∑ k ∈ s, |f k| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have hTt : 0 ≤ ∑ k ∈ t, |f k| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    generalize ∑ k ∈ s, f k = Ss at Ex hS ⊢
    generalize ∑ k ∈ t, f k = St at Ey hS ⊢
    generalize ∑ k ∈ s, |f k| = Ts at Ex hS hTs ⊢
    generalize ∑ k ∈ t, |f k| = Tt at Ey hS hTt ⊢
    have hxy : |(x + y) - (Ss + St)| ≤ gamma u k * (Ts + Tt) :=
      calc |(x + y) - (Ss + St)| = |(x - Ss) + (y - St)| := by congr 1; ring
        _ ≤ |x - Ss| + |y - St| := abs_add_le _ _
        _ ≤ gamma u s.card * Ts + gamma u t.card * Tt := add_le_add Ex Ey
        _ ≤ gamma u k * Ts + gamma u k * Tt :=
            add_le_add (mul_le_mul_of_nonneg_right gs hTs) (mul_le_mul_of_nonneg_right gt hTt)
        _ = gamma u k * (Ts + Tt) := by ring
    calc |(x + y) * (1 + δ) - (Ss + St)|
        ≤ (1 + u) * (gamma u k * (Ts + Tt)) + u * |Ss + St| := abs_round_sub_le hδ hxy
      _ ≤ (1 + u) * (gamma u k * (Ts + Tt)) + u * (Ts + Tt) := by gcongr
      _ = (gamma u k + u + gamma u k * u) * (Ts + Tt) := by ring
      _ ≤ gamma u (k + 1) * (Ts + Tt) := mul_le_mul_of_nonneg_right step (by linarith)

/-- Errors in the factors of a dot product add up termwise. -/
lemma abs_dot_sub_le {ι : Type*} [Fintype ι] {X x Ex Y y Ey : ι → ℝ}
    (hX : ∀ k, |X k - x k| ≤ Ex k) (hY : ∀ k, |Y k - y k| ≤ Ey k) :
    |∑ k, X k * Y k - ∑ k, x k * y k| ≤ ∑ k, prodErr (x k) (Ex k) (y k) (Ey k) := by
  rw [← Finset.sum_sub_distrib]
  exact (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun k _ => abs_mul_sub_mul_le (hX k) (hY k))

/-- The computed terms are no larger than the exact ones plus their error. -/
lemma sum_abs_mul_le {ι : Type*} [Fintype ι] {X x Ex Y y Ey : ι → ℝ}
    (hX : ∀ k, |X k - x k| ≤ Ex k) (hY : ∀ k, |Y k - y k| ≤ Ey k) :
    ∑ k, |X k * Y k| ≤ ∑ k, |x k| * |y k| + ∑ k, prodErr (x k) (Ex k) (y k) (Ey k) := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun k _ => ?_
  have h1 := abs_sub_abs_le_abs_sub (X k * Y k) (x k * y k)
  have h2 := abs_mul_sub_mul_le (hX k) (hY k)
  rw [abs_mul (x k)] at h1
  linarith

/-- One entry of a float matrix product: approximate rows `X ≈ x` and columns `Y ≈ y`,
multiplied and summed in any order. -/
lemma FlSum.dot_error {ι : Type*} [Fintype ι] [DecidableEq ι] {u C : ℝ} {X x Ex Y y Ey : ι → ℝ}
    (hC : FlSum u (fun k => X k * Y k) Finset.univ C) (hu : 0 ≤ u)
    (hn : (Fintype.card ι : ℝ) * u < 1)
    (hX : ∀ k, |X k - x k| ≤ Ex k) (hY : ∀ k, |Y k - y k| ≤ Ey k) :
    |C - ∑ k, x k * y k| ≤ (∑ k, prodErr (x k) (Ex k) (y k) (Ey k))
      + gamma u (Fintype.card ι) * (∑ k, |x k| * |y k| + ∑ k, prodErr (x k) (Ex k) (y k) (Ey k)) := by
  have hsum := hC.error hu (by simpa using hn)
  simp only [Finset.card_univ] at hsum
  have hin := abs_dot_sub_le hX hY
  have hmag := mul_le_mul_of_nonneg_left (sum_abs_mul_le hX hY) (gamma_nonneg hu hn)
  have htri := abs_sub_le C (∑ k, X k * Y k) (∑ k, x k * y k)
  linarith

/-! ## Each primitive's float model, error bound and law -/

/-- Summing left to right is one of the allowed orders. -/
theorem foldl_flSum (R : RoundingModel) {ι : Type*} [DecidableEq ι] (f : ι → ℝ) :
    ∀ (l : List ι) (s : Finset ι) (acc : ℝ), l.Nodup → (∀ k ∈ l, k ∉ s) →
      FlSum R.u f s acc → (s = ∅ → acc = 0) →
      FlSum R.u f (s ∪ l.toFinset) (l.foldl (fun acc k => R.fl (acc + R.fl (f k))) acc)
  | [], s, acc, _, _, h, _ => by simpa using h
  | k :: l, s, acc, hnd, hdis, h, h0 => by
    rw [List.nodup_cons] at hnd
    obtain ⟨δ₁, hδ₁, e₁⟩ := R.fl_rel (f k)
    have hk : k ∉ s := hdis k List.mem_cons_self
    have hstep : FlSum R.u f (s ∪ {k}) (R.fl (acc + R.fl (f k))) := by
      by_cases hs : s = ∅
      · subst hs
        rw [h0 rfl, zero_add, R.fl_idem, e₁, Finset.empty_union]
        exact .single k δ₁ hδ₁
      · obtain ⟨δ₂, hδ₂, e₂⟩ := R.fl_rel (acc + f k * (1 + δ₁))
        rw [e₁, e₂]
        exact .split s {k} acc _ δ₂ (Finset.disjoint_singleton_right.mpr hk)
          (Finset.nonempty_iff_ne_empty.mpr hs) (Finset.singleton_nonempty k) h (.single k δ₁ hδ₁) hδ₂
    have := foldl_flSum R f l (s ∪ {k}) _ hnd.2
      (by
        intro k' hk' hmem
        rcases Finset.mem_union.mp hmem with h' | h'
        · exact hdis k' (List.mem_cons_of_mem _ hk') h'
        · rw [Finset.mem_singleton] at h'; subst h'; exact hnd.1 hk')
      hstep (by intro h'; simp at h')
    simp only [List.foldl_cons]
    convert this using 1
    ext x; simp [List.toFinset_cons]

/-- The error of a reciprocal of an approximation: if `|X - x| ≤ E < |x|`, then
`|1/X - 1/x| ≤ E / ((|x| - E)·|x|)`. -/
theorem abs_inv_sub_inv_le {X x E : ℝ} (hX : |X - x| ≤ E) (hE : E < |x|) :
    |X⁻¹ - x⁻¹| ≤ E / ((|x| - E) * |x|) := by
  have hx : 0 < |x| := lt_of_le_of_lt ((abs_nonneg _).trans hX) hE
  have hX' : |x| - E ≤ |X| := by
    have := abs_sub_abs_le_abs_sub x X
    rw [abs_sub_comm] at this
    linarith
  have hX0 : X ≠ 0 := abs_pos.mp (by linarith)
  have hx0 : x ≠ 0 := abs_pos.mp hx
  rw [inv_sub_inv hX0 hx0, abs_div, abs_mul, abs_sub_comm]
  exact div_le_div₀ ((abs_nonneg _).trans hX) hX (mul_pos (by linarith) hx)
    (mul_le_mul_of_nonneg_right hX' (abs_nonneg x))

/-- The error of a square root of an approximation: if `|X - x| ≤ E` and `x > 0`, then
`|√X - √x| ≤ E / √x`. -/
theorem abs_sqrt_sub_sqrt_le {X x E : ℝ} (hX : |X - x| ≤ E) (hx : 0 < x) :
    |Real.sqrt X - Real.sqrt x| ≤ E / Real.sqrt x := by
  have hsx : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx
  rw [le_div_iff₀ hsx]
  rcases le_or_gt 0 X with h0 | h0
  · have hsX := Real.sqrt_nonneg X
    have hprod : (Real.sqrt X - Real.sqrt x) * (Real.sqrt X + Real.sqrt x) = X - x := by
      have := Real.mul_self_sqrt h0
      have := Real.mul_self_sqrt hx.le
      nlinarith
    calc |Real.sqrt X - Real.sqrt x| * Real.sqrt x
        ≤ |Real.sqrt X - Real.sqrt x| * (Real.sqrt X + Real.sqrt x) :=
          mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
      _ = |X - x| := by
          rw [← abs_of_nonneg (by positivity : 0 ≤ Real.sqrt X + Real.sqrt x), ← abs_mul, hprod]
      _ ≤ E := hX
  · rw [Real.sqrt_eq_zero_of_nonpos h0.le, zero_sub, abs_neg, abs_of_pos hsx,
      Real.mul_self_sqrt hx.le]
    have := le_abs_self (x - X)
    rw [abs_sub_comm] at this
    linarith


end Axle
