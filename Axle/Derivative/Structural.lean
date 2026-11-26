import Axle.Derivative.Linear
import Axle.Term.Rename

/-! # Derivatives of `reshape`, `triangle`, `concat`, `slice` and `updateSlice`

Each is linear: its derivative is the operation itself on the changes. Its gradient puts each
output cotangent back where its entry came from — `reshape` back, the blocks of a `concat` sliced
out, a `slice` written into zeros, the overwritten block of an `updateSlice` zeroed. -/

namespace Axle

/-! ## Sums over moved entries -/

/-- `reshape` is a bijection of positions, with `reshape` back as inverse. -/
theorem reshapeSel_reshapeSel (s t : Shape) (h : s.size = t.size) (o : Index s) :
    reshapeSel s t h (reshapeSel t s h.symm o) = o := by
  simp [reshapeSel]

/-- Entries of a block: positions `sliceSel k o` are where `updateSliceSel k` picks the new block. -/
theorem updateSliceSel_sliceSel (n w : ℕ) (s : Shape) (h : w ≤ n) (k : ℕ) (o : Index (w :: s)) :
    updateSliceSel n w s k (sliceSel n w s h k o) = .inr o := by
  unfold updateSliceSel sliceSel
  split
  · exact congrArg Sum.inr (Prod.ext (Fin.ext (by simp)) rfl)
  · next hr => exact absurd ⟨Nat.le_add_right _ _, Nat.add_lt_add_left o.1.isLt _⟩ hr

theorem sliceSel_of_updateSliceSel {n w : ℕ} {s : Shape} (h : w ≤ n) {k : ℕ} {p : Index (n :: s)}
    {o : Index (w :: s)} (hp : updateSliceSel n w s k p = .inr o) : sliceSel n w s h k o = p := by
  unfold updateSliceSel at hp
  split at hp
  · next hr =>
    have := Sum.inr.inj hp
    rw [← this]
    refine Prod.ext (Fin.ext ?_) rfl
    show clampOffset n w k + (p.1.val - clampOffset n w k) = p.1.val
    omega
  · cases hp

theorem updateSliceSel_inl {n w : ℕ} {s : Shape} {k : ℕ} {p q : Index (n :: s)}
    (hp : updateSliceSel n w s k p = .inl q) : q = p := by
  unfold updateSliceSel at hp
  split at hp
  · cases hp
  · exact (Sum.inl.inj hp).symm

theorem sliceSel_injective (n w : ℕ) (s : Shape) (h : w ≤ n) (k : ℕ) :
    Function.Injective (sliceSel n w s h k) := by
  intro o o' he
  have := congrArg (updateSliceSel n w s k) he
  rw [updateSliceSel_sliceSel, updateSliceSel_sliceSel] at this
  exact Sum.inr.inj this

/-- **A block written into zeros is the adjoint of taking the block.** -/
theorem sum_block (n w : ℕ) (s : Shape) (h : w ≤ n) (k : ℕ) (g : Value (w :: s))
    (f : Value (n :: s)) :
    ∑ p, pick₂ (fun _ => (0 : ℝ)) g (updateSliceSel n w s k p) * f p =
      ∑ o, g o * f (sliceSel n w s h k o) := by
  symm
  refine Fintype.sum_of_injective (sliceSel n w s h k) (sliceSel_injective n w s h k) _ _
    (fun p hp => ?_) (fun o => by rw [updateSliceSel_sliceSel]; rfl)
  rcases hq : updateSliceSel n w s k p with q | o
  · simp [pick₂]
  · exact absurd ⟨o, sliceSel_of_updateSliceSel h hq⟩ hp

/-- The value of zeros as the program computes them (the rational literal `0`). -/
theorem constantMeaning_zero (s : Shape) : constantMeaning s 0 = fun _ => (0 : ℝ) := by
  funext; simp [constantMeaning]

/-! ## Reshape and triangle -/

/-- The derivative of `reshape` reshapes the change; its gradient reshapes back. -/
noncomputable def reshapeDerivative (s t : Shape) (h : s.size = t.size) :
    Derivative (.reshape s t h) where
  defined _ _ := True
  jvp _ _ d := (fun o => d.1 (reshapeSel s t h o), ())
  jvpLaw _ _ _ hx _ := ⟨fun o => hx.1 _, trivial⟩
  vjp _ _ y := (fun o => y.1 (reshapeSel t s h.symm o), ())
  adjoint _ _ y d _ := by
    show (∑ o, y.1 o * d.1 (reshapeSel s t h o)) + 0 =
      (∑ o, y.1 (reshapeSel t s h.symm o) * d.1 o) + 0
    congr 1
    let e : Index s ≃ Index t :=
      ⟨reshapeSel t s h.symm, reshapeSel s t h, reshapeSel_reshapeSel s t h, fun o => by
        simpa using reshapeSel_reshapeSel t s h.symm o⟩
    exact (Fintype.sum_equiv e (fun o => y.1 (reshapeSel t s h.symm o) * d.1 o)
      (fun o => y.1 o * d.1 (reshapeSel s t h o)) fun o => by
        show y.1 (reshapeSel t s h.symm o) * d.1 o =
          y.1 (reshapeSel t s h.symm o) * d.1 (reshapeSel s t h (reshapeSel t s h.symm o))
        rw [reshapeSel_reshapeSel]).symm

/-- `triangle` is its own derivative and its own gradient. -/
noncomputable def triangleDerivative (b : Shape) (n : ℕ) (lower : Bool) :
    Derivative (.triangle b n lower) where
  defined _ _ := True
  jvp _ _ d := (maskMeaning (triangleKeep b n lower) d.1, ())
  jvpLaw _ _ _ hx _ := ⟨fun o => by
    show HasDerivAt (fun τ => maskMeaning _ _ o) (maskMeaning _ _ o) 0
    unfold maskMeaning; split
    · exact hx.1 o
    · exact hasDerivAt_const _ _, trivial⟩
  vjp _ _ y := (maskMeaning (triangleKeep b n lower) y.1, ())
  adjoint _ _ y d _ := by
    show (∑ o, y.1 o * maskMeaning _ d.1 o) + 0 = (∑ o, maskMeaning _ y.1 o * d.1 o) + 0
    congr 1
    refine Finset.sum_congr rfl fun o _ => ?_
    unfold maskMeaning; split <;> simp

/-! ## Concatenation -/

theorem sum_concat {a b : ℕ} {s : Shape} (F : Index ((a + b) :: s) → ℝ) :
    ∑ o, F o = ∑ o : Index (a :: s), F (Fin.castAdd b o.1, o.2) +
      ∑ o : Index (b :: s), F (Fin.natAdd a o.1, o.2) := by
  calc ∑ o, F o = ∑ p : Fin (a + b) × Index s, F p := rfl
    _ = ∑ x : Fin (a + b), ∑ y : Index s, F (x, y) := Fintype.sum_prod_type _
    _ = ∑ x : Fin a, ∑ y : Index s, F (Fin.castAdd b x, y) +
        ∑ x : Fin b, ∑ y : Index s, F (Fin.natAdd a x, y) :=
      Fin.sum_univ_add (fun x => ∑ y : Index s, F (x, y))
    _ = _ := by
      congr 1
      · exact (Fintype.sum_prod_type (fun p : Fin a × Index s => F (Fin.castAdd b p.1, p.2))).symm
      · exact (Fintype.sum_prod_type (fun p : Fin b × Index s => F (Fin.natAdd a p.1, p.2))).symm

/-- The derivative of `concat` concatenates the changes; its gradient slices the cotangent. -/
noncomputable def concatDerivative (a b : ℕ) (s : Shape) : Derivative (.concat a b s) where
  defined _ _ := True
  jvp _ _ d := (fun o => pick₂ d.1 d.2.1 (concatSel a b s o), ())
  jvpLaw _ _ _ hx _ := ⟨fun o => by
    show HasDerivAt (fun τ => pick₂ _ _ (concatSel a b s o)) (pick₂ _ _ (concatSel a b s o)) 0
    generalize concatSel a b s o = q
    cases q with
    | inl i => exact hx.1 i
    | inr j => exact hx.2.1 j, trivial⟩
  vjp _ _ y := (fun o => y.1 (sliceSel (a + b) a s (by omega) (offset0 fun _ : Fin 1 => 0) o),
    fun o => y.1 (sliceSel (a + b) b s (by omega) (offset0 fun _ : Fin 1 => a) o), ())
  adjoint _ _ y d _ := by
    show (∑ o, y.1 o * pick₂ d.1 d.2.1 (concatSel a b s o)) + 0 =
      (∑ o, y.1 (sliceSel (a + b) a s (by omega) (offset0 fun _ : Fin 1 => 0) o) * d.1 o) +
        ((∑ o, y.1 (sliceSel (a + b) b s (by omega) (offset0 fun _ : Fin 1 => a) o) * d.2.1 o) + 0)
    rw [add_zero, add_zero, sum_concat]
    congr 1
    · refine Finset.sum_congr rfl fun o _ => ?_
      obtain ⟨i, r⟩ := o
      have hs : sliceSel (a + b) a s (by omega) (offset0 fun _ : Fin 1 => 0) (i, r) =
          (Fin.castAdd b i, r) :=
        Prod.ext (Fin.ext (by simp [sliceSel, clampOffset, offset0])) rfl
      have hc : concatSel a b s (Fin.castAdd b i, r) = .inl (i, r) := by
        simp [concatSel]
      rw [hs, hc]; rfl
    · refine Finset.sum_congr rfl fun o _ => ?_
      obtain ⟨j, r⟩ := o
      have hs : sliceSel (a + b) b s (by omega) (offset0 fun _ : Fin 1 => a) (j, r) =
          (Fin.natAdd a j, r) :=
        Prod.ext (Fin.ext (by simp [sliceSel, clampOffset, offset0])) rfl
      have hc : concatSel a b s (Fin.natAdd a j, r) = .inr (j, r) := by
        simp [concatSel]
      rw [hs, hc]; rfl

/-! ## Slices -/

/-- The derivative of `slice` slices the change; its gradient writes the cotangent into zeros. -/
noncomputable def sliceDerivative (n w : ℕ) (s : Shape) (h : w ≤ n) :
    Derivative (.slice n w s h) where
  defined _ _ := True
  jvp ι _ d := (fun o => d.1 (sliceSel n w s h (offset0 ι) o), ())
  jvpLaw _ _ _ hx _ := ⟨fun o => hx.1 _, trivial⟩
  vjp ι _ y := (fun o => pick₂ (constantMeaning (n :: s) 0) y.1 (updateSliceSel n w s (offset0 ι) o), ())
  adjoint ι _ y d _ := by
    show (∑ o, y.1 o * d.1 (sliceSel n w s h (offset0 ι) o)) + 0 =
      (∑ o, pick₂ (constantMeaning (n :: s) 0) y.1 (updateSliceSel n w s (offset0 ι) o) * d.1 o) + 0
    rw [constantMeaning_zero, sum_block n w s h]

/-- The derivative of `updateSlice` updates the change; its gradient is the cotangent with the
block zeroed (for `x`) and the cotangent's block (for `y`). -/
noncomputable def updateSliceDerivative (n w : ℕ) (s : Shape) (h : w ≤ n) :
    Derivative (.updateSlice n w s h) where
  defined _ _ := True
  jvp ι _ d := (fun o => pick₂ d.1 d.2.1 (updateSliceSel n w s (offset0 ι) o), ())
  jvpLaw _ _ _ hx _ := ⟨fun o => by
    show HasDerivAt (fun τ => pick₂ _ _ (updateSliceSel n w s _ o))
      (pick₂ _ _ (updateSliceSel n w s _ o)) 0
    generalize updateSliceSel n w s _ o = q
    cases q with
    | inl i => exact hx.1 i
    | inr j => exact hx.2.1 j, trivial⟩
  vjp ι _ y := (fun o => pick₂ y.1 (constantMeaning (w :: s) 0) (updateSliceSel n w s (offset0 ι) o),
    fun o => y.1 (sliceSel n w s h (offset0 ι) o), ())
  adjoint ι _ y d _ := by
    show (∑ o, y.1 o * pick₂ d.1 d.2.1 (updateSliceSel n w s (offset0 ι) o)) + 0 =
      (∑ o, pick₂ y.1 (constantMeaning (w :: s) 0) (updateSliceSel n w s (offset0 ι) o) * d.1 o) +
        ((∑ o, y.1 (sliceSel n w s h (offset0 ι) o) * d.2.1 o) + 0)
    have hb : (∑ o, y.1 (sliceSel n w s h (offset0 ι) o) * d.2.1 o) =
        ∑ p, pick₂ (fun _ => (0 : ℝ)) d.2.1 (updateSliceSel n w s (offset0 ι) p) * y.1 p := by
      rw [sum_block n w s h]
      exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
    rw [add_zero, add_zero, constantMeaning_zero, hb, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun p _ => ?_
    rcases hq : updateSliceSel n w s (offset0 ι) p with q | o
    · obtain rfl := updateSliceSel_inl hq
      simp [pick₂]
    · simp [pick₂]; ring

end Axle
