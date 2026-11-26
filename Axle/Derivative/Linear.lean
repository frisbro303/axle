import Axle.Derivative.Elementwise

/-! # Derivatives of contraction, summation, and the operations that move entries

All of these are linear (contraction in each argument), so their derivative is the operation
itself on the changes, and their gradient rule is the transposed operation. -/

namespace Axle

/-! ## Sums over split positions -/

theorem Index.sum_append3 {b m n : Shape} (F : Index (b ++ m ++ n) → ℝ) :
    ∑ o, F o = ∑ bi : Index b, ∑ i : Index m, ∑ j : Index n, F (Index.append n (Index.append m bi i) j) := by
  rw [Index.sum_append]
  exact Index.sum_append (fun p => ∑ j : Index n, F (Index.append n p j))

@[simp] theorem Index.split3_append {b m n : Shape} (bi : Index b) (i : Index m) (j : Index n) :
    Index.split3 (Index.append n (Index.append m bi i) j) = (bi, i, j) := by
  simp [Index.split3]

@[simp] theorem swapSel_append {a x y : Shape} (ai : Index a) (yi : Index y) (xi : Index x) :
    swapSel a x y (Index.append x (Index.append y ai yi) xi) = Index.append y (Index.append x ai xi) yi := by
  simp [swapSel]

/-! ## Contraction -/

/-- The derivative of a contraction: `dx · y + x · dy`. -/
noncomputable def contractDerivative (b m k n : Shape) : Derivative (.contract b m k n) where
  defined _ _ := True
  jvp _ x d := (fun o => contractMeaning b m k n d.1 x.2.1 o + contractMeaning b m k n x.1 d.2.1 o, ())
  jvpLaw _ _ _ hx _ := ⟨fun o => by
    simp only [contractMeaning, ← Finset.sum_add_distrib]
    exact HasDerivAt.fun_sum fun l _ => (hx.1 _).mul (hx.2.1 _), trivial⟩
  vjp _ x y := (contractMeaning b m n k y.1 (fun q => x.2.1 (swapSel b k n q)),
    contractMeaning b k m n (fun q => x.1 (swapSel b m k q)) y.1, ())
  adjoint _ x y d _ := by
    show (∑ o, y.1 o * (contractMeaning b m k n d.1 x.2.1 o + contractMeaning b m k n x.1 d.2.1 o)) + 0 =
      (∑ o, contractMeaning b m n k y.1 (fun q => x.2.1 (swapSel b k n q)) o * d.1 o) +
        ((∑ o, contractMeaning b k m n (fun q => x.1 (swapSel b m k q)) y.1 o * d.2.1 o) + 0)
    simp only [add_zero, Index.sum_append3, contractMeaning, Index.split3_append, contractLeft,
      contractRight, swapSel_append, mul_add, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    congr 1
    · refine Finset.sum_congr rfl fun bi _ => Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun j _ => by ring
    · refine Finset.sum_congr rfl fun bi _ => ?_
      have key : ∀ (T : Index m → Index k → Index n → ℝ),
          ∑ i, ∑ j, ∑ l, T i l j = ∑ l, ∑ j, ∑ i, T i l j := by
        intro T
        calc ∑ i, ∑ j, ∑ l, T i l j = ∑ i, ∑ l, ∑ j, T i l j :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = ∑ l, ∑ i, ∑ j, T i l j := Finset.sum_comm
          _ = ∑ l, ∑ j, ∑ i, T i l j := Finset.sum_congr rfl fun l _ => Finset.sum_comm
      rw [key fun i l j => y.1 (Index.append n (Index.append m bi i) j) *
        (x.1 (Index.append k (Index.append m bi i) l) * d.2.1 (Index.append n (Index.append k bi l) j))]
      exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun j _ =>
        Finset.sum_congr rfl fun i _ => by ring

/-! ## Summation -/

theorem broadcastSel_append {p s : Shape} (q : Index p) (i : Index s) :
    broadcastSel p s (Index.append s q i) = i := by simp [broadcastSel]

/-- The derivative of a sum is the sum of the changes; its gradient copies the cotangent. -/
noncomputable def sumDerivative (s t : Shape) : Derivative (.sum s t) where
  defined _ _ := True
  jvp _ _ d := (sumMeaning s t d.1, ())
  jvpLaw _ _ _ hx _ := ⟨fun i => HasDerivAt.fun_sum fun j _ => hx.1 _, trivial⟩
  vjp _ _ y := (fun o => y.1 (broadcastSel t s (swapSel [] t s o)), ())
  adjoint _ _ y d _ := by
    show (∑ i, y.1 i * sumMeaning s t d.1 i) + 0 =
      (∑ o : Index (s ++ t), y.1 (broadcastSel t s (swapSel [] t s o)) * d.1 o) + 0
    rw [show (∑ o : Index (s ++ t), y.1 (broadcastSel t s (swapSel [] t s o)) * d.1 o) =
        ∑ i : Index s, ∑ j : Index t, y.1 i * d.1 (Index.append t i j) from ?_]
    · simp [sumMeaning, Finset.mul_sum]
    · rw [Index.sum_append]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      congr 2
      have := swapSel_append (a := []) (x := t) (y := s) () i j
      simp only [Index.append] at this
      rw [show swapSel [] t s (Index.append t i j) = Index.append s j i from this,
        broadcastSel_append]

/-! ## Moving entries -/

/-- The derivative of `swap` swaps the change; its gradient swaps back. -/
noncomputable def swapDerivative (a x y : Shape) : Derivative (.swap a x y) where
  defined _ _ := True
  jvp _ _ d := (fun o => d.1 (swapSel a x y o), ())
  jvpLaw _ _ _ hx _ := ⟨fun o => hx.1 _, trivial⟩
  vjp _ _ y' := (fun o => y'.1 (swapSel a y x o), ())
  adjoint _ _ y' d _ := by
    show (∑ o, y'.1 o * d.1 (swapSel a x y o)) + 0 = (∑ o, y'.1 (swapSel a y x o) * d.1 o) + 0
    simp only [add_zero, Index.sum_append3, swapSel_append]
    refine Finset.sum_congr rfl fun ai _ => ?_
    rw [Finset.sum_comm]

/-- The derivative of `broadcast` broadcasts the change; its gradient sums over the copies. -/
noncomputable def broadcastDerivative (p s : Shape) : Derivative (.broadcast p s) where
  defined _ _ := True
  jvp _ _ d := (fun o => d.1 (broadcastSel p s o), ())
  jvpLaw _ _ _ hx _ := ⟨fun o => hx.1 _, trivial⟩
  vjp _ _ y := (sumMeaning s p (fun o => y.1 (swapSel [] p s o)), ())
  adjoint _ _ y d _ := by
    show (∑ o, y.1 o * d.1 (broadcastSel p s o)) + 0 =
      (∑ i, sumMeaning s p (fun o => y.1 (swapSel [] p s o)) i * d.1 i) + 0
    simp only [add_zero, sumMeaning, Finset.sum_mul]
    rw [Index.sum_append, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun q _ => ?_
    have := swapSel_append (a := []) (x := p) (y := s) () i q
    simp only [Index.append] at this
    rw [show swapSel [] p s (Index.append p i q) = Index.append s q i from this, broadcastSel_append]

end Axle
