import Axle.Derivative.Structural

/-! # Derivatives of triangular solves

`X = L⁻¹ B`, `L` the lower (or upper) triangle of the first argument. Where `L` is invertible,
`dX = L⁻¹ (dB - dL X)`; the gradient is `B̄ = L⁻ᵀ X̄` and `Ā = triangle(-B̄ Xᵀ)`.

The derivative of the inverse along a curve is proven by hand from the determinant: entries of
`M⁻¹ B` are polynomials in the entries divided by `det M`, so they are differentiable where
`det M ≠ 0`, and differentiating `M (M⁻¹ B) = B` gives the value. -/

namespace Axle

open Matrix

/-! ## The derivative of `M⁻¹ B` along a curve -/

theorem differentiableAt_finset_prod {ι : Type*} (s : Finset ι) (f : ι → ℝ → ℝ)
    (h : ∀ i, DifferentiableAt ℝ (f i) 0) : DifferentiableAt ℝ (fun τ => ∏ i ∈ s, f i τ) 0 := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih => simp only [Finset.prod_insert ha]; exact (h a).mul ih

theorem differentiableAt_det {n : ℕ} {M : ℝ → Matrix (Fin n) (Fin n) ℝ}
    (hM : ∀ i j, DifferentiableAt ℝ (fun τ => M τ i j) 0) :
    DifferentiableAt ℝ (fun τ => (M τ).det) 0 := by
  simp only [Matrix.det_apply, Units.smul_def, zsmul_eq_mul]
  exact DifferentiableAt.fun_sum fun σ _ => (differentiableAt_const _).mul
    (differentiableAt_finset_prod Finset.univ (fun i τ => M τ (σ i) i) fun i => hM _ _)

theorem differentiableAt_inv_mul {n k : ℕ} {M : ℝ → Matrix (Fin n) (Fin n) ℝ}
    {B : ℝ → Matrix (Fin n) (Fin k) ℝ} (hM : ∀ i j, DifferentiableAt ℝ (fun τ => M τ i j) 0)
    (hB : ∀ i j, DifferentiableAt ℝ (fun τ => B τ i j) 0) (h0 : (M 0).det ≠ 0) (i : Fin n)
    (j : Fin k) : DifferentiableAt ℝ (fun τ => ((M τ)⁻¹ * B τ) i j) 0 := by
  simp only [Matrix.mul_apply, Matrix.inv_def, Matrix.smul_apply, Ring.inverse_eq_inv',
    smul_eq_mul, Matrix.adjugate_apply]
  refine DifferentiableAt.fun_sum fun l _ =>
    (((differentiableAt_det hM).inv h0).mul (differentiableAt_det fun a b => ?_)).mul (hB _ _)
  by_cases ha : a = l <;> simp [Matrix.updateRow_apply, ha, hM]

/-- **The derivative of `M⁻¹ B`** along a curve, where `M` is invertible:
`M⁻¹ (B' - M' M⁻¹ B)`. -/
theorem hasDerivAt_inv_mul {n k : ℕ} {M : ℝ → Matrix (Fin n) (Fin n) ℝ}
    {M' : Matrix (Fin n) (Fin n) ℝ} {B : ℝ → Matrix (Fin n) (Fin k) ℝ}
    {B' : Matrix (Fin n) (Fin k) ℝ} (hM : ∀ i j, HasDerivAt (fun τ => M τ i j) (M' i j) 0)
    (hB : ∀ i j, HasDerivAt (fun τ => B τ i j) (B' i j) 0) (h0 : (M 0).det ≠ 0) (i : Fin n)
    (j : Fin k) :
    HasDerivAt (fun τ => ((M τ)⁻¹ * B τ) i j) (((M 0)⁻¹ * (B' - M' * ((M 0)⁻¹ * B 0))) i j) 0 := by
  set X : ℝ → Matrix (Fin n) (Fin k) ℝ := fun τ => (M τ)⁻¹ * B τ
  have hX : ∀ i j, HasDerivAt (fun τ => X τ i j) (deriv (fun τ => X τ i j) 0) 0 := fun i j =>
    (differentiableAt_inv_mul (fun a b => (hM a b).differentiableAt)
      (fun a b => (hB a b).differentiableAt) h0 i j).hasDerivAt
  set X' : Matrix (Fin n) (Fin k) ℝ := Matrix.of fun i j => deriv (fun τ => X τ i j) 0
  -- Near `0`, `M` stays invertible, so `M X = B` there.
  have hdet : ∀ᶠ τ in nhds (0 : ℝ), (M τ).det ≠ 0 :=
    (differentiableAt_det fun a b => (hM a b).differentiableAt).continuousAt.eventually_ne h0
  have hMX : ∀ a b, (fun τ => (M τ * X τ) a b) =ᶠ[nhds 0] fun τ => B τ a b := fun a b => by
    filter_upwards [hdet] with τ hτ
    show (M τ * ((M τ)⁻¹ * B τ)) a b = B τ a b
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr hτ), Matrix.one_mul]
  -- Differentiating `M X = B`: `M' X + M X' = B'`.
  have hprod : ∀ a b, HasDerivAt (fun τ => (M τ * X τ) a b) ((M' * X 0 + M 0 * X') a b) 0 :=
    fun a b => by
      simp only [Matrix.mul_apply, Matrix.add_apply, ← Finset.sum_add_distrib]
      exact HasDerivAt.fun_sum fun l _ => (hM a l).mul (hX l b)
  have key : M' * X 0 + M 0 * X' = B' := by
    ext a b
    exact ((hprod a b).congr_of_eventuallyEq (hMX a b).symm).unique (hB a b)
  have hX' : X' = (M 0)⁻¹ * (B' - M' * X 0) := by
    rw [← key, add_sub_cancel_left, ← Matrix.mul_assoc,
      Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr h0), Matrix.one_mul]
  have := hX i j
  rw [show deriv (fun τ => X τ i j) 0 = X' i j from rfl, hX'] at this
  exact this

/-! ## Triangles as matrices -/

theorem lowerPart_eq_mask {n : ℕ} (A : Value [n, n]) :
    lowerPart A.toMatrix = (maskMeaning (triangleKeep [] n true) A).toMatrix := by
  ext i j; simp [lowerPart, maskMeaning, triangleKeep, triKeep, Index.snd, Value.toMatrix]

theorem upperPart_eq_mask {n : ℕ} (A : Value [n, n]) :
    upperPart A.toMatrix = (maskMeaning (triangleKeep [] n false) A).toMatrix := by
  ext i j; simp [upperPart, maskMeaning, triangleKeep, triKeep, Index.snd, Value.toMatrix]

theorem upperPart_transpose {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) :
    upperPart Aᵀ = (lowerPart A)ᵀ := by
  ext i j; simp [upperPart, lowerPart]

theorem lowerPart_transpose {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) :
    lowerPart Aᵀ = (upperPart A)ᵀ := by
  ext i j; simp [upperPart, lowerPart]

/-- The Frobenius inner product of rank-2 values is the trace form of matrices. -/
theorem sum_index2 {m n : ℕ} (f : Index [m, n] → ℝ) :
    ∑ o, f o = ∑ i : Fin m, ∑ j : Fin n, f (i, j, ()) := by
  calc ∑ o, f o = ∑ p : Fin m × (Fin n × Unit), f p := rfl
    _ = ∑ i : Fin m, ∑ q : Fin n × Unit, f (i, q) := Fintype.sum_prod_type _
    _ = _ := Finset.sum_congr rfl fun i _ => by
      rw [Fintype.sum_prod_type]; simp; rfl

/-! ## Triangular solves -/

/-- The curve of a lower (or upper) triangle has the triangle of the derivatives as derivative. -/
theorem hasDerivAt_part {n : ℕ} (lower : Bool) {x : ℝ → Value [n, n]} {d : Value [n, n]}
    (hx : ∀ o, HasDerivAt (fun τ => x τ o) (d o) 0) (i j : Fin n) :
    HasDerivAt (fun τ => (maskMeaning (triangleKeep [] n lower) (x τ)).toMatrix i j)
      ((maskMeaning (triangleKeep [] n lower) d).toMatrix i j) 0 := by
  simp only [Value.toMatrix, Matrix.of_apply, maskMeaning]
  split
  · exact hx _
  · exact hasDerivAt_const _ _

/-- The meaning of a triangular solve, with the triangle as a mask. -/
noncomputable def triSolve (n k : ℕ) (lower : Bool) (A : Value [n, n]) (B : Value [n, k]) :
    Matrix (Fin n) (Fin k) ℝ :=
  ((maskMeaning (triangleKeep [] n lower) A).toMatrix)⁻¹ * B.toMatrix

theorem solveLowerMeaning_eq (n k : ℕ) (A : Value [n, n]) (B : Value [n, k]) :
    solveLowerMeaning n k A B = Value.ofMatrix (triSolve n k true A B) := by
  simp [solveLowerMeaning, triSolve, lowerPart_eq_mask]

theorem solveUpperMeaning_eq (n k : ℕ) (A : Value [n, n]) (B : Value [n, k]) :
    solveUpperMeaning n k A B = Value.ofMatrix (triSolve n k false A B) := by
  simp [solveUpperMeaning, triSolve, upperPart_eq_mask]

/-- The transposed triangle, as the other triangle of the transpose. -/
theorem mask_swap {n : ℕ} (lower : Bool) (A : Value [n, n]) :
    (maskMeaning (triangleKeep [] n !lower) (fun o => A (swapSel [] [n] [n] o))).toMatrix =
      ((maskMeaning (triangleKeep [] n lower) A).toMatrix)ᵀ := by
  ext i j
  cases lower <;> rfl

/-! ## The gradient, as matrix algebra -/

/-- The Frobenius inner product `Σᵢⱼ Pᵢⱼ Qᵢⱼ`. -/
def frob {m n : ℕ} (P Q : Matrix (Fin m) (Fin n) ℝ) : ℝ := ∑ i, ∑ j, P i j * Q i j

theorem dot_eq_frob {m n : ℕ} (f g : Value [m, n]) :
    (∑ o, f o * g o) = frob f.toMatrix g.toMatrix := by
  rw [sum_index2]; rfl

theorem frob_eq_trace {m n : ℕ} (P Q : Matrix (Fin m) (Fin n) ℝ) :
    frob P Q = Matrix.trace (Pᵀ * Q) := by
  simp only [frob, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_comm

theorem frob_mul_left {m n k : ℕ} (C : Matrix (Fin m) (Fin k) ℝ) (P : Matrix (Fin m) (Fin n) ℝ)
    (Q : Matrix (Fin n) (Fin k) ℝ) : frob C (P * Q) = frob (Pᵀ * C) Q := by
  rw [frob_eq_trace, frob_eq_trace, Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.mul_assoc]

theorem frob_mul_right {m n k : ℕ} (C : Matrix (Fin m) (Fin k) ℝ) (P : Matrix (Fin m) (Fin n) ℝ)
    (Q : Matrix (Fin n) (Fin k) ℝ) : frob C (P * Q) = frob (C * Qᵀ) P := by
  rw [frob_eq_trace, frob_eq_trace, Matrix.transpose_mul, Matrix.transpose_transpose,
    ← Matrix.mul_assoc, Matrix.trace_mul_cycle, Matrix.mul_assoc]

theorem frob_sub {m n : ℕ} (C P Q : Matrix (Fin m) (Fin n) ℝ) :
    frob C (P - Q) = frob C P - frob C Q := by
  simp only [frob, Matrix.sub_apply, mul_sub, Finset.sum_sub_distrib]

theorem frob_neg {m n : ℕ} (C P : Matrix (Fin m) (Fin n) ℝ) : frob (-C) P = -frob C P := by
  simp only [frob, Matrix.neg_apply, neg_mul, Finset.sum_neg_distrib]

/-- The triangle of a matrix. -/
def triM {n : ℕ} (lower : Bool) (N : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => if triangleKeep [] n lower (i, j, ()) then N i j else 0

theorem frob_triM {n : ℕ} (lower : Bool) (C D : Matrix (Fin n) (Fin n) ℝ) :
    frob (triM lower C) D = frob C (triM lower D) := by
  simp only [frob, triM, Matrix.of_apply]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by split <;> simp

theorem triM_neg {n : ℕ} (lower : Bool) (C : Matrix (Fin n) (Fin n) ℝ) :
    triM lower (-C) = -triM lower C := by
  ext i j; simp only [triM, Matrix.of_apply, Matrix.neg_apply]; split <;> simp

/-- **The adjoint law of a triangular solve**, as matrix algebra: for `X = M⁻¹ B`,
`⟨C, M⁻¹ (dB - tri(dA) X)⟩ = ⟨tri(-(M⁻ᵀ C) Xᵀ), dA⟩ + ⟨M⁻ᵀ C, dB⟩`. -/
theorem triSolve_adjoint {n k : ℕ} (lower : Bool) (M : Matrix (Fin n) (Fin n) ℝ)
    (B C dB : Matrix (Fin n) (Fin k) ℝ) (dA : Matrix (Fin n) (Fin n) ℝ) :
    frob C (M⁻¹ * (dB - triM lower dA * (M⁻¹ * B))) =
      frob (triM lower (-((M⁻¹ᵀ * C) * (M⁻¹ * B)ᵀ))) dA + frob (M⁻¹ᵀ * C) dB := by
  rw [frob_mul_left, frob_sub, frob_mul_right, triM_neg, frob_neg, frob_triM]
  ring

/-! ## The values as matrices -/

theorem contract_toMatrix {m k n : ℕ} (P : Value [m, k]) (Q : Value [k, n]) :
    (contractMeaning [] [m] [k] [n] P Q).toMatrix = P.toMatrix * Q.toMatrix := by
  ext i j
  show ∑ l : Index [k], P (i, l) * Q (Index.append [n] (Index.append [k] (show Index [] from ()) l) (j, ())) = _
  rw [show (∑ l : Index [k], P (i, l) *
      Q (Index.append [n] (Index.append [k] (show Index [] from ()) l) (j, ()))) =
      ∑ l : Fin k, P (i, l, ()) * Q (l, j, ()) from
    Fintype.sum_equiv (Equiv.prodPUnit (Fin k)) _ _ fun _ => rfl]
  rfl

theorem mask_toMatrix {n : ℕ} (lower : Bool) (V : Value [n, n]) :
    (maskMeaning (triangleKeep [] n lower) V).toMatrix = triM lower V.toMatrix := rfl

/-- What `solveLower` (`lower`) or `solveUpper` means. -/
noncomputable def solveMeaning (n k : ℕ) : Bool → Value [n, n] → Value [n, k] → Value [n, k]
  | true => solveLowerMeaning n k
  | false => solveUpperMeaning n k

theorem solveMeaning_toMatrix (n k : ℕ) (lower : Bool) (A : Value [n, n]) (B : Value [n, k]) :
    (solveMeaning n k lower A B).toMatrix = (triM lower A.toMatrix)⁻¹ * B.toMatrix := by
  cases lower
  · simp [solveMeaning, solveUpperMeaning_eq, triSolve, mask_toMatrix]
  · simp [solveMeaning, solveLowerMeaning_eq, triSolve, mask_toMatrix]

theorem triM_swap {n : ℕ} (lower : Bool) (A : Value [n, n]) :
    triM (!lower) (Value.toMatrix (m := n) (n := n) fun o => A (swapSel [] [n] [n] o)) =
      (triM lower A.toMatrix)ᵀ := by
  exact mask_swap lower A

/-! ## The derivative -/

/-- The derivative of a triangular solve: `M⁻¹ (dB - tri(dA) M⁻¹ B)`. -/
noncomputable def solveJvp (n k : ℕ) (lower : Bool) (A dA : Value [n, n]) (B dB : Value [n, k]) :
    Value [n, k] :=
  Value.ofMatrix ((triM lower A.toMatrix)⁻¹ *
    (dB.toMatrix - triM lower dA.toMatrix * ((triM lower A.toMatrix)⁻¹ * B.toMatrix)))

/-- The gradient of a triangular solve, as its gradient program computes it: `B̄` by the solve
with the transpose, `Ā` the triangle of `-B̄ Xᵀ`. -/
noncomputable def solveVjp (n k : ℕ) (lower : Bool) (A : Value [n, n]) (B C : Value [n, k]) :
    Values [[n, n], [n, k]] :=
  let aT : Value [n, n] := fun o => A (swapSel [] [n] [n] o)
  let bbar := solveMeaning n k (!lower) aT C
  let X := solveMeaning n k lower A B
  let XT : Value [k, n] := fun o => X (swapSel [] [n] [k] o)
  let P := contractMeaning [] [n] [k] [n] bbar XT
  (maskMeaning (triangleKeep [] n lower) (fun i => -P i), bbar, ())

theorem solve_jvpLaw (n k : ℕ) (lower : Bool) (x : ℝ → Values [[n, n], [n, k]])
    (dx : Values [[n, n], [n, k]]) (hx : Values.HasDeriv _ x dx)
    (h0 : (triM lower (x 0).1.toMatrix).det ≠ 0) :
    Values.HasDeriv [[n, k]] (fun τ => (solveMeaning n k lower (x τ).1 (x τ).2.1, ()))
      (solveJvp n k lower (x 0).1 dx.1 (x 0).2.1 dx.2.1, ()) := by
  refine ⟨fun o => ?_, trivial⟩
  have h := hasDerivAt_inv_mul (M := fun τ => triM lower (x τ).1.toMatrix)
    (B := fun τ => (x τ).2.1.toMatrix) (fun i j => hasDerivAt_part lower hx.1 i j)
    (fun i j => hx.2.1 (i, j, ())) h0 o.1 o.2.1
  have e : ∀ τ, solveMeaning n k lower (x τ).1 (x τ).2.1 o =
      ((triM lower (x τ).1.toMatrix)⁻¹ * (x τ).2.1.toMatrix) o.1 o.2.1 := fun τ => by
    rw [← solveMeaning_toMatrix]; rfl
  simp only [e]
  exact h

theorem solve_adjoint (n k : ℕ) (lower : Bool) (A dA : Value [n, n]) (B C dB : Value [n, k]) :
    Values.dot [[n, k]] (C, ()) (solveJvp n k lower A dA B dB, ()) =
      Values.dot [[n, n], [n, k]] (solveVjp n k lower A B C) (dA, dB, ()) := by
  simp only [Values.dot, add_zero, solveVjp]
  rw [dot_eq_frob, dot_eq_frob, dot_eq_frob]
  simp only [solveJvp, Value.toMatrix_ofMatrix, mask_toMatrix]
  have hbar : (solveMeaning n k (!lower) (fun o => A (swapSel [] [n] [n] o)) C).toMatrix =
      (triM lower A.toMatrix)⁻¹ᵀ * C.toMatrix := by
    rw [solveMeaning_toMatrix, triM_swap, Matrix.transpose_nonsing_inv]
  have hX := solveMeaning_toMatrix n k lower A B
  have hc := contract_toMatrix (solveMeaning n k (!lower) (fun o => A (swapSel [] [n] [n] o)) C)
    (fun o => solveMeaning n k lower A B (swapSel [] [n] [k] o))
  rw [show (Value.toMatrix (m := k) (n := n) fun o => solveMeaning n k lower A B (swapSel [] [n] [k] o)) =
    (solveMeaning n k lower A B).toMatrixᵀ from rfl, hbar, hX] at hc
  have hP : (Value.toMatrix (m := n) (n := n) fun i => -contractMeaning [] [n] [k] [n]
      (solveMeaning n k (!lower) (fun o => A (swapSel [] [n] [n] o)) C)
      (fun o => solveMeaning n k lower A B (swapSel [] [n] [k] o)) i) =
      -(((triM lower A.toMatrix)⁻¹ᵀ * C.toMatrix) * ((triM lower A.toMatrix)⁻¹ * B.toMatrix)ᵀ) := by
    rw [← hc]; rfl
  rw [← hbar] at hP
  have := triSolve_adjoint lower (triM lower A.toMatrix) B.toMatrix C.toMatrix dB.toMatrix dA.toMatrix
  rw [← hbar] at this
  convert this using 4
  exact hP
/-- The derivative of `solveLower`, where the lower triangle is invertible. -/
noncomputable def solveLowerDerivative (n k : ℕ) : Derivative (.solveLower [] n k) where
  defined _ x := (triM true x.1.toMatrix).det ≠ 0
  jvp _ x d := (solveJvp n k true x.1 d.1 x.2.1 d.2.1, ())
  jvpLaw _ x d hx h := solve_jvpLaw n k true x d hx h
  vjp _ x y := solveVjp n k true x.1 x.2.1 y.1
  adjoint _ x y d _ := solve_adjoint n k true x.1 d.1 x.2.1 y.1 d.2.1

/-- The derivative of `solveUpper`, where the upper triangle is invertible. -/
noncomputable def solveUpperDerivative (n k : ℕ) : Derivative (.solveUpper [] n k) where
  defined _ x := (triM false x.1.toMatrix).det ≠ 0
  jvp _ x d := (solveJvp n k false x.1 d.1 x.2.1 d.2.1, ())
  jvpLaw _ x d hx h := solve_jvpLaw n k false x d hx h
  vjp _ x y := solveVjp n k false x.1 x.2.1 y.1
  adjoint _ x y d _ := solve_adjoint n k false x.1 d.1 x.2.1 y.1 d.2.1

end Axle
