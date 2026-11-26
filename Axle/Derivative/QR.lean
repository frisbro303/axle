import Axle.Derivative.Cholesky

/-! # The derivative of the QR factorization

For `A` of full column rank, the QR factorization with a nonnegative diagonal is
`R = Lᵀ`, `Q = A L⁻ᵀ` with `L` the Cholesky factor of `AᵀA`. So it is differentiable there, by the
Cholesky and inverse derivatives: `dR = Φ(X)ᵀ R` with `X = R⁻ᵀ (dAᵀA + AᵀdA) R⁻¹`, and
`dQ = (dA - Q dR) R⁻¹`. Its gradient is the usual one, computed from `Q` and `R` themselves (no
`AᵀA` is formed): `Ā = (Q̄ + Q K) R⁻ᵀ`, `K = Φ(M) + Φ(M)ᵀ`, `M = R R̄ᵀ - Q̄ᵀ Q`. -/

namespace Axle

open Matrix

variable {m n : ℕ}

/-! ## The Cholesky factor along a curve -/

/-- **The computed Cholesky factor along a curve of symmetric matrices** with positive pivots at
`0`: it is a factor near `0`, and differentiable with derivative `cholJvp`. -/
theorem hasDerivAt_cholL {S : ℝ → Matrix (Fin n) (Fin n) ℝ} {S' : Matrix (Fin n) (Fin n) ℝ}
    (hsym : ∀ τ i j, S τ i j = S τ j i) (hS : ∀ i j, HasDerivAt (fun τ => S τ i j) (S' i j) 0)
    (hp0 : ∀ j, 0 < pivot (S 0) j) :
    (∀ᶠ τ in nhds (0 : ℝ), IsCholesky (S τ) (cholL (S τ))) ∧
      ∀ i j, HasDerivAt (fun τ => cholL (S τ) i j) (cholJvp (cholL (S 0)) S' i j) 0 := by
  have hSd : ∀ i j, DifferentiableAt ℝ (fun τ => S τ i j) 0 := fun i j => (hS i j).differentiableAt
  have hev : ∀ᶠ τ in nhds (0 : ℝ), ∀ j, 0 < pivot (S τ) j :=
    Filter.eventually_all.mpr fun j =>
      (differentiableAt_pivot hSd hp0 j).continuousAt.eventually (lt_mem_nhds (hp0 j))
  have hchol : ∀ᶠ τ in nhds (0 : ℝ), IsCholesky (S τ) (cholL (S τ)) :=
    hev.mono fun τ hτ => isCholesky_cholL (hsym τ) hτ
  refine ⟨hchol, ?_⟩
  have hL := differentiableAt_cholL hSd hp0
  set L' : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => deriv (fun τ => cholL (S τ) i j) 0
  have hLd : ∀ i j, HasDerivAt (fun τ => cholL (S τ) i j) (L' i j) 0 := fun i j =>
    (hL j i).hasDerivAt
  have hL'low : IsLower L' := fun i j hij => by
    have : (fun τ => cholL (S τ) i j) = fun _ => 0 := funext fun τ => cholL_upper _ hij
    show deriv (fun τ => cholL (S τ) i j) 0 = 0
    rw [this, deriv_const]
  have hc0 : IsCholesky (S 0) (cholL (S 0)) := isCholesky_cholL (hsym 0) hp0
  have hkey : L' * (cholL (S 0))ᵀ + cholL (S 0) * L'ᵀ = S' := by
    ext i j
    have hprod : HasDerivAt (fun τ => (cholL (S τ) * (cholL (S τ))ᵀ) i j)
        ((L' * (cholL (S 0))ᵀ + cholL (S 0) * L'ᵀ) i j) 0 := by
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.add_apply,
        ← Finset.sum_add_distrib]
      exact HasDerivAt.fun_sum fun k _ => (hLd i k).mul (hLd j k)
    have hev' : (fun τ => (cholL (S τ) * (cholL (S τ))ᵀ) i j) =ᶠ[nhds 0] fun τ => S τ i j :=
      hchol.mono fun τ hτ => by beta_reduce; rw [hτ.2.2]
    exact (hprod.congr_of_eventuallyEq hev'.symm).unique (hS i j)
  have hlow0 : IsLower (cholL (S 0)) := fun i j hij => cholL_upper _ hij
  have hdet : IsUnit (cholL (S 0)).det := by
    rw [Matrix.det_of_lowerTriangular _ hlow0.blockTriangular, isUnit_iff_ne_zero]
    exact (Finset.prod_pos fun i _ => hc0.2.1 i).ne'
  have hsol := phi_solve hlow0 hdet hL'low hkey
  intro i j
  rw [cholJvp, ← hsol]
  exact hLd i j

/-! ## QR from Cholesky -/

theorem IsCholesky.isUnit_det {S L : Matrix (Fin n) (Fin n) ℝ} (h : IsCholesky S L) :
    IsUnit L.det := by
  rw [Matrix.det_of_lowerTriangular _ (IsLower.blockTriangular fun i j hij => h.upper_zero hij),
    isUnit_iff_ne_zero]
  exact (Finset.prod_pos fun i _ => h.2.1 i).ne'

/-- A Cholesky factor `L` of `AᵀA` gives the QR factorization `Q = A L⁻ᵀ`, `R = Lᵀ`. -/
theorem isQRNonneg_of_chol {A : Matrix (Fin m) (Fin n) ℝ} {L : Matrix (Fin n) (Fin n) ℝ}
    (h : IsCholesky (Aᵀ * A) L) : IsQRNonneg A (A * L⁻¹ᵀ) Lᵀ := by
  have hd := h.isUnit_det
  refine ⟨?_, ?_, fun i => (h.2.1 i).le, ?_⟩
  · rw [Matrix.transpose_mul, Matrix.transpose_transpose,
      show L⁻¹ * Aᵀ * (A * L⁻¹ᵀ) = L⁻¹ * (Aᵀ * A) * L⁻¹ᵀ by simp only [Matrix.mul_assoc],
      ← h.2.2, ← Matrix.mul_assoc L⁻¹, Matrix.nonsing_inv_mul _ hd, Matrix.one_mul,
      ← Matrix.transpose_mul, Matrix.nonsing_inv_mul _ hd, Matrix.transpose_one]
  · rw [upperPart_transpose, h.1]
  · rw [Matrix.mul_assoc, ← Matrix.transpose_mul, Matrix.mul_nonsing_inv _ hd,
      Matrix.transpose_one, Matrix.mul_one]

/-- For full-rank `A`, every QR factorization with a nonnegative diagonal comes from the Cholesky
factor of `AᵀA`: `Rᵀ` is that factor. -/
theorem IsQRNonneg.chol {A : Matrix (Fin m) (Fin n) ℝ} {Q : Matrix (Fin m) (Fin n) ℝ}
    {R : Matrix (Fin n) (Fin n) ℝ} (h : IsQRNonneg A Q R) (hd : (Aᵀ * A).det ≠ 0) :
    IsCholesky (Aᵀ * A) Rᵀ := by
  have hRA : Aᵀ * A = Rᵀ * R := by
    rw [h.2.2.2, Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Qᵀ, h.1,
      Matrix.one_mul]
  have hup : R.BlockTriangular id := fun i j hij => by
    have hij : j < i := hij
    have := congrFun (congrFun h.2.1 i) j
    simp only [upperPart, Matrix.of_apply, not_le.mpr hij, if_false] at this
    exact this.symm
  have hdR : R.det ≠ 0 := by
    intro h0; apply hd; rw [hRA, Matrix.det_mul, Matrix.det_transpose, h0, mul_zero]
  rw [Matrix.det_of_upperTriangular hup] at hdR
  refine ⟨?_, fun i => lt_of_le_of_ne (h.2.2.1 i) (Finset.prod_ne_zero_iff.mp hdR i
    (Finset.mem_univ _)).symm, by rw [Matrix.transpose_transpose, hRA]⟩
  rw [lowerPart_transpose, h.2.1]

theorem IsCholesky.det_ne_zero {S L : Matrix (Fin n) (Fin n) ℝ} (h : IsCholesky S L) :
    S.det ≠ 0 := by
  rw [← h.2.2, Matrix.det_mul, Matrix.det_transpose]
  exact mul_ne_zero (isUnit_iff_ne_zero.mp h.isUnit_det) (isUnit_iff_ne_zero.mp h.isUnit_det)

/-- **What `qr` means at a full-rank `A`**: `Q = A L⁻ᵀ`, `R = Lᵀ`, `L` the Cholesky factor of
`AᵀA`. -/
theorem qrMeaning_eq (A : Value [m, n])
    (h : ∃ L, IsCholesky (A.toMatrixᵀ * A.toMatrix) L) :
    (qrMeaning m n A).1.toMatrix = A.toMatrix * (cholL (A.toMatrixᵀ * A.toMatrix))⁻¹ᵀ ∧
      (qrMeaning m n A).2.toMatrix = (cholL (A.toMatrixᵀ * A.toMatrix))ᵀ := by
  obtain ⟨L, hL⟩ := h
  have hd := hL.det_ne_zero
  have hex : ∃ p : Matrix (Fin m) (Fin n) ℝ × Matrix (Fin n) (Fin n) ℝ,
      IsQRNonneg A.toMatrix p.1 p.2 := ⟨(_, _), isQRNonneg_of_chol hL⟩
  rw [qrMeaning, dif_pos hex]
  simp only [Value.toMatrix_ofMatrix]
  have hp := hex.choose_spec
  have hc := hp.chol hd
  have hR : hex.choose.2 = (cholL (A.toMatrixᵀ * A.toMatrix))ᵀ := by
    rw [← hc.unique, Matrix.transpose_transpose]
  have hdR : IsUnit hex.choose.2.det := by
    have := hc.isUnit_det; rwa [Matrix.det_transpose] at this
  refine ⟨?_, hR⟩
  calc hex.choose.1 = hex.choose.1 * hex.choose.2 * hex.choose.2⁻¹ := by
        rw [Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hdR, Matrix.mul_one]
    _ = A.toMatrix * hex.choose.2⁻¹ := by rw [← hp.2.2.2]
    _ = _ := by rw [hR, Matrix.transpose_nonsing_inv]

/-- The derivative of the QR factorization: `dR = (cholJvp Rᵀ dS)ᵀ` with `dS = dAᵀA + AᵀdA`,
`dQ = (dA - Q dR) R⁻¹`. -/
noncomputable def qrJvp (A dA : Value [m, n]) : Values [[m, n], [n, n]] :=
  let Q := (qrMeaning m n A).1.toMatrix
  let R := (qrMeaning m n A).2.toMatrix
  let dR := (cholJvp Rᵀ (dA.toMatrixᵀ * A.toMatrix + A.toMatrixᵀ * dA.toMatrix))ᵀ
  (Value.ofMatrix ((dA.toMatrix - Q * dR) * R⁻¹), Value.ofMatrix dR, ())

/-- **QR is differentiable** where `A` has full column rank. -/
theorem qr_jvpLaw (x : ℝ → Values [[m, n]]) (dx : Values [[m, n]]) (hx : Values.HasDeriv _ x dx)
    (hdef : ∃ L, IsCholesky ((x 0).1.toMatrixᵀ * (x 0).1.toMatrix) L) :
    Values.HasDeriv [[m, n], [n, n]]
      (fun τ => ((qrMeaning m n (x τ).1).1, (qrMeaning m n (x τ).1).2, ()))
      (qrJvp (x 0).1 dx.1) := by
  set A : ℝ → Matrix (Fin m) (Fin n) ℝ := fun τ => (x τ).1.toMatrix
  set dA := dx.1.toMatrix
  set S : ℝ → Matrix (Fin n) (Fin n) ℝ := fun τ => (A τ)ᵀ * A τ
  set S' := dAᵀ * A 0 + (A 0)ᵀ * dA
  have hA : ∀ i j, HasDerivAt (fun τ => A τ i j) (dA i j) 0 := fun i j => hx.1 (i, j, ())
  have hS : ∀ i j, HasDerivAt (fun τ => S τ i j) (S' i j) 0 := fun i j => by
    simp only [S, S', Matrix.mul_apply, Matrix.transpose_apply, Matrix.add_apply,
      ← Finset.sum_add_distrib]
    exact HasDerivAt.fun_sum fun k _ => (hA k i).mul (hA k j)
  have hsym : ∀ τ i j, S τ i j = S τ j i := fun τ i j => by
    simp only [S, Matrix.mul_apply, Matrix.transpose_apply, mul_comm]
  obtain ⟨L₀, hL₀⟩ := hdef
  have hp0 : ∀ j, 0 < pivot (S 0) j := fun j => by
    rw [(hL₀.eq_cholL j).2]; exact pow_pos (hL₀.2.1 j) 2
  obtain ⟨hchol, hLd⟩ := hasDerivAt_cholL hsym hS hp0
  have hmean : ∀ᶠ τ in nhds (0 : ℝ),
      (qrMeaning m n (x τ).1).1.toMatrix = A τ * (cholL (S τ))⁻¹ᵀ ∧
        (qrMeaning m n (x τ).1).2.toMatrix = (cholL (S τ))ᵀ :=
    hchol.mono fun τ hτ => qrMeaning_eq _ ⟨_, hτ⟩
  have h0 := hmean.self_of_nhds
  set L0 := cholL (S 0)
  set L' := cholJvp L0 S'
  have hdet : L0.det ≠ 0 := isUnit_iff_ne_zero.mp hchol.self_of_nhds.isUnit_det
  have hinv : ∀ i j, HasDerivAt (fun τ => (cholL (S τ))⁻¹ i j) ((-(L0⁻¹ * L' * L0⁻¹)) i j) 0 := by
    intro i j
    have := hasDerivAt_inv_mul (M := fun τ => cholL (S τ)) (B := fun _ => (1 : Matrix (Fin n) (Fin n) ℝ))
      (B' := 0) hLd (fun _ _ => hasDerivAt_const _ _) hdet i j
    simpa [Matrix.mul_one, Matrix.mul_assoc] using this
  have hQd : ∀ i j, HasDerivAt (fun τ => (A τ * (cholL (S τ))⁻¹ᵀ) i j)
      ((dA * L0⁻¹ᵀ + A 0 * (-(L0⁻¹ * L' * L0⁻¹))ᵀ) i j) 0 := fun i j => by
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.add_apply, ← Finset.sum_add_distrib]
    exact HasDerivAt.fun_sum fun k _ => (hA i k).mul (hinv j k)
  have hRT : ((qrMeaning m n (x 0).1).2.toMatrix)ᵀ = L0 := by rw [h0.2, Matrix.transpose_transpose]
  refine ⟨fun o => ?_, fun o => ?_, trivial⟩
  · have hval : (qrJvp (x 0).1 dx.1).1 o =
        (dA * L0⁻¹ᵀ + A 0 * (-(L0⁻¹ * L' * L0⁻¹))ᵀ) o.1 o.2.1 := by
      show (((dA - (qrMeaning m n (x 0).1).1.toMatrix *
        (cholJvp ((qrMeaning m n (x 0).1).2.toMatrix)ᵀ S')ᵀ) *
          ((qrMeaning m n (x 0).1).2.toMatrix)⁻¹) o.1 o.2.1 = _)
      rw [hRT, h0.1, h0.2]
      simp only [Matrix.transpose_nonsing_inv, Matrix.sub_mul, Matrix.transpose_neg,
        Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_neg, Matrix.mul_assoc,
        sub_eq_add_neg, Matrix.add_mul, Matrix.neg_mul]
      rfl
    refine ((hQd o.1 o.2.1).congr_of_eventuallyEq (hmean.mono fun τ hτ => ?_)).congr_deriv hval.symm
    show (qrMeaning m n (x τ).1).1 o = (A τ * (cholL (S τ))⁻¹ᵀ) o.1 o.2.1
    rw [← hτ.1]; rfl
  · have hval : (qrJvp (x 0).1 dx.1).2.1 o = L'ᵀ o.1 o.2.1 := by
      show (cholJvp ((qrMeaning m n (x 0).1).2.toMatrix)ᵀ S')ᵀ o.1 o.2.1 = _
      rw [hRT]
    refine ((hLd o.2.1 o.1).congr_of_eventuallyEq (hmean.mono fun τ hτ => ?_)).congr_deriv hval.symm
    show (qrMeaning m n (x τ).1).2 o = cholL (S τ) o.2.1 o.1
    rw [← Matrix.transpose_apply (cholL (S τ)), ← hτ.2]; rfl

/-! ## The gradient, as matrix algebra -/

theorem frob_add_left {a b : ℕ} (P P' Q : Matrix (Fin a) (Fin b) ℝ) :
    frob (P + P') Q = frob P Q + frob P' Q := by
  simp only [frob, Matrix.add_apply, add_mul, Finset.sum_add_distrib]

theorem frob_sub_left {a b : ℕ} (P P' Q : Matrix (Fin a) (Fin b) ℝ) :
    frob (P - P') Q = frob P Q - frob P' Q := by
  simp only [frob, Matrix.sub_apply, sub_mul, Finset.sum_sub_distrib]

theorem frob_add_right {a b : ℕ} (P Q Q' : Matrix (Fin a) (Fin b) ℝ) :
    frob P (Q + Q') = frob P Q + frob P Q' := by
  simp only [frob, Matrix.add_apply, mul_add, Finset.sum_add_distrib]

theorem frob_transpose {a b : ℕ} (P : Matrix (Fin a) (Fin b) ℝ) (Q : Matrix (Fin b) (Fin a) ℝ) :
    frob P Qᵀ = frob Pᵀ Q := by
  simp only [frob, Matrix.transpose_apply]; exact Finset.sum_comm

/-- **The adjoint law of QR**, as matrix algebra: for `A = Q R` with `R` invertible, the gradient
`(Q̄ + Q K) R⁻ᵀ` is adjoint to the derivative. -/
theorem qr_adjoint_core (A Q Qb dA : Matrix (Fin m) (Fin n) ℝ) (R Rb : Matrix (Fin n) (Fin n) ℝ)
    (hA : A = Q * R) (hR : IsUnit R.det) :
    frob Qb ((dA - Q * (cholJvp Rᵀ (dAᵀ * A + Aᵀ * dA))ᵀ) * R⁻¹) +
        frob Rb (cholJvp Rᵀ (dAᵀ * A + Aᵀ * dA))ᵀ =
      frob ((Qb + Q * (phiM (R * Rbᵀ - Qbᵀ * Q) + (phiM (R * Rbᵀ - Qbᵀ * Q))ᵀ)) * R⁻¹ᵀ) dA := by
  set X := R⁻¹ᵀ * (dAᵀ * A + Aᵀ * dA) * R⁻¹ with hXdef
  have hJ : cholJvp Rᵀ (dAᵀ * A + Aᵀ * dA) = Rᵀ * phiM X := by
    simp only [cholJvp, Matrix.transpose_nonsing_inv, Matrix.transpose_transpose, hXdef]
  have hRR : R⁻¹ᵀ * Rᵀ = 1 := by
    rw [← Matrix.transpose_mul, Matrix.mul_nonsing_inv _ hR, Matrix.transpose_one]
  set C := Qᵀ * dA * R⁻¹
  have hX : X = Cᵀ + C := by
    rw [hXdef, hA, Matrix.mul_add, Matrix.add_mul]
    congr 1
    · simp only [C, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc,
        Matrix.mul_nonsing_inv _ hR, Matrix.mul_one]
    · rw [Matrix.transpose_mul, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hRR, Matrix.one_mul]
  set Φ := phiM X
  set M := R * Rbᵀ - Qbᵀ * Q
  rw [hJ, Matrix.transpose_mul, Matrix.transpose_transpose]
  -- `⟨R̄, Φᵀ R⟩ = ⟨R R̄ᵀ, Φ⟩`
  have h1 : frob Rb (Φᵀ * R) = frob (R * Rbᵀ) Φ := by
    rw [frob_mul_right, frob_transpose, Matrix.transpose_mul, Matrix.transpose_transpose]
  -- `⟨Q̄, (dA - Q Φᵀ R) R⁻¹⟩ = ⟨Q̄ R⁻ᵀ, dA⟩ - ⟨Q̄ᵀ Q, Φ⟩`
  have h2 : frob Qb ((dA - Q * (Φᵀ * R)) * R⁻¹) = frob (Qb * R⁻¹ᵀ) dA - frob (Qbᵀ * Q) Φ := by
    rw [frob_mul_right, frob_sub, frob_mul_left, frob_mul_right]
    congr 1
    rw [Matrix.mul_assoc, Matrix.mul_assoc, hRR, Matrix.mul_one, frob_transpose,
      Matrix.transpose_mul, Matrix.transpose_transpose]
  -- `⟨M, Φ(X)⟩ = ⟨Φ(M), Cᵀ + C⟩ = ⟨Q K R⁻ᵀ, dA⟩`
  have h3 : frob M Φ = frob (Q * (phiM M + (phiM M)ᵀ) * R⁻¹ᵀ) dA := by
    rw [show Φ = phiM X from rfl, ← frob_phiM, hX, frob_add_right, frob_transpose, ← frob_add_left, add_comm (phiM M)ᵀ,
      show C = Qᵀ * (dA * R⁻¹) from Matrix.mul_assoc _ _ _, frob_mul_left,
      Matrix.transpose_transpose, frob_mul_right]
  rw [h1, h2, Matrix.add_mul, frob_add_left, ← h3]
  simp only [M, frob_sub_left]
  ring

/-! ## The gradient program's values -/

theorem IsCholesky.cholL_self {S L : Matrix (Fin n) (Fin n) ℝ} (h : IsCholesky S L) :
    IsCholesky S (cholL S) := by
  rw [← h.unique]; exact h

/-- `Φ(T) = tril(T) - ½ T ⊙ I`, as programs compute it. -/
noncomputable def phiProg (T : Value [n, n]) : Value [n, n] :=
  fun i => maskMeaning (triangleKeep [] n true) T i +
    -(constantMeaning [n, n] (1 / 2) i * (T i * identityMeaning n i))

theorem phiProg_toMatrix (T : Value [n, n]) : (phiProg T).toMatrix = phiM T.toMatrix := by
  ext i j
  simp only [phiProg, Value.toMatrix, Matrix.of_apply, maskMeaning, triangleKeep, triKeep,
    Index.snd, constantMeaning, identityMeaning, Value.ofMatrix, Matrix.one_apply, phiM]
  rcases lt_trichotomy j i with h | rfl | h
  · simp [h, h.ne', Fin.le_def.mp h.le]
  · simp; ring
  · simp [not_le.mpr h, not_lt.mpr h.le, h.ne]

/-- `M = R R̄ᵀ - Q̄ᵀ Q`. -/
noncomputable def qrM (A Qb : Value [m, n]) (Rb : Value [n, n]) : Value [n, n] :=
  fun i => contractMeaning [] [n] [n] [n] (qrMeaning m n A).2 (fun o => Rb (swapSel [] [n] [n] o)) i +
    -contractMeaning [] [n] [m] [n] (fun o => Qb (swapSel [] [m] [n] o)) (qrMeaning m n A).1 i

/-- `K = Φ(M) + Φ(M)ᵀ`. -/
noncomputable def qrK (A Qb : Value [m, n]) (Rb : Value [n, n]) : Value [n, n] :=
  fun i => phiProg (qrM A Qb Rb) i + (fun o => phiProg (qrM A Qb Rb) (swapSel [] [n] [n] o)) i

/-- `W = Q̄ + Q K`. -/
noncomputable def qrW (A Qb : Value [m, n]) (Rb : Value [n, n]) : Value [m, n] :=
  fun i => Qb i + contractMeaning [] [m] [n] [n] (qrMeaning m n A).1 (qrK A Qb Rb) i

/-- The gradient of QR: `Ā = W R⁻ᵀ`, computed as `(R⁻¹ Wᵀ)ᵀ`. -/
noncomputable def qrVjp (A Qb : Value [m, n]) (Rb : Value [n, n]) : Value [m, n] :=
  fun o => solveUpperMeaning n m (qrMeaning m n A).2
    (fun o' => qrW A Qb Rb (swapSel [] [m] [n] o')) (swapSel [] [n] [m] o)

theorem qrVjp_toMatrix {A : Value [m, n]} (h : ∃ L, IsCholesky (A.toMatrixᵀ * A.toMatrix) L)
    (Qb : Value [m, n]) (Rb : Value [n, n]) :
    (qrVjp A Qb Rb).toMatrix =
      (Qb.toMatrix + (qrMeaning m n A).1.toMatrix *
        (phiM ((qrMeaning m n A).2.toMatrix * Rb.toMatrixᵀ - Qb.toMatrixᵀ * (qrMeaning m n A).1.toMatrix) +
          (phiM ((qrMeaning m n A).2.toMatrix * Rb.toMatrixᵀ -
            Qb.toMatrixᵀ * (qrMeaning m n A).1.toMatrix))ᵀ)) * (qrMeaning m n A).2.toMatrix⁻¹ᵀ := by
  have hR : upperPart (qrMeaning m n A).2.toMatrix = (qrMeaning m n A).2.toMatrix := by
    rw [(qrMeaning_eq A h).2, upperPart_transpose, h.choose_spec.cholL_self.1]
  have hM : (qrM A Qb Rb).toMatrix = (qrMeaning m n A).2.toMatrix * Rb.toMatrixᵀ -
      Qb.toMatrixᵀ * (qrMeaning m n A).1.toMatrix := by
    have e1 := contract_toMatrix (qrMeaning m n A).2 (fun o => Rb (swapSel [] [n] [n] o))
    have e2 := contract_toMatrix (fun o => Qb (swapSel [] [m] [n] o)) (qrMeaning m n A).1
    have hsplit : (qrM A Qb Rb).toMatrix =
        (contractMeaning [] [n] [n] [n] (qrMeaning m n A).2 (fun o => Rb (swapSel [] [n] [n] o))).toMatrix +
        -(contractMeaning [] [n] [m] [n] (fun o => Qb (swapSel [] [m] [n] o))
          (qrMeaning m n A).1).toMatrix := rfl
    rw [hsplit, sub_eq_add_neg]
    exact congrArg₂ (fun a b => a + -b) e1 e2
  have hK : (qrK A Qb Rb).toMatrix = phiM (qrM A Qb Rb).toMatrix + (phiM (qrM A Qb Rb).toMatrix)ᵀ := by
    rw [← phiProg_toMatrix]; rfl
  have hW : (qrW A Qb Rb).toMatrix = Qb.toMatrix + (qrMeaning m n A).1.toMatrix * (qrK A Qb Rb).toMatrix := by
    rw [← contract_toMatrix]; rfl
  rw [← hM]
  rw [show (qrVjp A Qb Rb).toMatrix = ((solveUpperMeaning n m (qrMeaning m n A).2
      (fun o' => qrW A Qb Rb (swapSel [] [m] [n] o'))).toMatrix)ᵀ from rfl,
    solveUpperMeaning, Value.toMatrix_ofMatrix, hR,
    show (Value.toMatrix (m := n) (n := m) fun o' => qrW A Qb Rb (swapSel [] [m] [n] o')) =
      (qrW A Qb Rb).toMatrixᵀ from rfl, hW, hK, Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.transpose_nonsing_inv]

/-- **The adjoint law of QR.** -/
theorem qr_adjoint (A dA Qb : Value [m, n]) (Rb : Value [n, n])
    (h : ∃ L, IsCholesky (A.toMatrixᵀ * A.toMatrix) L) :
    Values.dot [[m, n], [n, n]] (Qb, Rb, ()) (qrJvp A dA) =
      Values.dot [[m, n]] (qrVjp A Qb Rb, ()) (dA, ()) := by
  obtain ⟨hQ, hRm⟩ := qrMeaning_eq A h
  have hRu : IsUnit (qrMeaning m n A).2.toMatrix.det := by
    rw [hRm, Matrix.det_transpose]; exact h.choose_spec.cholL_self.isUnit_det
  have hA : A.toMatrix = (qrMeaning m n A).1.toMatrix * (qrMeaning m n A).2.toMatrix := by
    rw [hQ, hRm, Matrix.mul_assoc, ← Matrix.transpose_mul,
      Matrix.mul_nonsing_inv _ h.choose_spec.cholL_self.isUnit_det,
      Matrix.transpose_one, Matrix.mul_one]
  simp only [Values.dot, add_zero, qrJvp]
  rw [dot_eq_frob, dot_eq_frob, dot_eq_frob, Value.toMatrix_ofMatrix, Value.toMatrix_ofMatrix,
    qrVjp_toMatrix h]
  exact qr_adjoint_core _ _ _ _ _ _ hA hRu

/-- The derivative of `qr` (single matrices), where `A` has full column rank. -/
noncomputable def qrDerivative (m n : ℕ) (hmn : n ≤ m) : Derivative (.qr [] m n hmn) where
  defined _ x := ∃ L, IsCholesky (x.1.toMatrixᵀ * x.1.toMatrix) L
  jvp _ x d := qrJvp x.1 d.1
  jvpLaw _ x d hx h := qr_jvpLaw x d hx h
  vjp _ x y := (qrVjp x.1 y.1 y.2.1, ())
  adjoint _ x y d h := qr_adjoint x.1 d.1 y.1 y.2.1 h

end Axle
