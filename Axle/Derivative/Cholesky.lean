import Axle.Derivative.Solve

/-! # The derivative of the Cholesky factorization

The Cholesky factor `L` of a symmetric positive definite `S` is computed column by column
(`cholCol`): `Lⱼⱼ = √(Sⱼⱼ - Σₖ<ⱼ Lⱼₖ²)`, `Lᵢⱼ = (Sᵢⱼ - Σₖ<ⱼ Lᵢₖ Lⱼₖ) / Lⱼⱼ`. Every factor agrees with
it (so the factor is unique), it is a factor whenever its pivots are positive, and its entries
are differentiable there. Differentiating `L Lᵀ = S` then gives `dL = L Φ(L⁻¹ dS L⁻ᵀ)`, `Φ` the
lower triangle with the diagonal halved. -/

namespace Axle

open Matrix

variable {n : ℕ}

/-! ## The column algorithm -/

/-- Column `j` of the Cholesky factor of `S`, from the columns before it. -/
noncomputable def cholCol (S : Matrix (Fin n) (Fin n) ℝ) (j : ℕ) (i : Fin n) : ℝ :=
  if hj : j < n then
    let c : Fin n → ℝ := fun r => ∑ k : Fin n,
      if h : k.val < j then cholCol S k.val r * cholCol S k.val ⟨j, hj⟩ else 0
    if i.val < j then 0
    else if i.val = j then Real.sqrt (S ⟨j, hj⟩ ⟨j, hj⟩ - c ⟨j, hj⟩)
    else (S i ⟨j, hj⟩ - c i) / Real.sqrt (S ⟨j, hj⟩ ⟨j, hj⟩ - c ⟨j, hj⟩)
  else 0
termination_by j
decreasing_by all_goals exact h

/-- The factor the algorithm computes. -/
noncomputable def cholL (S : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => cholCol S j.val i

/-- `Σₖ<ⱼ Lᵢₖ Lⱼₖ` for the computed factor. -/
noncomputable def cross (S : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) : ℝ :=
  ∑ k : Fin n, if k < j then cholL S i k * cholL S j k else 0

/-- The pivot `Sⱼⱼ - Σₖ<ⱼ Lⱼₖ²`. -/
noncomputable def pivot (S : Matrix (Fin n) (Fin n) ℝ) (j : Fin n) : ℝ := S j j - cross S j j

theorem cholL_apply (S : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    cholL S i j = if i < j then 0 else if i = j then Real.sqrt (pivot S j)
      else (S i j - cross S i j) / Real.sqrt (pivot S j) := by
  have hc : ∀ r, (∑ k : Fin n, if h : k.val < j.val then cholCol S k.val r * cholCol S k.val
      ⟨j.val, j.isLt⟩ else 0) = cross S r j := fun r =>
    Finset.sum_congr rfl fun k _ => by
      by_cases h : k < j
      · simp [h, Fin.lt_def.mp h, cholL]
      · simp [h, show ¬ k.val < j.val from fun h' => h (Fin.lt_def.mpr h')]
  rw [cholL, Matrix.of_apply, cholCol, dif_pos j.isLt]
  simp only [hc, pivot, Fin.lt_def, Fin.ext_iff]

theorem cholL_upper (S : Matrix (Fin n) (Fin n) ℝ) {i j : Fin n} (h : i < j) : cholL S i j = 0 := by
  rw [cholL_apply, if_pos h]

/-! ## Products of lower triangular matrices -/

/-- For lower triangular `L` and `j ≤ i`: `(L Lᵀ)ᵢⱼ = Σₖ<ⱼ Lᵢₖ Lⱼₖ + Lᵢⱼ Lⱼⱼ`. -/
theorem mul_transpose_lower {L : Matrix (Fin n) (Fin n) ℝ} (hL : ∀ i j, i < j → L i j = 0)
    {i j : Fin n} (hji : j ≤ i) :
    (L * Lᵀ) i j = (∑ k : Fin n, if k < j then L i k * L j k else 0) + L i j * L j j := by
  rw [Matrix.mul_apply]
  have : ∀ k, L i k * Lᵀ k j =
      (if k < j then L i k * L j k else 0) + (if k = j then L i j * L j j else 0) := by
    intro k
    rcases lt_trichotomy k j with h | rfl | h
    · simp [h, h.ne]
    · simp
    · simp [not_lt.mpr h.le, h.ne', hL j k h]
  simp_rw [this, Finset.sum_add_distrib, Finset.sum_ite_eq']
  simp

/-- A Cholesky factor is lower triangular. -/
theorem IsCholesky.upper_zero {S L : Matrix (Fin n) (Fin n) ℝ} (h : IsCholesky S L) {i j : Fin n}
    (hij : i < j) : L i j = 0 := by
  have := congrFun (congrFun h.1 i) j
  simp only [lowerPart, Matrix.of_apply, not_le.mpr hij, if_false] at this
  exact this.symm

/-! ## Every factor is the computed one -/

/-- **Uniqueness**: a Cholesky factor of `S` is the computed factor, and the pivots are the squares
of its diagonal. -/
theorem IsCholesky.eq_cholL {S L : Matrix (Fin n) (Fin n) ℝ} (h : IsCholesky S L) :
    ∀ j : Fin n, (∀ i, cholL S i j = L i j) ∧ pivot S j = L j j ^ 2 := by
  suffices ∀ j (hj : j < n), (∀ i, cholL S i ⟨j, hj⟩ = L i ⟨j, hj⟩) ∧
      pivot S ⟨j, hj⟩ = L ⟨j, hj⟩ ⟨j, hj⟩ ^ 2 from fun J => this J.val J.isLt
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  set J : Fin n := ⟨j, hj⟩
  have hcross : ∀ i, cross S i J = ∑ k : Fin n, if k < J then L i k * L J k else 0 := fun i =>
    Finset.sum_congr rfl fun k _ => by
      by_cases hk : k < J
      · rw [if_pos hk, if_pos hk, (ih k.val hk k.isLt).1 i, (ih k.val hk k.isLt).1 J]
      · rw [if_neg hk, if_neg hk]
  have hLL : ∀ i, J ≤ i → S i J = cross S i J + L i J * L J J := fun i hi => by
    rw [hcross, ← mul_transpose_lower (fun a b hab => h.upper_zero hab) hi, h.2.2]
  have hpiv : pivot S J = L J J ^ 2 := by
    rw [pivot, hLL J le_rfl]; ring
  refine ⟨fun i => ?_, hpiv⟩
  have hpos := h.2.1 J
  rw [cholL_apply]
  rcases lt_trichotomy i J with hi | rfl | hi
  · rw [if_pos hi, h.upper_zero hi]
  · rw [if_neg (lt_irrefl _), if_pos rfl, hpiv, Real.sqrt_sq hpos.le]
  · rw [if_neg (not_lt.mpr hi.le), if_neg hi.ne', hpiv, Real.sqrt_sq hpos.le, hLL i hi.le]
    field_simp
    ring

/-- The Cholesky factor is unique. -/
theorem IsCholesky.unique {S L : Matrix (Fin n) (Fin n) ℝ} (h : IsCholesky S L) : L = cholL S := by
  ext i j; exact ((h.eq_cholL j).1 i).symm

/-! ## The computed factor is a factor when its pivots are positive -/

theorem isCholesky_cholL {S : Matrix (Fin n) (Fin n) ℝ} (hS : ∀ i j, S i j = S j i)
    (hp : ∀ j, 0 < pivot S j) : IsCholesky S (cholL S) := by
  have hlow : ∀ i j, i < j → cholL S i j = 0 := fun i j h => cholL_upper S h
  refine ⟨?_, fun i => ?_, ?_⟩
  · ext i j
    simp only [lowerPart, Matrix.of_apply]
    split
    · rfl
    · exact (hlow i j (not_le.mp ‹_›)).symm
  · rw [cholL_apply, if_neg (lt_irrefl _), if_pos rfl]; exact Real.sqrt_pos.mpr (hp i)
  · have key : ∀ i j, j ≤ i → (cholL S * (cholL S)ᵀ) i j = S i j := fun i j hji => by
      rw [mul_transpose_lower hlow hji]
      have hq := Real.mul_self_sqrt (hp j).le
      have hs := (Real.sqrt_pos.mpr (hp j)).ne'
      rw [show (∑ k : Fin n, if k < j then cholL S i k * cholL S j k else 0) = cross S i j from rfl]
      rw [cholL_apply S j j, if_neg (lt_irrefl _), if_pos rfl]
      rcases hji.lt_or_eq with hlt | rfl
      · rw [cholL_apply, if_neg (not_lt.mpr hlt.le), if_neg hlt.ne']
        field_simp
        ring
      · rw [cholL_apply, if_neg (lt_irrefl _), if_pos rfl, hq, pivot]; ring
    ext i j
    rcases le_total j i with hji | hij
    · exact key i j hji
    · rw [← Matrix.transpose_apply (cholL S * (cholL S)ᵀ), Matrix.transpose_mul,
        Matrix.transpose_transpose, key j i hij, hS]

/-! ## The computed factor is differentiable -/

theorem differentiableAt_cholL {S : ℝ → Matrix (Fin n) (Fin n) ℝ}
    (hS : ∀ i j, DifferentiableAt ℝ (fun τ => S τ i j) 0) (hp : ∀ j, 0 < pivot (S 0) j) :
    ∀ j i, DifferentiableAt ℝ (fun τ => cholL (S τ) i j) 0 := by
  suffices ∀ j (hj : j < n) i, DifferentiableAt ℝ (fun τ => cholL (S τ) i ⟨j, hj⟩) 0 from
    fun J => this J.val J.isLt
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  set J : Fin n := ⟨j, hj⟩
  have hc : ∀ i, DifferentiableAt ℝ (fun τ => cross (S τ) i J) 0 := fun i =>
    DifferentiableAt.fun_sum fun k _ => by
      by_cases hk : k < J
      · simp only [hk, if_true]
        exact (ih k.val hk k.isLt i).mul (ih k.val hk k.isLt J)
      · simp only [hk, if_false]; exact differentiableAt_const _
  have hsq : DifferentiableAt ℝ (fun τ => Real.sqrt (pivot (S τ) J)) 0 :=
    ((hS J J).sub (hc J)).sqrt (hp J).ne'
  intro i
  simp only [cholL_apply]
  by_cases h1 : i < J
  · simp only [h1, if_true]; exact differentiableAt_const _
  by_cases h2 : i = J
  · subst h2; simp only [lt_irrefl, if_false, if_true]; exact hsq
  · simp only [h1, h2, if_false]
    exact ((hS i J).sub (hc i)).div hsq (Real.sqrt_pos.mpr (hp J)).ne'

theorem differentiableAt_pivot {S : ℝ → Matrix (Fin n) (Fin n) ℝ}
    (hS : ∀ i j, DifferentiableAt ℝ (fun τ => S τ i j) 0) (hp : ∀ j, 0 < pivot (S 0) j) (j : Fin n) :
    DifferentiableAt ℝ (fun τ => pivot (S τ) j) 0 := by
  have hL := differentiableAt_cholL hS hp
  refine (hS j j).sub (DifferentiableAt.fun_sum fun k _ => ?_)
  by_cases hk : k < j
  · simp only [hk, if_true]; exact (hL k j).mul (hL k j)
  · simp only [hk, if_false]; exact differentiableAt_const _

/-! ## Solving `dL Lᵀ + L dLᵀ = dS` -/

/-- The lower triangle with the diagonal halved. -/
noncomputable def phiM (M : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => if j < i then M i j else if i = j then M i j / 2 else 0

/-- Lower triangular matrices. -/
def IsLower (L : Matrix (Fin n) (Fin n) ℝ) : Prop := ∀ i j, i < j → L i j = 0

theorem IsLower.blockTriangular {L : Matrix (Fin n) (Fin n) ℝ} (h : IsLower L) :
    L.BlockTriangular OrderDual.toDual := fun i j hij => h i j (OrderDual.toDual_lt_toDual.mp hij)

theorem IsLower.of_blockTriangular {L : Matrix (Fin n) (Fin n) ℝ}
    (h : L.BlockTriangular OrderDual.toDual) : IsLower L := fun i j hij =>
  h (OrderDual.toDual_lt_toDual.mpr hij)

theorem IsLower.inv {L : Matrix (Fin n) (Fin n) ℝ} (h : IsLower L) : IsLower L⁻¹ := by
  by_cases hd : IsUnit L.det
  · let _ := L.invertibleOfIsUnitDet hd
    exact IsLower.of_blockTriangular (Matrix.blockTriangular_inv_of_blockTriangular h.blockTriangular)
  · intro i j _
    rw [Matrix.nonsing_inv_apply_not_isUnit _ hd]; rfl

theorem IsLower.mul {A C : Matrix (Fin n) (Fin n) ℝ} (hA : IsLower A) (hC : IsLower C) :
    IsLower (A * C) :=
  IsLower.of_blockTriangular (hA.blockTriangular.mul hC.blockTriangular)

/-- **The derivative equation of a Cholesky factor has one lower triangular solution.** -/
theorem phi_solve {L₀ L' S' : Matrix (Fin n) (Fin n) ℝ} (h₀ : IsLower L₀) (hd : IsUnit L₀.det)
    (h' : IsLower L') (h : L' * L₀ᵀ + L₀ * L'ᵀ = S') : L' = L₀ * phiM (L₀⁻¹ * S' * L₀⁻¹ᵀ) := by
  set X := L₀⁻¹ * L'
  have hX : IsLower X := h₀.inv.mul h'
  have hM : L₀⁻¹ * S' * L₀⁻¹ᵀ = X + Xᵀ := by
    rw [← h, Matrix.mul_add, Matrix.add_mul]
    have e1 : L₀ᵀ * L₀⁻¹ᵀ = 1 := by
      rw [← Matrix.transpose_mul, Matrix.nonsing_inv_mul _ hd, Matrix.transpose_one]
    congr 1
    · rw [Matrix.mul_assoc, Matrix.mul_assoc, e1, Matrix.mul_one]
    · rw [← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hd, Matrix.one_mul, Matrix.transpose_mul]
  have hphi : phiM (X + Xᵀ) = X := by
    ext i j
    simp only [phiM, Matrix.of_apply, Matrix.add_apply, Matrix.transpose_apply]
    rcases lt_trichotomy j i with hji | rfl | hij
    · rw [if_pos hji, hX j i hji, add_zero]
    · rw [if_neg (lt_irrefl _), if_pos rfl]; ring
    · rw [if_neg (not_lt.mpr hij.le), if_neg hij.ne, hX i j hij]
  rw [hM, hphi, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hd, Matrix.one_mul]

/-! ## The derivative -/

theorem symLower_symm (A : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    symLower A i j = symLower A j i := by
  simp only [symLower, Matrix.of_apply]
  rcases lt_trichotomy i j with h | rfl | h
  · rw [if_neg (not_le.mpr h), if_pos h.le]
  · rfl
  · rw [if_pos h.le, if_neg (not_le.mpr h)]

/-- The derivative of the Cholesky factor `L₀` along a change `dS`: `L₀ Φ(L₀⁻¹ dS L₀⁻ᵀ)`. -/
noncomputable def cholJvp (L₀ dS : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  L₀ * phiM (L₀⁻¹ * dS * L₀⁻¹ᵀ)

/-- **The Cholesky factor is differentiable** where it exists, with derivative `cholJvp`. -/
theorem cholesky_jvpLaw (x : ℝ → Values [[n, n]]) (dx : Values [[n, n]])
    (hx : Values.HasDeriv _ x dx) (hdef : ∃ L, IsCholesky (symLower (x 0).1.toMatrix) L) :
    Values.HasDeriv [[n, n]] (fun τ => (choleskyMeaning n (x τ).1, ()))
      (Value.ofMatrix (cholJvp (choleskyMeaning n (x 0).1).toMatrix (symLower dx.1.toMatrix)), ()) := by
  set S : ℝ → Matrix (Fin n) (Fin n) ℝ := fun τ => symLower (x τ).1.toMatrix
  set S' := symLower dx.1.toMatrix
  have hS : ∀ i j, HasDerivAt (fun τ => S τ i j) (S' i j) 0 := by
    intro i j
    simp only [S, S', symLower, Matrix.of_apply, Value.toMatrix]
    split
    · exact hx.1 _
    · exact hx.1 _
  obtain ⟨L₀, hL₀⟩ := hdef
  have hp0 : ∀ j, 0 < pivot (S 0) j := fun j => by
    rw [(hL₀.eq_cholL j).2]; exact pow_pos (hL₀.2.1 j) 2
  have hSd : ∀ i j, DifferentiableAt ℝ (fun τ => S τ i j) 0 := fun i j => (hS i j).differentiableAt
  have hev : ∀ᶠ τ in nhds (0 : ℝ), ∀ j, 0 < pivot (S τ) j :=
    Filter.eventually_all.mpr fun j =>
      (differentiableAt_pivot hSd hp0 j).continuousAt.eventually (lt_mem_nhds (hp0 j))
  have hmean : ∀ᶠ τ in nhds (0 : ℝ), (choleskyMeaning n (x τ).1).toMatrix = cholL (S τ) :=
    hev.mono fun τ hτ => by
      have hex : ∃ L, IsCholesky (S τ) L := ⟨_, isCholesky_cholL (symLower_symm _) hτ⟩
      rw [choleskyMeaning, dif_pos hex, Value.toMatrix_ofMatrix]
      exact hex.choose_spec.unique
  have hLLt : ∀ᶠ τ in nhds (0 : ℝ), cholL (S τ) * (cholL (S τ))ᵀ = S τ :=
    hev.mono fun τ hτ => (isCholesky_cholL (symLower_symm _) hτ).2.2
  have hL := differentiableAt_cholL hSd hp0
  set L' : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => deriv (fun τ => cholL (S τ) i j) 0
  have hLd : ∀ i j, HasDerivAt (fun τ => cholL (S τ) i j) (L' i j) 0 := fun i j =>
    (hL j i).hasDerivAt
  have hL'low : IsLower L' := fun i j hij => by
    have : (fun τ => cholL (S τ) i j) = fun _ => 0 := funext fun τ => cholL_upper _ hij
    show deriv (fun τ => cholL (S τ) i j) 0 = 0
    rw [this, deriv_const]
  have hc0 : IsCholesky (S 0) (cholL (S 0)) := isCholesky_cholL (symLower_symm _) hp0
  have hkey : L' * (cholL (S 0))ᵀ + cholL (S 0) * L'ᵀ = S' := by
    ext i j
    have hprod : HasDerivAt (fun τ => (cholL (S τ) * (cholL (S τ))ᵀ) i j)
        ((L' * (cholL (S 0))ᵀ + cholL (S 0) * L'ᵀ) i j) 0 := by
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.add_apply,
        ← Finset.sum_add_distrib]
      exact HasDerivAt.fun_sum fun k _ => (hLd i k).mul (hLd j k)
    have hev' : (fun τ => (cholL (S τ) * (cholL (S τ))ᵀ) i j) =ᶠ[nhds 0] fun τ => S τ i j :=
      hLLt.mono fun τ hτ => by beta_reduce; rw [hτ]
    exact (hprod.congr_of_eventuallyEq hev'.symm).unique (hS i j)
  have hlow0 : IsLower (cholL (S 0)) := fun i j hij => cholL_upper _ hij
  have hdet : IsUnit (cholL (S 0)).det := by
    rw [Matrix.det_of_lowerTriangular _ hlow0.blockTriangular, isUnit_iff_ne_zero]
    exact (Finset.prod_pos fun i _ => hc0.2.1 i).ne'
  have hsol := phi_solve hlow0 hdet hL'low hkey
  have h0 : (choleskyMeaning n (x 0).1).toMatrix = cholL (S 0) := hmean.self_of_nhds
  refine ⟨fun o => ?_, trivial⟩
  show HasDerivAt (fun τ => choleskyMeaning n (x τ).1 o)
    (cholJvp (choleskyMeaning n (x 0).1).toMatrix S' o.1 o.2.1) 0
  rw [h0, cholJvp, ← hsol]
  have hev2 : (fun τ => choleskyMeaning n (x τ).1 o) =ᶠ[nhds 0] fun τ => cholL (S τ) o.1 o.2.1 :=
    hmean.mono fun τ hτ => by beta_reduce; rw [← hτ]; rfl
  exact (hLd o.1 o.2.1).congr_of_eventuallyEq hev2

/-! ## The gradient -/

/-- `Lᵀ` for the Cholesky factor `L` of `A`. -/
noncomputable def cholLT (A : Value [n, n]) : Value [n, n] :=
  fun o => choleskyMeaning n A (swapSel [] [n] [n] o)

/-- `Φ(Lᵀ C)`, as its program computes it: `tril(T) - ½ T ⊙ I` for `T = Lᵀ C`. -/
noncomputable def cholP (A C : Value [n, n]) : Value [n, n] :=
  let T := contractMeaning [] [n] [n] [n] (cholLT A) C
  fun i => maskMeaning (triangleKeep [] n true) T i +
    -(constantMeaning [n, n] (1 / 2) i * (T i * identityMeaning n i))

/-- `Gᵀ = L⁻ᵀ (L⁻ᵀ P)ᵀ`, `G = L⁻ᵀ P L⁻¹`. -/
noncomputable def cholZ (A C : Value [n, n]) : Value [n, n] :=
  solveUpperMeaning n n (cholLT A)
    (fun o => solveUpperMeaning n n (cholLT A) (cholP A C) (swapSel [] [n] [n] o))

/-- The gradient of the Cholesky factor: `tril(G + Gᵀ - G ⊙ I)` (the factor reads only the lower
triangle of its argument). -/
noncomputable def cholVjp (A C : Value [n, n]) : Value [n, n] :=
  maskMeaning (triangleKeep [] n true) (fun i =>
    ((fun o => cholZ A C (swapSel [] [n] [n] o)) i + cholZ A C i) +
      -(cholZ A C i * identityMeaning n i))

theorem frob_phiM (C D : Matrix (Fin n) (Fin n) ℝ) : frob (phiM C) D = frob C (phiM D) := by
  simp only [frob, phiM, Matrix.of_apply]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by split_ifs <;> ring

/-- The entries of `D` below the diagonal are read twice by `symLower D`. -/
theorem frob_symLower (G D : Matrix (Fin n) (Fin n) ℝ) :
    frob G (symLower D) = frob (triM true (G + Gᵀ - Matrix.of fun i j => G i j * (1 : Matrix (Fin n) (Fin n) ℝ) i j)) D := by
  simp only [frob, symLower, triM, triangleKeep, triKeep, Index.snd, Matrix.of_apply, Matrix.add_apply,
    Matrix.sub_apply, Matrix.transpose_apply, Matrix.one_apply]
  have h1 : ∀ i j : Fin n, G i j * (if j ≤ i then D i j else D j i) =
      (if j ≤ i then G i j * D i j else 0) + (if i < j then G i j * D j i else 0) := by
    intro i j
    by_cases h : j ≤ i
    · simp [h, not_lt.mpr h]
    · simp [h, not_le.mp h]
  simp_rw [h1, Finset.sum_add_distrib]
  rw [show (∑ i : Fin n, ∑ j : Fin n, if i < j then G i j * D j i else 0) =
      ∑ i : Fin n, ∑ j : Fin n, if j < i then G j i * D i j else 0 from by
    rw [Finset.sum_comm]]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rcases lt_trichotomy j i with h | rfl | h
  · have h2 : i ≠ j := h.ne'
    simp only [h.le, h, h2, if_true, if_false]
    split_ifs with hc
    · ring
    · exact absurd (decide_eq_true (Fin.le_def.mp h.le)) hc
  · simp
  · simp [not_le.mpr h, not_lt.mpr h.le]

/-- **The adjoint law of the Cholesky derivative**, as matrix algebra. -/
theorem chol_adjoint_core (L₀ C dA : Matrix (Fin n) (Fin n) ℝ) :
    frob C (cholJvp L₀ (symLower dA)) =
      frob (triM true (L₀⁻¹ᵀ * (phiM (L₀ᵀ * C) * L₀⁻¹) + (L₀⁻¹ᵀ * (phiM (L₀ᵀ * C) * L₀⁻¹))ᵀ -
        Matrix.of fun i j => (L₀⁻¹ᵀ * (phiM (L₀ᵀ * C) * L₀⁻¹)) i j * (1 : Matrix (Fin n) (Fin n) ℝ) i j)) dA := by
  rw [cholJvp, frob_mul_left, ← frob_phiM, frob_mul_right, Matrix.transpose_transpose,
    frob_mul_left, frob_symLower]

/-! ## The gradient program's values as matrices -/

theorem choleskyMeaning_lower {A : Value [n, n]} (h : ∃ L, IsCholesky (symLower A.toMatrix) L) :
    lowerPart (choleskyMeaning n A).toMatrix = (choleskyMeaning n A).toMatrix := by
  rw [choleskyMeaning, dif_pos h, Value.toMatrix_ofMatrix]
  exact h.choose_spec.1

theorem cholP_toMatrix (A C : Value [n, n]) :
    (cholP A C).toMatrix = phiM ((choleskyMeaning n A).toMatrixᵀ * C.toMatrix) := by
  have hT := contract_toMatrix (cholLT A) C
  ext i j
  have hTij := congrFun (congrFun hT i) j
  simp only [cholP, Value.toMatrix, Matrix.of_apply] at hTij ⊢
  simp only [maskMeaning, triangleKeep, triKeep, Index.snd, constantMeaning, identityMeaning,
    Value.ofMatrix, Matrix.one_apply, phiM, Matrix.of_apply]
  rw [hTij]
  rcases lt_trichotomy j i with h | rfl | h
  · simp [h, h.ne', Fin.le_def.mp h.le]; rfl
  · simp; ring_nf; rfl
  · simp [not_le.mpr h, not_lt.mpr h.le, h.ne]

theorem solveUpper_cholLT {A : Value [n, n]} (h : ∃ L, IsCholesky (symLower A.toMatrix) L)
    (P : Value [n, n]) :
    (solveUpperMeaning n n (cholLT A) P).toMatrix =
      (choleskyMeaning n A).toMatrix⁻¹ᵀ * P.toMatrix := by
  rw [solveUpperMeaning, Value.toMatrix_ofMatrix,
    show (cholLT A).toMatrix = (choleskyMeaning n A).toMatrixᵀ from rfl, upperPart_transpose,
    choleskyMeaning_lower h, Matrix.transpose_nonsing_inv]

theorem cholZ_toMatrix {A : Value [n, n]} (h : ∃ L, IsCholesky (symLower A.toMatrix) L)
    (C : Value [n, n]) :
    (cholZ A C).toMatrix = ((choleskyMeaning n A).toMatrix⁻¹ᵀ *
      (phiM ((choleskyMeaning n A).toMatrixᵀ * C.toMatrix) * (choleskyMeaning n A).toMatrix⁻¹))ᵀ := by
  rw [cholZ, solveUpper_cholLT h,
    show (Value.toMatrix (m := n) (n := n) fun o =>
      solveUpperMeaning n n (cholLT A) (cholP A C) (swapSel [] [n] [n] o)) =
      (solveUpperMeaning n n (cholLT A) (cholP A C)).toMatrixᵀ from rfl,
    solveUpper_cholLT h, cholP_toMatrix]
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]

/-- `G = L⁻ᵀ Φ(Lᵀ C) L⁻¹`. -/
noncomputable def cholG (A C : Value [n, n]) : Matrix (Fin n) (Fin n) ℝ :=
  (choleskyMeaning n A).toMatrix⁻¹ᵀ *
    (phiM ((choleskyMeaning n A).toMatrixᵀ * C.toMatrix) * (choleskyMeaning n A).toMatrix⁻¹)

theorem cholVjp_toMatrix {A : Value [n, n]} (h : ∃ L, IsCholesky (symLower A.toMatrix) L)
    (C : Value [n, n]) :
    (cholVjp A C).toMatrix = triM true (cholG A C + (cholG A C)ᵀ -
      Matrix.of fun i j => cholG A C i j * (1 : Matrix (Fin n) (Fin n) ℝ) i j) := by
  have hZ : (cholZ A C).toMatrix = (cholG A C)ᵀ := cholZ_toMatrix h C
  rw [cholVjp, mask_toMatrix]
  congr 1
  ext i j
  have hZij := congrFun (congrFun hZ i) j
  have hZji := congrFun (congrFun hZ j) i
  simp only [Value.toMatrix, Matrix.of_apply, Matrix.transpose_apply] at hZij hZji
  simp only [Value.toMatrix, Matrix.of_apply, Matrix.add_apply, Matrix.sub_apply,
    Matrix.transpose_apply, identityMeaning, Value.ofMatrix]
  show cholZ A C (j, i, ()) + cholZ A C (i, j, ()) + -(cholZ A C (i, j, ()) * (1 : Matrix (Fin n) (Fin n) ℝ) i j) = _
  rw [hZij, hZji]
  by_cases hij : i = j
  · subst hij; simp
  · simp [hij]

/-- **The adjoint law of the Cholesky factor.** -/
theorem cholesky_adjoint (A C dA : Value [n, n]) (h : ∃ L, IsCholesky (symLower A.toMatrix) L) :
    Values.dot [[n, n]] (C, ())
        (Value.ofMatrix (cholJvp (choleskyMeaning n A).toMatrix (symLower dA.toMatrix)), ()) =
      Values.dot [[n, n]] (cholVjp A C, ()) (dA, ()) := by
  simp only [Values.dot, add_zero]
  rw [dot_eq_frob, dot_eq_frob, Value.toMatrix_ofMatrix, chol_adjoint_core, cholVjp_toMatrix h]
  rfl

/-- The derivative of `cholesky` (single matrices), where the factor exists. -/
noncomputable def choleskyDerivative (n : ℕ) : Derivative (.cholesky [] n) where
  defined _ x := ∃ L, IsCholesky (symLower x.1.toMatrix) L
  jvp _ x d := (Value.ofMatrix (cholJvp (choleskyMeaning n x.1).toMatrix (symLower d.1.toMatrix)), ())
  jvpLaw _ x d hx h := cholesky_jvpLaw x d hx h
  vjp _ x y := (cholVjp x.1 y.1, ())
  adjoint _ x y d h := cholesky_adjoint x.1 y.1 d.1 h

end Axle
