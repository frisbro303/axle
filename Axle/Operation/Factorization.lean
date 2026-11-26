import Axle.Operation.Op

/-! # Factorizations computed by XLA

`cholesky`, `solveLower`, `solveUpper`, `qr`, `eigh`. XLA computes them with its own fast
algorithms; their floats are not described by a rounding rule but checked afterwards by
certificates (`Axle/LinearAlgebra`). Their meanings are the exact objects they compute, chosen
canonically where there is a choice, for each matrix of a batch. -/

namespace Axle

open Matrix

/-- `f` applied to each tensor of a batch: the leading dimensions `b` index the batch. -/
def batched₁ {s t : Shape} (b : Shape) (f : Value s → Value t) (v : Value (b ++ s)) :
    Value (b ++ t) :=
  fun o => f (fun i => v (Index.append s (Index.fst t o) i)) (Index.snd t o)

/-- `f` applied to each pair of a batch. -/
def batched₂ {s₁ s₂ t : Shape} (b : Shape) (f : Value s₁ → Value s₂ → Value t) (v₁ : Value (b ++ s₁))
    (v₂ : Value (b ++ s₂)) : Value (b ++ t) :=
  fun o => f (fun i => v₁ (Index.append s₁ (Index.fst t o) i))
    (fun i => v₂ (Index.append s₂ (Index.fst t o) i)) (Index.snd t o)

/-- The lower triangular part of a matrix (what XLA reads of a lower triangular argument). -/
def lowerPart {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => if j ≤ i then A i j else 0

/-- The upper triangular part of a matrix. -/
def upperPart {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => if i ≤ j then A i j else 0

/-- `L⁻¹ B` for the lower triangular part `L` of the first argument (`0` if it is singular). -/
noncomputable def solveLowerMeaning (n k : ℕ) (A : Value [n, n]) (B : Value [n, k]) : Value [n, k] :=
  Value.ofMatrix ((lowerPart A.toMatrix)⁻¹ * B.toMatrix)

/-- `U⁻¹ B` for the upper triangular part `U` of the first argument (`0` if it is singular). -/
noncomputable def solveUpperMeaning (n k : ℕ) (A : Value [n, n]) (B : Value [n, k]) : Value [n, k] :=
  Value.ofMatrix ((upperPart A.toMatrix)⁻¹ * B.toMatrix)

/-- What a Cholesky factor of `A` is: lower triangular with a positive diagonal, `L Lᵀ = A`. -/
def IsCholesky {n : ℕ} (A L : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  lowerPart L = L ∧ (∀ i, 0 < L i i) ∧ L * Lᵀ = A

/-- The symmetric matrix with the lower triangle of `A`: what a Cholesky factorization reads (XLA
reads only the lower triangle). -/
def symLower {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => if j ≤ i then A i j else A j i

open Classical in
/-- The Cholesky factor of the symmetric matrix with `A`'s lower triangle (unique when that is
positive definite; `0` if there is none). -/
noncomputable def choleskyMeaning (n : ℕ) (A : Value [n, n]) : Value [n, n] :=
  if h : ∃ L, IsCholesky (symLower A.toMatrix) L then Value.ofMatrix h.choose else 0

/-- What a thin QR factorization of `A` is: orthonormal columns, upper triangular `R` with a
nonnegative diagonal, `A = Q R`. -/
def IsQRNonneg {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (Q : Matrix (Fin m) (Fin n) ℝ)
    (R : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  Qᵀ * Q = 1 ∧ upperPart R = R ∧ (∀ i, 0 ≤ R i i) ∧ A = Q * R

open Classical in
/-- A thin QR factorization of `A` (one with a nonnegative diagonal always exists). -/
noncomputable def qrMeaning (m n : ℕ) (A : Value [m, n]) : Value [m, n] × Value [n, n] :=
  if h : ∃ p : Matrix (Fin m) (Fin n) ℝ × Matrix (Fin n) (Fin n) ℝ, IsQRNonneg A.toMatrix p.1 p.2
  then (Value.ofMatrix h.choose.1, Value.ofMatrix h.choose.2) else (0, 0)

/-- What a symmetric eigendecomposition of `A` is: orthogonal `V`, eigenvalues in ascending
order, `A = V diag(w) Vᵀ`. -/
def IsEigh {n : ℕ} (A V : Matrix (Fin n) (Fin n) ℝ) (w : Fin n → ℝ) : Prop :=
  Vᵀ * V = 1 ∧ Monotone w ∧ A = V * Matrix.diagonal w * Vᵀ

open Classical in
/-- An eigendecomposition of `A` (exists when `A` is symmetric; `0` otherwise). -/
noncomputable def eighMeaning (n : ℕ) (A : Value [n, n]) : Value [n, n] × Value [n] :=
  if h : ∃ p : Matrix (Fin n) (Fin n) ℝ × (Fin n → ℝ), IsEigh A.toMatrix p.1 p.2
  then (Value.ofMatrix h.choose.1, Value.ofVec h.choose.2) else (0, 0)

end Axle
