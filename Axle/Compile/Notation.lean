import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic.Positivity
import Axle.Trusted.Lower

/-! # Notation for numerical functions

Numerical functions are ordinary Mathlib functions of real numbers, vectors and matrices. This file
gives them a compact notation, in the style of SciLean:

* `ℝ^[n]` is `Fin n → ℝ`, `ℝ^[m, n]` is `Matrix (Fin m) (Fin n) ℝ`, and `ℝ^[a, b, …]` is
  `Fin a → ℝ^[b, …]`;
* `X[i, j]` is `X i j`, entry `i, j` of a matrix, and `T[i, j, k]` an entry of a tensor of higher
  rank (entry `i` of a vector is `x i`);
* `⊞ i => b` and `⊞ i j => b` build a vector and a matrix from their entries;
* `X * w` is a matrix times a vector, Mathlib's `X *ᵥ w`;
* `‖x‖₂²` is the squared Euclidean norm and `⟪x, y⟫` the dot product.

Everything is notation for Mathlib's own types and operations, so theorems about these functions
are plain Mathlib. -/

namespace Axle

/-- `ℝ^[n]` is `Fin n → ℝ`, `ℝ^[m, n]` is `Matrix (Fin m) (Fin n) ℝ`, and `ℝ^[a, b, …]` is
`Fin a → ℝ^[b, …]`, so that the last two dimensions of a tensor form matrices. -/
syntax:max (name := arrayType) term noWs "^[" term,+ "]" : term

macro_rules (kind := arrayType)
  | `($Reified^[$n]) => `(Fin $n → $Reified)
  | `($Reified^[$m, $n]) => `(Matrix (Fin $m) (Fin $n) $Reified)
  | `($Reified^[$a, $b, $ds,*]) => `(Fin $a → $Reified^[$b, $ds,*])

/-- `X[i, j]` is entry `i, j` of a matrix. -/
syntax:max (name := matrixEntry) term noWs "[" term ", " term "]" : term

macro_rules (kind := matrixEntry)
  | `($X[$i, $j]) => `(($X : Matrix _ _ _) $i $j)

/-- `T[i, j, k, …]` is an entry of a tensor of rank three or more. -/
syntax:max (name := tensorEntry) term noWs "[" term ", " term ", " term,+ "]" : term

macro_rules (kind := tensorEntry)
  | `($T[$i, $j, $ks,*]) => `($T $i $j $ks*)

/-- `⊞ i => b` is the vector with entry `b` at `i`, and `⊞ i j => b` the matrix. -/
syntax (name := build) "⊞ " ident+ " => " term : term

macro_rules (kind := build)
  | `(⊞ $is* => $b) => `(fun $is* => $b)

/-- The squared Euclidean norm of a vector, `x ⬝ᵥ x`, written `‖x‖₂²`. -/
def normSq {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  let y := x
  y ⬝ᵥ y

@[inherit_doc normSq]
syntax:max (name := normSqStx) "‖" term "‖₂²" : term

macro_rules (kind := normSqStx)
  | `(‖$x‖₂²) => `(normSq $x)

/-- `⟪x, y⟫`: the dot product of two vectors. -/
scoped notation "⟪" x ", " y "⟫" => dotProduct x y

/-- A matrix times a vector, as in NumPy: `X * w` is Mathlib's `X *ᵥ w`. -/
instance {m n : ℕ} : HMul (Matrix (Fin m) (Fin n) ℝ) (Fin n → ℝ) (Fin m → ℝ) :=
  ⟨Matrix.mulVec⟩

/-- `X * w` is Mathlib's matrix–vector product. -/
theorem mulVec_eq {m n : ℕ} (X : Matrix (Fin m) (Fin n) ℝ) (w : Fin n → ℝ) :
    X * w = X.mulVec w := rfl

/-- `‖x‖₂²` is the dot product of `x` with itself. -/
theorem normSq_eq {n : ℕ} (x : Fin n → ℝ) : ‖x‖₂² = x ⬝ᵥ x := rfl

/-- `‖x‖₂²` is nonnegative. -/
private theorem normSq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ normSq x := by
  simp only [normSq, dotProduct]
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

open Lean Meta Mathlib.Meta.Positivity Qq in
/-- `positivity` knows that `‖x‖₂²` is nonnegative. -/
@[positivity Axle.normSq _]
private meta def evalNormSq : PositivityExt where eval {u α} _ pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(@Axle.normSq $n $x) =>
    assertInstancesCommute
    pure (.nonnegative q(Axle.normSq_nonneg $x))
  | _, _, _ => throwError "not ‖x‖₂²"

/-- `⟪x, x⟫` is nonnegative. -/
private theorem dotSelf_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ x ⬝ᵥ x := normSq_nonneg x

open Lean Meta Mathlib.Meta.Positivity Qq in
/-- `positivity` knows that `⟪x, x⟫` is nonnegative, as gradients of `‖x‖₂²` write it. -/
@[positivity dotProduct _ _]
private meta def evalDotSelf : PositivityExt where eval {u α} _ pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α with
  | 0, ~q(ℝ) =>
    let_expr dotProduct _ _ _ _ _ x y := e | throwError "not a dot product"
    unless ← isDefEq x y do throwError "not ⟪x, x⟫"
    let pf : Q(0 ≤ $e) ← mkAppM ``dotSelf_nonneg #[x]
    pure (.nonnegative pf)
  | _, _ => throwError "not ⟪x, x⟫"

end Axle
