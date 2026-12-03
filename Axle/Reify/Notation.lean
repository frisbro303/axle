import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.Analysis.Calculus.FDeriv.Equiv
import Mathlib.Data.Matrix.Mul
import Mathlib.Analysis.Calculus.FDeriv.Basic
import Axle.Tensor.Shape

/-! # Notation for numerical functions

Numerical functions are ordinary Mathlib functions of real numbers, vectors and matrices. This file
gives them a compact notation, in the style of SciLean:

* `ℝ^[n]` is `Fin n → ℝ`, `ℝ^[m, n]` is `Matrix (Fin m) (Fin n) ℝ`, and `ℝ^[a, b, …]` is
  `Fin a → ℝ^[b, …]`;
* `X[i, j]` is `X i j`, entry `i, j` of a matrix, and `T[i, j, k]` an entry of a tensor of higher
  rank (entry `i` of a vector is `x i`);
* `⊞ i => b` and `⊞ i j => b` build a vector and a matrix from their entries;
* `X * w` is a matrix times a vector, Mathlib's `X *ᵥ w`;
* `‖x‖₂²` is the squared Euclidean norm and `⟪x, y⟫` the dot product;
* `∇ f x` is the gradient of `f : ℝ^[n] → ℝ` at `x`.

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

/-- The gradient of a function of a tensor of shape `s`, read as Mathlib's types: at each position,
the derivative of `f` along the tensor that is `1` there and `0` elsewhere. -/
noncomputable def gradView {s : Shape} (f : View s → ℝ) (x : View s) : View s :=
  Value.view fun i => fderiv ℝ (fun w : Value s => f w.view) (Value.ofView x) (Pi.single i 1)

/-- The types of tensors of shape `s`: real numbers, matrices, and functions of `Fin n` to them,
such as vectors. Each is `View s`, by `toView` and `ofView`, which are the identity. -/
class HasShape (α : Type) (s : outParam Shape) where
  /-- A tensor as Mathlib's curried functions. -/
  toView : α → View s
  /-- Mathlib's curried functions as a tensor. -/
  ofView : View s → α

instance : HasShape ℝ [] := ⟨id, id⟩

instance {m n : ℕ} : HasShape (Matrix (Fin m) (Fin n) ℝ) [m, n] := ⟨id, id⟩

instance {n : ℕ} {α : Type} {s : Shape} [HasShape α s] : HasShape (Fin n → α) (n :: s) :=
  ⟨fun x i => HasShape.toView (x i), fun x i => HasShape.ofView (x i)⟩

/-- `∇ f x` is the gradient of `f` at `x`, for `x` a vector, a matrix or a tensor of any rank: at
each position, the derivative of `f` along the tensor that is `1` there and `0` elsewhere. Where `f`
is not differentiable, Mathlib's derivative, and so the gradient, is `0`. -/
noncomputable def nabla {α : Type} {s : Shape} [HasShape α s] (f : α → ℝ) (x : α) : α :=
  HasShape.ofView (gradView (fun v => f (HasShape.ofView v)) (HasShape.toView x))

@[inherit_doc nabla]
notation "∇" => nabla

/-- `‖x‖₂²` is the dot product of `x` with itself. -/
theorem normSq_eq {n : ℕ} (x : Fin n → ℝ) : ‖x‖₂² = x ⬝ᵥ x := rfl

/-- A vector value as a vector of Mathlib's, linearly. -/
private noncomputable def viewCLE (n : ℕ) : Value [n] ≃L[ℝ] (Fin n → ℝ) :=
  LinearEquiv.toContinuousLinearEquiv
    (LinearEquiv.funCongrLeft ℝ ℝ (Equiv.prodPUnit (Fin n)).symm)

/-- On vectors, `∇ f x` at `j` is the derivative of `f` along the unit vector `j`, as Mathlib
writes it. -/
theorem nabla_vector {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) :
    ∇ f x = fun j => fderiv ℝ f x (Pi.single j 1) := by
  funext j
  show fderiv ℝ (f ∘ viewCLE n) (Value.ofView (s := [n]) x) (Pi.single (j, ()) 1) =
    fderiv ℝ f x (Pi.single j 1)
  rw [ContinuousLinearEquiv.comp_right_fderiv]
  have hx : viewCLE n (Value.ofView (s := [n]) x) = x := rfl
  rw [hx]
  show fderiv ℝ f x (viewCLE n (Pi.single (j, ()) 1)) = _
  congr 1
  funext k
  show (Pi.single (j, ()) (1 : ℝ) : Value [n]) (k, ()) = (Pi.single j (1 : ℝ) : Fin n → ℝ) k
  by_cases hk : k = j
  · subst hk
    rw [Pi.single_eq_same]
    exact Pi.single_eq_same (M := fun _ : Fin n × Unit => ℝ) (k, ()) 1
  · rw [Pi.single_eq_of_ne hk]
    exact Pi.single_eq_of_ne (show ((k, ()) : Fin n × Unit) ≠ (j, ()) from
      fun h => hk (congrArg Prod.fst h)) 1

/-- The derivative of a function of tensors of shape `s` to tensors of shape `t`, read as Mathlib's
types, at `x` along `v`. -/
noncomputable def jvpView {s t : Shape} (f : View s → View t) (x v : View s) : View t :=
  Value.view (fderiv ℝ (fun w : Value s => Value.ofView (f w.view)) (Value.ofView x) (Value.ofView v))

/-- `jvp f x v` is the derivative of `f` at `x` along `v`, Mathlib's `fderiv ℝ f x v`, for `x`, `v`
and `f x` tensors of any shape, real numbers, vectors, matrices or tensors of higher rank. Where `f`
is not differentiable, Mathlib's derivative, and so this, is `0`. -/
noncomputable def jvp {α β : Type} {s t : Shape} [HasShape α s] [HasShape β t] (f : α → β)
    (x v : α) : β :=
  HasShape.ofView (jvpView (fun w => HasShape.toView (f (HasShape.ofView w))) (HasShape.toView x)
    (HasShape.toView v))

/-- On vectors, `jvp f x v` is Mathlib's `fderiv ℝ f x v`. -/
theorem jvp_vector {m n : ℕ} (f : (Fin n → ℝ) → (Fin m → ℝ)) (x v : Fin n → ℝ) :
    jvp f x v = fderiv ℝ f x v := by
  show Value.view (fderiv ℝ ((viewCLE m).symm ∘ f ∘ viewCLE n) (Value.ofView (s := [n]) x)
    (Value.ofView (s := [n]) v)) = _
  rw [ContinuousLinearEquiv.comp_fderiv, ContinuousLinearEquiv.comp_right_fderiv]
  rfl

/-- On a function of a vector to a number, `jvp f x v` is Mathlib's `fderiv ℝ f x v`. -/
theorem jvp_scalar {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x v : Fin n → ℝ) :
    jvp f x v = fderiv ℝ f x v := by
  show Value.view (s := []) (fderiv ℝ ((ContinuousLinearEquiv.funUnique Unit ℝ ℝ).symm ∘ f ∘ viewCLE n)
    (Value.ofView (s := [n]) x) (Value.ofView (s := [n]) v)) = _
  rw [ContinuousLinearEquiv.comp_fderiv, ContinuousLinearEquiv.comp_right_fderiv]
  rfl

end Axle
