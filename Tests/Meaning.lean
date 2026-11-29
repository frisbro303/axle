import Tests.Ops

/-! # What programs compute, proven with Mathlib

A program at `A := Value` is the mathematics it computes. Each example states, in Mathlib's terms,
what a program of `Tests.Ops` computes, and proves it with `simp`. The link to what runs holds by
`rfl` for each program: the traced program means the program itself (`meaning f = f`), and the
compiler preserves meaning (`compileFn_computes`). The last check fails the build if that theorem
depends on anything but Lean's standard axioms. -/

open Axle Arr
open scoped Matrix

namespace Axle.Tests

example (M : Value [2, 2]) (x b : Value [2]) :
    (affine M x b).toVec = M.toMatrix *ᵥ x.toVec + b.toVec := by
  simp [affine]

example (a : Value [2, 3]) (b : Value [3, 4]) : (opMatmul a b).toMatrix = a.toMatrix * b.toMatrix := by
  simp [opMatmul]

example (v w : Value [3]) : (opDot v w).toReal = v.toVec ⬝ᵥ w.toVec := by
  simp [opDot]

example (a : Value [2, 3]) : (opTranspose a).toMatrix = a.toMatrixᵀ := by
  simp [opTranspose]

example : (opEye : Value [2, 2]).toMatrix = 1 := by
  simp [opEye]

example (c : Value []) (v : Value [2]) : (opScale c v).toVec = c.toReal • v.toVec := by
  ext i
  simp [opScale, Value.toReal]

/-- How far the columns of `X` are from orthonormal, with `XᵀX - I` computed once. -/
def defect {A : Shape → Type} [ArrayOps A] (X : A [4, 3]) : A [] :=
  share (matmul (transpose X) X - eye 3) fun G => sum (G * G)

theorem defect_formula (X : Value [4, 3]) :
    (defect X).toReal =
      ∑ i, ∑ j, ((X.toMatrixᵀ * X.toMatrix - 1 : Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2 := by
  simp [defect, Index.sum_matrix, sq]

theorem defect_nonneg (X : Value [4, 3]) : 0 ≤ (defect X).toReal := by
  rw [defect_formula]
  positivity

/-- A loop is a `Fin.foldl`; here, three steps. -/
example (X : Value [3, 2]) : (rowSum X).toVec = X.toMatrix 0 + X.toMatrix 1 + X.toMatrix 2 := by
  simp [rowSum, Fin.foldl_succ_last]

/-- A loop of a thousand steps. -/
def euler {A : Shape → Type} [ArrayOps A] (M : A [2, 2]) (x₀ : A [2]) : A [2] :=
  loop 1000 x₀ fun _ x => x + (0.01 : A []) • mulVec M x

/-! What is traced is the program itself, by `rfl`, for programs with operations, sharing and
loops. -/

example (X : Value [4, 3]) : meaning (defect (A := Tracer)) X = defect X := rfl
example (M : Value [2, 2]) (x b : Value [2]) : meaning (affine (A := Tracer)) M x b = affine M x b :=
  rfl
example (X : Value [3, 2]) : meaning (rowSum (A := Tracer)) X = rowSum X := rfl
example (M : Value [2, 2]) (x : Value [2]) : meaning (euler (A := Tracer)) M x = euler M x := rfl
example (v : Value [3]) : meaning (shared (A := Tracer)) v = shared v := rfl

/-- Every program `jit` runs is checked to be faithful in this way. -/
example : Faithful @defect := ⟨_, rfl, HEq.rfl⟩

/-- So the StableHLO `jit defect` runs computes `defect` on exact values. -/
example (xs : Values [[4, 3]]) (p : StableHLO.Prog [StableHLO.ty .f32 [4, 3]] [StableHLO.ty .f32 []])
    (h : compileFn .f32 (defect (A := Tracer)) = some p) :
    p.meaning (toVals .f32 xs) = StableHLO.Vals.single (ValueFn.uncurry [[4, 3]] defect xs) :=
  compileFn_computes .f32 defect defect rfl h _

end Axle.Tests

/-- info: 'Axle.compileFn_computes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Axle.compileFn_computes

/-- info: 'Axle.jit_computes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Axle.jit_computes
