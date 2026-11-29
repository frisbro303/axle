import Axle

/-! # Mathlib functions on XLA

Plain Mathlib functions of real numbers, vectors and matrices, compiled by `mjit` and run on XLA.
The reifier proves, for each, that the traced program it builds is the function, and Lean's kernel
checks the proof. -/

open Axle
open scoped Matrix

namespace Axle.Tests.Reify

noncomputable def defect (X : Matrix (Fin 4) (Fin 3) ℝ) : ℝ :=
  ∑ i, ∑ j, ((Xᵀ * X - 1 : Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2

noncomputable def affine (M : Matrix (Fin 2) (Fin 2) ℝ) (x b : Fin 2 → ℝ) : Fin 2 → ℝ :=
  M *ᵥ x + b

noncomputable def loss (w : Fin 2 → ℝ) (X : Matrix (Fin 3) (Fin 2) ℝ) (y : Fin 3 → ℝ) : ℝ :=
  let r := X *ᵥ w - y
  r ⬝ᵥ r

noncomputable def softSum (x : Fin 3 → ℝ) : ℝ := ∑ i, Real.exp (x i) / 2 + 0.5

noncomputable def outer (u : Fin 2 → ℝ) (v : Fin 3 → ℝ) : Matrix (Fin 2) (Fin 3) ℝ :=
  fun i j => u i * v j

noncomputable def sym (A : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  fun i j => (A i j + A j i) / 2

noncomputable def normSq (v : Fin 3 → ℝ) : ℝ := v ⬝ᵥ v

noncomputable def usesHelper (v : Fin 3 → ℝ) : ℝ := 2 * normSq v + normSq ((3 : ℝ) • v)

noncomputable def rowSums (A : Matrix (Fin 2) (Fin 3) ℝ) : Fin 2 → ℝ := fun i => ∑ j, A i j

/-- info: [123.000000] -/
#guard_msgs in #eval do IO.println (repr (← mjit defect (.fill 1)))

/-- info: [13.000000, 27.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← mjit affine (.ofList [1, 2, 3, 4]) (.ofList [1, 1]) (.ofList [10, 20])))

/-- info: [5.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← mjit loss (.ofList [1, 2]) (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 1, 1])))

/-- info: [6.053669] -/
#guard_msgs in #eval do
  IO.println (repr (← mjit (ft := .f64) softSum (.ofList [0, 1, 2])))

/-- info: [[3.000000, 4.000000, 5.000000], [6.000000, 8.000000, 10.000000]] -/
#guard_msgs in #eval do IO.println (repr (← mjit outer (.ofList [1, 2]) (.ofList [3, 4, 5])))

/-- info: [[1.000000, 2.500000], [2.500000, 4.000000]] -/
#guard_msgs in #eval do IO.println (repr (← mjit sym (.ofList [1, 2, 3, 4])))

/-- info: [154.000000] -/
#guard_msgs in #eval do IO.println (repr (← mjit usesHelper (.ofList [1, 2, 3])))

/-- info: [6.000000, 15.000000] -/
#guard_msgs in #eval do IO.println (repr (← mjit rowSums (.ofList [1, 2, 3, 4, 5, 6])))

end Axle.Tests.Reify
