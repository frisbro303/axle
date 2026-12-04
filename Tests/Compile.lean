import Axle

/-! # What `@[axle]` declares, and what it refuses

A function `@[axle]` cannot compile is still declared, as an ordinary Mathlib definition, and the
error names the term it cannot read, or the goal `positivity` could not prove. A theorem about a
function is plain Mathlib, and `f.hlo_eq` carries it over to the term that runs. -/

open Axle
open scoped Matrix

namespace Axle.Tests.Compile

/-- A loss. -/
@[axle] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ := ‖X * w - y‖₂²

/-- A theorem about `loss`, proven in Mathlib. -/
theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _

/-- It holds for the term of primitives that is lowered and run. -/
theorem hlo_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss.hlo X w y := by
  rw [loss.hlo_eq]; exact loss_nonneg X w y

/--
error: Axle cannot compile
  Real.log x

`@[axle]` compiles the constructs listed at https://frisbro303.github.io/axle/functions.html
-/
#guard_msgs in
/-- A function `@[axle]` does not compile. -/
@[axle] def logOf (x : ℝ) : ℝ := Real.log x

/-- It is still declared. -/
example : logOf 1 = Real.log 1 := rfl

/--
error: Axle compiles functions of real numbers, vectors, matrices and tensors whose sizes are numbers, not
  (n : ℕ) → (Fin n → ℝ) → ℝ

`@[axle]` compiles the constructs listed at https://frisbro303.github.io/axle/functions.html
-/
#guard_msgs in
/-- Sizes must be numbers. -/
@[axle] def sized (n : ℕ) (x : ℝ^[n]) : ℝ := ‖x‖₂²

/--
error: Axle cannot compile
  x i.castSucc

`@[axle]` compiles the constructs listed at https://frisbro303.github.io/axle/functions.html
-/
#guard_msgs in
/-- An entry at an index shifted. -/
@[axle] def shifted (x : ℝ^[3]) : ℝ^[2] := ⊞ i => x (i.castSucc)

/--
error: Axle differentiates `Real.sqrt x` and `|x|` where `x ≠ 0`, and `x / y` where `y ≠ 0`, and `positivity` did not prove
  x i ≠ 0

`@[axle]` compiles the constructs listed at https://frisbro303.github.io/axle/functions.html
-/
#guard_msgs in
/-- `Real.sqrt` inside `∇` where `positivity` cannot prove its argument is not zero. -/
@[axle] def gradSqrt (x : ℝ^[2]) : ℝ^[2] := ∇ (fun x => ∑ i, Real.sqrt (x i)) x

end Axle.Tests.Compile
