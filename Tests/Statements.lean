import Tests.Run

/-! # The guarantees say what they say

Pins the exact statements of what makes what runs compute the function, and the definitions they
are about, so that none of them can be weakened, or redefined, without this file changing with it,
in a commit that says why (`CONTRIBUTING.md`). A proof that no longer goes through must be fixed,
not the statement made easier.

* The theorem `@[axle]` declares for a function (here `loss.hlo_eq`): the term of primitives that is
  lowered and run is the function. What runs computes that term is the assumption
  (`Axle/Trusted/Lower.lean`).
* What `∇` means: `dot_nabla`, its dot product with each direction is Mathlib's derivative along it,
  for the dot products `dot_real`, `dot_pi` and `dot_matrix`, which determine it; and on vectors,
  `nabla_vector`.

It also checks that every theorem `@[axle]` declared in `Tests/Run.lean` depends on Lean's standard
axioms only, as the trust checks do for the library (`Tests/Trust.lean`). -/

/-- info: Axle.Tests.loss.hlo_eq : Axle.Tests.loss.hlo = Axle.Tests.loss -/
#guard_msgs in #check Axle.Tests.loss.hlo_eq

/--
info: Axle.dot_nabla {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Axle.Dot W] (f : W → ℝ) (x v : W) :
  Axle.Dot.dot v (∇ f x) = (fderiv ℝ f x) v
-/
#guard_msgs in #check Axle.dot_nabla

/-- info: Axle.dot_real (a b : ℝ) : Axle.Dot.dot a b = a * b -/
#guard_msgs in #check Axle.dot_real

/--
info: Axle.dot_pi {n : ℕ} {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [Axle.Dot E] (a b : Fin n → E) :
  Axle.Dot.dot a b = ∑ i, Axle.Dot.dot (a i) (b i)
-/
#guard_msgs in #check Axle.dot_pi

/--
info: Axle.dot_matrix {m n : ℕ} (a b : Matrix (Fin m) (Fin n) ℝ) : Axle.Dot.dot a b = ∑ i, Axle.Dot.dot (a i) (b i)
-/
#guard_msgs in #check Axle.dot_matrix

/--
info: Axle.nabla_vector {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) : ∇ f x = fun j => (fderiv ℝ f x) (Pi.single j 1)
-/
#guard_msgs in #check Axle.nabla_vector

open Lean in
/-- How many theorems `@[axle]` declared in `Tests/Run.lean`, and those that depend on more than
Lean's standard axioms. -/
def Axle.Tests.beyondStandard : CoreM (Nat × List Name) := do
  let mut count := 0
  let mut bad := #[]
  for (n, _) in (← getEnv).constants.map₁.toList do
    unless n matches .str _ "hlo_eq" && (`Axle.Tests).isPrefixOf n do continue
    count := count + 1
    unless (← collectAxioms n).all ([``propext, ``Classical.choice, ``Quot.sound].contains ·) do
      bad := bad.push n
  return (count, bad.toList)

/-- info: (19, []) -/
#guard_msgs in #eval Axle.Tests.beyondStandard
