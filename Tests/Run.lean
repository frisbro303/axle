import Axle

/-! # Running on XLA

Functions marked `@[axle]`, run on XLA through PJRT, with their results checked against what the
function computes, worked out by hand. Together they use every primitive
(`Axle/Trusted/Primitives.lean`), which the build checks (`unused`), so this tests the assumption
that each lowers to a StableHLO operation that computes it. Every input and result is a small
integer or a short binary fraction, or is rounded to six digits, so the results are exact. -/

open Axle
open scoped Matrix

namespace Axle.Tests

/-- A matrix times a vector, minus a vector, squared: `mulVec`, `subtract`, `dot`. -/
@[axle] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ := ‖X * w - y‖₂²

/-- info: [5.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← loss.run (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2]) (.ofList [1, 1, 1])))

/-- How far columns are from orthonormal: `transpose`, `matmul`, `eye`, `square`, `reduce`. -/
@[axle] def defect (X : ℝ^[4, 3]) : ℝ := ∑ i, ∑ j, (Xᵀ * X - 1)[i, j] ^ 2

/-- info: [123.000000] -/
#guard_msgs in #eval do
  let X : Tensor [4, 3] := .fill 1
  IO.println (repr (← defect.run X))

/-- An outer product plus a constant: `broadcast`, `transpose`, `multiply`, `add`, `constant`. -/
@[axle] def outer (x : ℝ^[2]) (y : ℝ^[3]) : ℝ^[3, 2] := ⊞ i j => y i * x j + 0.5

/-- info: [1.500000, 2.500000, 2.500000, 4.500000, 3.500000, 6.500000] -/
#guard_msgs in #eval do
  IO.println (repr (← outer.run (.ofList [1, 2]) (.ofList [1, 2, 3])))

/-- A batched product of matrices: `matmul` batched over `b`. -/
@[axle] def batched (A : ℝ^[2, 2, 2]) (B : ℝ^[2, 2, 2]) : ℝ^[2, 2, 2] := ⊞ b => A b * B b

/-- info: [1.000000, 2.000000, 3.000000, 4.000000, 2.000000, 0.000000, 2.000000, 0.000000] -/
#guard_msgs in #eval do
  let A : Tensor [2, 2, 2] := .ofList [1, 0, 0, 1, 1, 1, 1, 1]
  let B : Tensor [2, 2, 2] := .ofList [1, 2, 3, 4, 1, -1, 1, 1]
  IO.println (repr (← batched.run A B))

/-- Normalized exponentials, scaled: `exponential`, `reduce`, `divide`, `multiply`, a `let`. -/
@[axle] def soft (x : ℝ^[3]) (c : ℝ) : ℝ^[3] :=
  let e := ⊞ i => Real.exp (x i)
  (1 / ∑ i, e i) • e + c • x

/-- info: [0.333333, 0.333333, 0.333333] -/
#guard_msgs in #eval do
  IO.println (repr (← soft.run (.ofList [0, 0, 0]) (.fill 2)))

/-- Entrywise functions: `negate`, `abs`, `sqrt`, `subtract`. -/
@[axle] def entrywise (x : ℝ^[3]) : ℝ^[3] := ⊞ i => Real.sqrt |x i| - -x i

/-- info: [2.000000, -2.000000, 0.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← entrywise.run (.ofList [1, -4, 0])))

/-- In `f64`, a result `f32` would round. -/
@[axle] def tenth (x : ℝ) : ℝ := x * 0.1

/-- info: [0.300000] -/
#guard_msgs in #eval do
  IO.println (repr (← tenth.run (ft := .f64) (.fill 3)))

/-- A power, as `square` then `multiply`: `∑ i, x i ^ 3`. -/
@[axle] def cube (x : ℝ^[3]) : ℝ := ∑ i, x i ^ 3

/-- info: [20.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← cube.run (.ofList [1, -2, 3])))

/-- Powers entry by entry. -/
@[axle] def powers (x : ℝ^[3]) : ℝ^[3] := ⊞ i => (x i + 1) ^ 3

/-- info: [1.000000, 8.000000, 0.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← powers.run (.ofList [0, 1, -1])))

/-! ## Gradients -/

/-- The power rule: `∇` of `∑ i, x i ^ 3` is `3 x i ^ 2`. -/
@[axle] def gradCube (x : ℝ^[3]) : ℝ^[3] := ∇ (fun x => ∑ i, x i ^ 3) x

/-- info: [3.000000, 12.000000, 27.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← gradCube.run (.ofList [1, -2, 3])))

/-- The derivative of `x ^ 5 - 2 x ^ 4` is `5 x ^ 4 - 8 x ^ 3`, at `2` `16`. -/
@[axle] def gradFifth (x : ℝ) : ℝ := ∇ (fun x => x ^ 5 - 2 * x ^ 4) x

/-- info: [16.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← gradFifth.run (.fill 2)))

/-- One step of gradient descent on least squares: `∇` of `‖X * w - y‖₂²` is `2 Xᵀ (X w - y)`. -/
@[axle] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.25 : ℝ) • ∇ (fun w => ‖X * w - y‖₂²) w

/-- info: [1.000000, 2.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← descend.run (.ofList [1, 0, 0, 1, 0, 0]) (.ofList [2, 3]) (.ofList [0, 1, 0])))

/-- `∇` of a sum of exponentials is the exponentials. -/
@[axle] def gradExp (x : ℝ^[3]) : ℝ^[3] := ∇ (fun x => ∑ i, Real.exp (x i)) x

/-- info: [1.000000, 1.000000, 1.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← gradExp.run (.ofList [0, 0, 0])))

/-- `∇` with respect to a matrix: of `‖W * x‖₂²` is `2 (W x) xᵀ`. -/
@[axle] def gradW (W : ℝ^[2, 2]) (x : ℝ^[2]) : ℝ^[2, 2] := ∇ (fun W => ‖W * x‖₂²) W

/-- info: [2.000000, 4.000000, 0.000000, 0.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← gradW.run (.ofList [1, 0, 0, 0]) (.ofList [1, 2])))

/-- `positivity` proves the square root is differentiable: `∇` of `√(‖x‖₂² + 1)` is
`x / √(‖x‖₂² + 1)`. -/
@[axle] def gradNorm (x : ℝ^[2]) : ℝ^[2] := ∇ (fun x => Real.sqrt (‖x‖₂² + 1)) x

/-- info: [0.666667, 0.666667] -/
#guard_msgs in #eval do
  IO.println (repr (← gradNorm.run (.ofList [2, 2])))

/-- `positivity` proves the divisor is not zero: `∇` of `eᵃ / (1 + eᵃ)` is `eᵃ / (1 + eᵃ)²`. -/
@[axle] def gradDiv (a : ℝ) : ℝ := ∇ (fun a => Real.exp a / (1 + Real.exp a)) a

/-- info: [0.250000] -/
#guard_msgs in #eval do
  IO.println (repr (← gradDiv.run (.fill 0)))

/-- `positivity` proves `|·|` is differentiable: `∇` of `∑ i, |x i ^ 2 + 1|` is `2 x`. -/
@[axle] def gradAbs (x : ℝ^[2]) : ℝ^[2] := ∇ (fun x => ∑ i, |x i ^ 2 + 1|) x

/-- info: [2.000000, -4.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← gradAbs.run (.ofList [1, -2])))

/-- A product of numbers inside `∇`: of `⟪w, w⟫ * 2` is `4 w`. -/
@[axle] def gradScale (w : ℝ^[3]) : ℝ^[3] := ∇ (fun w => ⟪w, w⟫ * 2) w

/-- info: [4.000000, -8.000000, 0.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← gradScale.run (.ofList [1, -2, 0])))

/-- A product of matrices: `∇` of `∑ i j, (A * B)[i, j]` in `A` is `1 Bᵀ`. -/
@[axle] def gradMul (A B : ℝ^[2, 2]) : ℝ^[2, 2] := ∇ (fun A => ∑ i, ∑ j, (A * B)[i, j]) A

/-- info: [3.000000, 7.000000, 3.000000, 7.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← gradMul.run (.fill 0) (.ofList [1, 2, 3, 4])))

/-! ## Derivatives of derivatives -/

/-- A Hessian times a vector: of `∑ i, exp (x i)` it is `exp (x i) * v i`. -/
@[axle] def hvpExp (x v : ℝ^[3]) : ℝ^[3] := ∇ (fun x => ⟪∇ (fun x => ∑ i, Real.exp (x i)) x, v⟫) x

/-- info: [1.000000, 2.000000, -3.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← hvpExp.run (.fill 0) (.ofList [1, 2, -3])))

/-- The Hessian of least squares is `2 XᵀX`, here `[[4, 2], [2, 4]]`. -/
@[axle] def hvpLsq (X : ℝ^[3, 2]) (y : ℝ^[3]) (w v : ℝ^[2]) : ℝ^[2] :=
  ∇ (fun w => ⟪∇ (fun w => ‖X * w - y‖₂²) w, v⟫) w

/-- info: [4.000000, 2.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← hvpLsq.run (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2, 3]) (.ofList [5, 7])
    (.ofList [1, 0])))

/-- The Hessian of `√(‖x‖₂² + 1)` is `I / s - x xᵀ / s³`, with `s = 3` at `x = (2, 2)`, so along
`(1, 0)` it is `(5/27, -4/27)`. -/
@[axle] def hvpNorm (x v : ℝ^[2]) : ℝ^[2] :=
  ∇ (fun x => ⟪∇ (fun x => Real.sqrt (‖x‖₂² + 1)) x, v⟫) x

/-- info: [0.185185, -0.148148] -/
#guard_msgs in #eval do
  IO.println (repr (← hvpNorm.run (.ofList [2, 2]) (.ofList [1, 0])))

/-- A third derivative: of `exp (x²)` it is `(12 x + 8 x³) exp (x²)`, at `1/2` `7 e^(1/4)`. -/
@[axle] def third (x : ℝ) : ℝ := ∇ (fun x => ∇ (fun x => ∇ (fun x => Real.exp (x ^ 2)) x) x) x

/-- info: [8.988178] -/
#guard_msgs in #eval do
  IO.println (repr (← third.run (.fill 0.5)))

/-- The second derivative of `x ^ 4` is `12 x ^ 2`, at `3` `108`. -/
@[axle] def secondQuartic (x : ℝ) : ℝ := ∇ (fun x => ∇ (fun x => x ^ 4) x) x

/-- info: [108.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← secondQuartic.run (.fill 3)))

/-! ## Every primitive is run -/

open Lean Meta

/-- The primitives: the definitions of `Axle/Trusted/Primitives.lean` whose docstring names a
StableHLO operation. -/
def primitives : MetaM (List Name) := do
  let env ← getEnv
  let mut out := #[]
  for (n, _) in env.constants.map₁.toList do
    let some i := env.getModuleIdxFor? n | continue
    unless env.header.moduleNames[i.toNat]! == `Axle.Trusted.Primitives do continue
    if let some d ← findDocString? env n then
      if d.startsWith "`stablehlo." then out := out.push n
  return (out.qsort (·.toString < ·.toString)).toList

/-- The primitives that no function of this file reads as (`f.hlo`). -/
def unused : MetaM (List Name) := do
  let env ← getEnv
  let mut used : NameSet := {}
  for (n, ci) in env.constants.map₂.toList do
    if n matches .str _ "hlo" then
      if let some v := ci.value? then
        used := v.getUsedConstants.foldl (·.insert ·) used
  return (← primitives).filter (!used.contains ·)

/--
info: [`Axle.HLO.abs, `Axle.HLO.add, `Axle.HLO.broadcast, `Axle.HLO.constant, `Axle.HLO.divide, `Axle.HLO.dot,
  `Axle.HLO.exponential, `Axle.HLO.eye, `Axle.HLO.matmul, `Axle.HLO.mulVec, `Axle.HLO.multiply, `Axle.HLO.negate,
  `Axle.HLO.reduce, `Axle.HLO.sqrt, `Axle.HLO.square, `Axle.HLO.subtract, `Axle.HLO.transpose]
-/
#guard_msgs in #eval primitives

/-- info: [] -/
#guard_msgs in #eval unused

end Axle.Tests
