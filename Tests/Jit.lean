import Axle

/-! # Mathlib functions on XLA

Functions of real numbers, vectors and matrices, declared with `@[jit]` and run on XLA. For each,
`@[jit]` builds the program and the theorem that it computes the function, which Lean's
kernel checks. -/

open Axle
open scoped Matrix

namespace Axle.Tests.Jit

/-- How far the columns of `X` are from orthonormal. -/
@[jit] def defect (X : ℝ^[4, 3]) : ℝ := ∑ i, ∑ j, (Xᵀ * X - 1)[i, j] ^ 2

@[jit] def affine (M : ℝ^[2, 2]) (x b : ℝ^[2]) : ℝ^[2] := M * x + b

/-- The squared residual of a linear fit. -/
@[jit] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ := ‖X * w - y‖₂²

@[jit] def softSum (x : ℝ^[3]) : ℝ := ∑ i, Real.exp (x i) / 2 + 0.5

@[jit] def outer (u : ℝ^[2]) (v : ℝ^[3]) : ℝ^[2, 3] := ⊞ i j => u i * v j

@[jit] def sym (A : ℝ^[2, 2]) : ℝ^[2, 2] := ⊞ i j => (A[i, j] + A[j, i]) / 2

/-- A helper, unfolded where it is used. -/
noncomputable def sq (v : ℝ^[3]) : ℝ := ⟪v, v⟫

@[jit] def usesHelper (v : ℝ^[3]) : ℝ := 2 * sq v + sq ((3 : ℝ) • v)

@[jit] def rowSums (A : ℝ^[2, 3]) : ℝ^[2] := ⊞ i => ∑ j, A[i, j]

@[jit] def shared (X : ℝ^[3, 2]) (w : ℝ^[2]) : ℝ :=
  let r := X * w
  ⟪r, r⟫ + ∑ i, r i

/-- info: [123.000000] -/
#guard_msgs in #eval do IO.println (repr (← defect.run (.fill 1)))

/-- info: [13.000000, 27.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← affine.run (.ofList [1, 2, 3, 4]) (.ofList [1, 1]) (.ofList [10, 20])))

/-- info: [5.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← loss.run (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2]) (.ofList [1, 1, 1])))

/-- info: [6.053669] -/
#guard_msgs in #eval do
  IO.println (repr (← softSum.run (ft := .f64) (.ofList [0, 1, 2])))

/-- info: [[3.000000, 4.000000, 5.000000], [6.000000, 8.000000, 10.000000]] -/
#guard_msgs in #eval do IO.println (repr (← outer.run (.ofList [1, 2]) (.ofList [3, 4, 5])))

/-- info: [[1.000000, 2.500000], [2.500000, 4.000000]] -/
#guard_msgs in #eval do IO.println (repr (← sym.run (.ofList [1, 2, 3, 4])))

/-- info: [154.000000] -/
#guard_msgs in #eval do IO.println (repr (← usesHelper.run (.ofList [1, 2, 3])))

/-- info: [6.000000, 15.000000] -/
#guard_msgs in #eval do IO.println (repr (← rowSums.run (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [20.000000] -/
#guard_msgs in #eval do IO.println (repr (← shared.run (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2])))

/-! Gradients: `∇ f x` compiles to the backward pass, proven to compute Mathlib's derivative. -/

@[jit] def dloss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] := ∇ (fun w => loss X w y) w

@[jit] def dsum (x : ℝ^[3]) : ℝ^[3] := ∇ (fun x => ∑ i, (Real.exp (x i) / 2 + x i ^ 2)) x

/-! Second derivatives: a gradient or a derivative along a direction, itself differentiated. Its
function's operations must be smooth, so `Real.sqrt x` needs `0 < x`, which
`positivity` proves here. Both ways to a Hessian times a vector agree. -/

@[jit] def hvp (x v : ℝ^[3]) : ℝ^[3] :=
  jvp (fun x => ∇ (fun x => ∑ i, Real.exp (x i)) x) x v

@[jit] def hvp' (x v : ℝ^[3]) : ℝ^[3] :=
  ∇ (fun x => ⟪∇ (fun x => ∑ i, Real.exp (x i)) x, v⟫) x

@[jit] def hvpNorm (x v : ℝ^[3]) : ℝ^[3] :=
  jvp (fun x => ∇ (fun x => Real.sqrt (‖x‖₂² + 1)) x) x v

/-- info: [1.000000, 2.718282, 7.389056] -/
#guard_msgs in #eval do IO.println (repr (← hvp.run (ft := .f64) (.ofList [0, 1, 2]) (.ofList [1, 1, 1])))

/-- info: [1.000000, 2.718282, 7.389056] -/
#guard_msgs in #eval do IO.println (repr (← hvp'.run (ft := .f64) (.ofList [0, 1, 2]) (.ofList [1, 1, 1])))

/-- info: [0.408248, 0.204124, -0.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← hvpNorm.run (ft := .f64) (.ofList [0, 1, 2]) (.ofList [1, 1, 1])))

/-! Several results, one program: a tuple of tensors, with the `let`s in front of it computed once
for all of them. -/

@[jit] def lossAndGrad (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ × ℝ^[2] :=
  let r := X * w - y
  (⟪r, r⟫, ∇ (fun w => loss X w y) w)

/-- info: ([5.000000], [4.000000, 6.000000]) -/
#guard_msgs in #eval do
  IO.println (repr (← lossAndGrad.run (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2]) (.ofList [1, 1, 1])))

/-! Forward mode: `jvp f x v` is Mathlib's derivative of `f` at `x` along `v`, compiled to the tangent
of `f`'s program, proven to compute it. -/

@[jit] def dLinear (X : ℝ^[3, 2]) (w v : ℝ^[2]) : ℝ^[3] := jvp (fun w => X * w) w v

@[jit] def dExp (x v : ℝ^[3]) : ℝ^[3] := jvp (fun x => ⊞ i => Real.exp (x i)) x v

@[jit] def dSoft (x v : ℝ^[3]) : ℝ^[3] := jvp (fun x => ⊞ i => Real.sqrt (x i ^ 2 + 1)) x v

@[jit] def dLossAlong (X : ℝ^[3, 2]) (w v : ℝ^[2]) (y : ℝ^[3]) : ℝ := jvp (fun w => loss X w y) w v

/-- info: [1.000000, 2.000000, 3.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← dLinear.run (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2]) (.ofList [1, 2])))

/-- info: [1.000000, 2.718282, 7.389056] -/
#guard_msgs in #eval do
  IO.println (repr (← dExp.run (ft := .f64) (.ofList [0, 1, 2]) (.ofList [1, 1, 1])))

/-- info: [0.000000, 0.707107, 0.894427] -/
#guard_msgs in #eval do
  IO.println (repr (← dSoft.run (ft := .f64) (.ofList [0, 1, 2]) (.ofList [1, 1, 1])))

/-! Along `v`, the derivative of `loss` is its gradient, `[4, 6]`, paired with `v`. -/

/-- info: [10.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← dLossAlong.run (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2]) (.ofList [1, 1])
    (.ofList [1, 1, 1])))

/-- A step of gradient descent. -/
@[jit] def step (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

/-- info: [4.000000, 6.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← dloss.run (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2]) (.ofList [1, 1, 1])))

/-- info: [0.500000, 3.359141, 7.694528] -/
#guard_msgs in #eval do IO.println (repr (← dsum.run (ft := .f64) (.ofList [0, 1, 2])))

/-- info: [0.600000, 1.400000] -/
#guard_msgs in #eval do
  IO.println (repr (← step.run (ft := .f64) (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2])
    (.ofList [1, 1, 1])))

/-! `|x|` and `Real.sqrt x` are differentiated where `x ≠ 0`, and `x / y` where `y ≠ 0`, which
`positivity` proves here, for `‖x‖₂² + 1` and `1 + Real.exp (x i)`. -/

@[jit] def dnorm (x : ℝ^[3]) : ℝ^[3] := ∇ (fun x => Real.sqrt (‖x‖₂² + 1)) x

@[jit] def dsigmoid (x : ℝ^[3]) : ℝ^[3] :=
  ∇ (fun x => ∑ i, Real.exp (x i) / (1 + Real.exp (x i))) x

/-- info: [0.000000, 0.408248, 0.816497] -/
#guard_msgs in #eval do IO.println (repr (← dnorm.run (ft := .f64) (.ofList [0, 1, 2])))

/-- info: [0.250000, 0.196612, 0.104994] -/
#guard_msgs in #eval do IO.println (repr (← dsigmoid.run (ft := .f64) (.ofList [0, 1, 2])))

/-! Where `positivity` does not prove it, `differentiable_by` does. -/

@[jit] def dshifted (x : ℝ^[3]) : ℝ^[3] :=
  ∇ (fun x => ∑ i, Real.sqrt (x i ^ 2 - 2 * x i + 2)) x
differentiable_by
  intro i
  exact ne_of_gt (by nlinarith [sq_nonneg (x i - 1)])

/-- info: [-0.707107, 0.000000, 0.707107] -/
#guard_msgs in #eval do IO.println (repr (← dshifted.run (ft := .f64) (.ofList [0, 1, 2])))

/-! `|x i|` can be zero, where it has no derivative, so its gradient is rejected. -/

/--
error: Axle differentiates `|x|` and `Real.sqrt x` where `x ≠ 0`, and `x / y` where `y ≠ 0`. For
  ∇ (fun x => ∑ i, |x i|) x
`positivity` did not prove
  ∀ (i : Fin 3), x i ≠ 0

Prove it with `differentiable_by` after the definition.

`@[jit]` compiles the constructs listed at https://frisbro303.github.io/axle/functions.html
-/
#guard_msgs in @[jit] def dabs (x : ℝ^[3]) : ℝ^[3] := ∇ (fun x => ∑ i, |x i|) x

/-! Division of whole tensors inside `∇` records its condition, as division of entries does. -/

/-- The gradient of `‖x / (1 + exp x)‖₂²`, dividing whole vectors. -/
@[jit] def dquot (x : ℝ^[2]) : ℝ^[2] := ∇ (fun x => ‖x / (⊞ i => 1 + Real.exp (x i))‖₂²) x

/-- info: [0.038905, 0.000000] -/
#guard_msgs in #eval do IO.println (repr (← dquot.run (ft := .f64) (.ofList [1, 0])))

/-! Derivatives of any order. Where a function's operations are smooth, its
derivatives' are too, so derivatives nest to any depth, under the same conditions as a second
derivative. -/

@[jit] def third (x : ℝ^[2]) : ℝ^[2] :=
  ∇ (fun x => ⟪∇ (fun x => ⟪∇ (fun x => ∑ i, Real.exp (x i)) x, x⟫) x, x⟫) x

@[jit] def thirdNorm (x v : ℝ^[3]) : ℝ^[3] :=
  jvp (fun x => jvp (fun x => ∇ (fun x => Real.sqrt (‖x‖₂² + 1)) x) x v) x v

@[jit] def fourth (x v : ℝ^[3]) : ℝ^[3] :=
  jvp (fun x => jvp (fun x => jvp (fun x => ∇ (fun x => ∑ i, Real.exp (x i)) x) x v) x v) x v

/-- info: [1.000000, 13.591409] -/
#guard_msgs in #eval do IO.println (repr (← third.run (ft := .f64) (.ofList [0, 1])))
/-- info: [-0.408248, -0.306186, -0.204124] -/
#guard_msgs in #eval do IO.println (repr (← thirdNorm.run (ft := .f64) (.ofList [0, 1, 2]) (.ofList [1, 1, 1])))
/-- info: [1.000000, 2.718282, 59.112449] -/
#guard_msgs in #eval do IO.println (repr (← fourth.run (ft := .f64) (.ofList [0, 1, 2]) (.ofList [1, 1, 2])))

/-! Loops are not differentiated through, by design, but a loop can take gradients. -/

/--
error: Axle does not differentiate through loops, by design:
  ∇ (fun x => normSq ((fun v => v + v)^[3] x)) x

`@[jit]` compiles the constructs listed at https://frisbro303.github.io/axle/functions.html
-/
#guard_msgs in @[jit] def dloop (x : ℝ^[2]) : ℝ^[2] := ∇ (fun x => ‖(fun v => v + v)^[3] x‖₂²) x

/-- A hundred steps of gradient descent on a least-squares loss, as one loop. -/
@[jit] def descendLoop (X : ℝ^[3, 2]) (y : ℝ^[3]) (w₀ : ℝ^[2]) : ℝ^[2] :=
  (fun w => w - (0.1 : ℝ) • ∇ (fun w => ‖X * w - y‖₂²) w)^[100] w₀

/-- info: [1.000000, 2.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← descendLoop.run (ft := .f64) (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2, 3])
    (.ofList [0, 0])))

/-! Errors. A term `@[jit]` does not compile is named, with where to read what it compiles. -/

/--
error: Axle cannot compile
  Real.log (x 0)

`@[jit]` compiles the constructs listed at https://frisbro303.github.io/axle/functions.html
-/
#guard_msgs in @[jit] def logFirst (x : ℝ^[3]) : ℝ := Real.log (x 0)

/-! A rule with a bug is reported as a bug in Axle, naming its lemma and the term, as soon as its
proof is built: here a proof that a constant is `1`, restated as one that it is `2`. -/

open Lean Meta Elab Term Axle.Reify in
/--
error: `@[jit]` failed to build the proof that the program is your function: the lemma `@number_one` proves a statement about another term than
  2

This is a bug in Axle, not in your definition. Please report it at https://github.com/frisbro303/axle/issues
-/
#guard_msgs in
#eval show TermElabM Unit from do
  let ρ ← elabTerm (← `((() : Axle.Env []))) none
  let e ← elabTerm (← `(Axle.Reify.number (Γ := []) 1)) none
  let pf ← elabTerm (← `(@Axle.Reify.number_one [] ())) none
  let X ← elabTerm (← `((2 : ℝ))) none
  discard <| ((restate [] e pf X).run { kinds := #[], ρ, leaves := #[] }).run' {}

/-! Loops: `f^[n] x` and `Fin.foldl`, each one StableHLO loop however many steps it takes. -/

/-- 1000 steps of Euler's method for `x' = M x`. -/
@[jit] def euler (M : ℝ^[2, 2]) (x₀ : ℝ^[2]) : ℝ^[2] :=
  (fun (x : ℝ^[2]) => x + (0.01 : ℝ) • (M * x))^[1000] x₀

/-- The sum of the rows of a matrix, one row per step. -/
@[jit] def rowSum (X : ℝ^[3, 2]) : ℝ^[2] := Fin.foldl 3 (fun x i => x + X i) 0

@[jit] def runningSum (t : ℝ^[5]) (x₀ : ℝ) : ℝ := Fin.foldl 5 (fun x i => x + t i) x₀

/-- info: [-0.882280, 0.571618] -/
#guard_msgs in #eval do
  IO.println (repr (← euler.run (ft := .f64) (.ofList [0, 1, -1, 0]) (.ofList [1, 0])))

/-- info: [9.000000, 12.000000] -/
#guard_msgs in #eval do IO.println (repr (← rowSum.run (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [15.000000] -/
#guard_msgs in #eval do IO.println (repr (← runningSum.run (.ofList [1, 2, 3, 4, 5]) (.ofList [0])))

theorem rowSum_eq (X : ℝ^[3, 2]) : rowSum X = X 0 + X 1 + X 2 := by
  simp [rowSum, Fin.foldl_succ_last]

/-! Tensors of any rank. -/

/-- Entrywise, at rank three. -/
@[jit] def cube (T : ℝ^[2, 2, 2]) : ℝ^[2, 2, 2] := ⊞ i j k => T[i, j, k] ^ 2 + 1

/-- A sum over the last two indices, for each first one. -/
@[jit] def frob (T : ℝ^[2, 3, 4]) : ℝ^[2] := ⊞ b => ∑ i, ∑ j, T[b, i, j] ^ 2

/-- A vector added along the last index. -/
@[jit] def addBias (T : ℝ^[2, 2, 3]) (v : ℝ^[3]) : ℝ^[2, 2, 3] := ⊞ b i j => T[b, i, j] + v j

@[jit] def scale3 (c : ℝ) (T : ℝ^[2, 1, 2]) : ℝ^[2, 1, 2] := c • T + T

@[jit] def rank4 (T : ℝ^[2, 2, 2, 2]) : ℝ := ∑ a, ∑ b, ∑ c, ∑ d, T[a, b, c, d]

/-- info: [2.000000, 5.000000, 10.000000, 17.000000, 26.000000, 37.000000, 50.000000, 65.000000] -/
#guard_msgs in #eval do IO.println (repr (← cube.run (.ofList [1, 2, 3, 4, 5, 6, 7, 8])))

/-- info: [12.000000, 48.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← frob.run (.ofFn fun i => if i.1.val = 0 then 1 else 2)))

/--
info: [1.000000, 2.000000, 3.000000, 2.000000, 3.000000, 4.000000, 3.000000, 4.000000, 5.000000, 4.000000, 5.000000, 6.000000]
-/
#guard_msgs in #eval do
  IO.println (repr (← addBias.run (.ofList [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]) (.ofList [1, 2, 3])))

/-- info: [3.000000, 6.000000, 9.000000, 12.000000] -/
#guard_msgs in #eval do IO.println (repr (← scale3.run (.ofList [2]) (.ofList [1, 2, 3, 4])))

/-- info: [136.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← rank4.run (.ofList (List.range 16 |>.map fun k => (k + 1).toFloat))))

/-! The value of `let` is computed once. -/
/--
info: func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<2xf32>) -> (tensor<f32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3xf32>
  %1 = stablehlo.dot_general %0, %0, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %3 = stablehlo.dot_general %0, %2, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  %4 = stablehlo.reshape %3 : (tensor<f32>) -> tensor<f32>
  %5 = stablehlo.add %1, %4 : tensor<f32>
  return %5 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (shared.stablehlo (ft := .f32))

/-- Theorems are about the function as written, in plain Mathlib. -/
theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg _

theorem sym_symm (A : ℝ^[2, 2]) : (sym A)ᵀ = sym A := by
  ext i j; simp [sym, add_comm]

/-! Batches. An operation on tensors that depend on the index of `⊞` is one batched operation. -/

/-- A matrix product for each `b`. -/
@[jit] def bmatmul (A : ℝ^[2, 2, 3]) (B : ℝ^[2, 3, 2]) : ℝ^[2, 2, 2] := ⊞ b => A b * B b

/-- A matrix times a vector for each `b`. -/
@[jit] def bmulvec (A : ℝ^[2, 2, 3]) (v : ℝ^[2, 3]) : ℝ^[2, 2] := ⊞ b => A b * v b

/-- A transpose for each `b`. -/
@[jit] def btrans (A : ℝ^[2, 2, 3]) : ℝ^[2, 3, 2] := ⊞ b => (A b)ᵀ

/-- A dot product for each `b`. -/
@[jit] def bdots (x y : ℝ^[3, 4]) : ℝ^[3] := ⊞ b => ⟪x b, y b⟫

/-- Entries of a matrix product for each `b`. -/
@[jit] def bentries (A : ℝ^[2, 2, 3]) (B : ℝ^[2, 3, 2]) : ℝ^[2, 2, 2] :=
  ⊞ b i j => (A b * B b) i j

/--
info: func.func @main(%arg0: tensor<2x2x3xf32>, %arg1: tensor<2x3x2xf32>) -> (tensor<2x2x2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x2x3xf32>, tensor<2x3x2xf32>) -> tensor<2x2x2xf32>
  return %0 : tensor<2x2x2xf32>
}
-/
#guard_msgs in #eval IO.println (bmatmul.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2x2x3xf32>) -> (tensor<2x3x2xf32>) {
  %0 = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<2x2x3xf32>) -> tensor<2x3x2xf32>
  return %0 : tensor<2x3x2xf32>
}
-/
#guard_msgs in #eval IO.println (btrans.stablehlo (ft := .f32))

/-- The entries of a batched product are the batched product itself. -/
example : bentries.program = bmatmul.program := rfl

/-- info: [4.000000, 5.000000, 10.000000, 11.000000, 2.000000, 3.000000, 4.000000, 5.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← bmatmul.run (.ofList [1, 2, 3, 4, 5, 6, 1, 0, 0, 0, 1, 0])
    (.ofList [1, 0, 0, 1, 1, 1, 2, 3, 4, 5, 6, 7])))

/-- info: [[6.000000, 15.000000], [2.000000, 3.000000]] -/
#guard_msgs in #eval do
  IO.println (repr (← bmulvec.run (.ofList [1, 2, 3, 4, 5, 6, 1, 0, 0, 0, 1, 0])
    (.ofList [1, 1, 1, 2, 3, 4])))

/--
info: [1.000000, 4.000000, 2.000000, 5.000000, 3.000000, 6.000000, 7.000000, 10.000000, 8.000000, 11.000000, 9.000000,
 12.000000]
-/
#guard_msgs in #eval do
  IO.println (repr (← btrans.run (.ofList [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])))

/-- info: [10.000000, 8.000000, 5.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← bdots.run (.ofList [1, 2, 3, 4, 1, 1, 1, 1, 0, 0, 0, 1])
    (.ofList [1, 1, 1, 1, 2, 2, 2, 2, 5, 5, 5, 5])))

/-! Index variables in any order. A permutation is a few transposes, and an index variable an
entry does not read is a dimension the tensor is repeated along. -/

/-- The dimensions of a tensor permuted. -/
@[jit] def permute (T : ℝ^[2, 3, 4]) : ℝ^[4, 2, 3] := ⊞ k i j => T[i, j, k]

/-- A matrix repeated along a middle dimension. -/
@[jit] def spread (M : ℝ^[2, 4]) : ℝ^[2, 3, 4] := ⊞ i _j k => M[i, k]

/--
info: func.func @main(%arg0: tensor<2x4xf32>) -> (tensor<2x3x4xf32>) {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<3x2x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 2, 0] : (tensor<3x2x4xf32>) -> tensor<2x4x3xf32>
  %2 = stablehlo.transpose %1, dims = [0, 2, 1] : (tensor<2x4x3xf32>) -> tensor<2x3x4xf32>
  return %2 : tensor<2x3x4xf32>
}
-/
#guard_msgs in #eval IO.println (spread.stablehlo (ft := .f32))

/--
info: [0.000000, 4.000000, 8.000000, 12.000000, 16.000000, 20.000000, 1.000000, 5.000000, 9.000000, 13.000000, 17.000000,
 21.000000, 2.000000, 6.000000, 10.000000, 14.000000, 18.000000, 22.000000, 3.000000, 7.000000, 11.000000, 15.000000,
 19.000000, 23.000000]
-/
#guard_msgs in #eval do
  IO.println (repr (← permute.run (.ofFn fun i => ((Index.equivFin _ i).val : ℕ).toFloat32)))

/--
info: [1.000000, 2.000000, 3.000000, 4.000000, 1.000000, 2.000000, 3.000000, 4.000000, 1.000000, 2.000000, 3.000000, 4.000000,
 5.000000, 6.000000, 7.000000, 8.000000, 5.000000, 6.000000, 7.000000, 8.000000, 5.000000, 6.000000, 7.000000, 8.000000]
-/
#guard_msgs in #eval do IO.println (repr (← spread.run (.ofList [1, 2, 3, 4, 5, 6, 7, 8])))

/-! Products with a transposed matrix contract its other dimension, and transpose nothing. -/

/-- `Aᵀ B`, `A Bᵀ`, `Aᵀ Cᵀ` and `Aᵀ v`. -/
@[jit] def transposedProducts (A B : ℝ^[3, 2]) (C : ℝ^[2, 3]) (v : ℝ^[3]) :
    ℝ^[2, 2] × ℝ^[3, 3] × ℝ^[2, 2] × ℝ^[2] :=
  (Aᵀ * B, A * Bᵀ, Aᵀ * Cᵀ, Aᵀ *ᵥ v)

#guard ((transposedProducts.stablehlo (ft := .f32)).splitOn "stablehlo.transpose").length == 1

/--
info: [[6.000000, 8.000000], [8.000000, 10.000000]]
[[1.000000, 2.000000, 3.000000], [3.000000, 4.000000, 7.000000], [5.000000, 6.000000, 11.000000]]
[[22.000000, 3.000000], [28.000000, 4.000000]]
[8.000000, 10.000000]
-/
#guard_msgs in #eval do
  let (p, q, r, w) ← transposedProducts.run (ft := .f64) (.ofList [1, 2, 3, 4, 5, 6])
    (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 2, 3, 0, 1, 0]) (.ofList [1, -1, 2])
  IO.println (repr p)
  IO.println (repr q)
  IO.println (repr r)
  IO.println (repr w)

/-- The gradient of `‖Aᵀ v‖₂²` with respect to `A`, `2 v (Aᵀ v)ᵀ`. -/
@[jit] def dTransposed (A : ℝ^[3, 2]) (v : ℝ^[3]) : ℝ^[3, 2] := ∇ (fun A => ‖Aᵀ *ᵥ v‖₂²) A

/-- info: [[16.000000, 20.000000], [-16.000000, -20.000000], [32.000000, 40.000000]] -/
#guard_msgs in #eval do
  IO.println (repr (← dTransposed.run (ft := .f64) (.ofList [1, 2, 3, 4, 5, 6]) (.ofList [1, -1, 2])))

/-! Gradients with respect to a matrix. -/

/-- The gradient of a least-squares loss with respect to the weights, `2 (W x - y) xᵀ`. -/
@[jit] def dweights (W : ℝ^[2, 3]) (x : ℝ^[3]) (y : ℝ^[2]) : ℝ^[2, 3] :=
  ∇ (fun W => ‖W * x - y‖₂²) W

/-- info: [[2.000000, 4.000000, 6.000000], [2.000000, 4.000000, 6.000000]] -/
#guard_msgs in #eval do
  IO.println (repr (← dweights.run (ft := .f64) (.ofList [1, 0, 0, 0, 1, 0]) (.ofList [1, 2, 3])
    (.ofList [0, 1])))

/-! The backward pass is simplified: no zeros are added, and no ones multiplied. -/
#guard ((dweights.stablehlo (ft := .f32)).splitOn "stablehlo.constant").length == 1

/-- A step of gradient descent on the weights. -/
@[jit] def trainStep (W : ℝ^[2, 3]) (x : ℝ^[3]) (y : ℝ^[2]) : ℝ^[2, 3] :=
  W - (0.125 : ℝ) • ∇ (fun W => ‖W * x - y‖₂²) W

/-- info: [[0.750000, -0.500000, -0.750000], [-0.250000, 0.500000, -0.750000]] -/
#guard_msgs in #eval do
  IO.println (repr (← trainStep.run (ft := .f64) (.ofList [1, 0, 0, 0, 1, 0]) (.ofList [1, 2, 3])
    (.ofList [0, 1])))

/-! Shared values inside `∇` are computed once: the backward pass of `let` is the backward pass
of a shared value. -/

/-- The gradient of a loss whose residual is a `let`. -/
@[jit] def dshared (W : ℝ^[2, 3]) (x : ℝ^[3]) (y : ℝ^[2]) : ℝ^[2, 3] :=
  ∇ (fun W => let r := W * x - y; ⟪r, r⟫) W

/-- info: [[2.000000, 4.000000, 6.000000], [2.000000, 4.000000, 6.000000]] -/
#guard_msgs in #eval do
  IO.println (repr (← dshared.run (ft := .f64) (.ofList [1, 0, 0, 0, 1, 0]) (.ofList [1, 2, 3])
    (.ofList [0, 1])))

/-! The residual's product `W * x` is computed once, not again by the backward pass. -/
#guard ((dshared.stablehlo (ft := .f32)).splitOn "stablehlo.dot_general %arg0, %arg1").length == 2

/-! Batches of programs with shared values, loops or gradients: the body is compiled once and
batched (`Expr.vmap`). -/

/-- The gradient of each example's squared error, `2 (⟪x_b, w⟫ - y_b) x_b`. -/
@[jit] def perExample (X : ℝ^[3, 2]) (y : ℝ^[3]) (w : ℝ^[2]) : ℝ^[3, 2] :=
  ⊞ b => ∇ (fun w => (⟪X b, w⟫ - y b) ^ 2) w

/-- Three steps of Euler's method for each initial state. -/
@[jit] def batchEuler (M : ℝ^[2, 2]) (x₀ : ℝ^[3, 2]) : ℝ^[3, 2] :=
  ⊞ b => (fun (x : ℝ^[2]) => x + (0.5 : ℝ) • (M * x))^[3] (x₀ b)

/-- A shared value for each row. -/
@[jit] def batchLet (X : ℝ^[3, 2]) : ℝ^[3] := ⊞ b => let v := X b + X b; ⟪v, v⟫

/-- info: [[4.000000, 0.000000], [0.000000, 6.000000], [8.000000, 8.000000]] -/
#guard_msgs in #eval do
  IO.println (repr (← perExample.run (ft := .f64) (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [0, 0, 1])
    (.ofList [2, 3])))

/-- info: [[0.250000, -1.375000], [1.375000, 0.250000], [1.625000, -1.125000]] -/
#guard_msgs in #eval do
  IO.println (repr (← batchEuler.run (ft := .f64) (.ofList [0, 1, -1, 0]) (.ofList [1, 0, 0, 1, 1, 1])))

/-- info: [20.000000, 100.000000, 244.000000] -/
#guard_msgs in #eval do IO.println (repr (← batchLet.run (ft := .f64) (.ofList [1, 2, 3, 4, 5, 6])))

/-! Per-example gradients are batched operations, not a loop over the examples. -/
#guard ((perExample.stablehlo (ft := .f32)).splitOn "batching_dims = [0] x [0]").length > 1
#guard ((perExample.stablehlo (ft := .f32)).splitOn "stablehlo.while").length == 1

/-! A long program: its guarantee is proven from its kinds of operation, which grow with it no
faster than it does. -/

/-- Twenty shared values in a row. -/
@[jit] def long (x : ℝ^[4]) : ℝ :=
  let a0 := x + x * x
  let a1 := a0 + a0 * x
  let a2 := a1 + a1 * x
  let a3 := a2 + a2 * x
  let a4 := a3 + a3 * x
  let a5 := a4 + a4 * x
  let a6 := a5 + a5 * x
  let a7 := a6 + a6 * x
  let a8 := a7 + a7 * x
  let a9 := a8 + a8 * x
  let a10 := a9 + a9 * x
  let a11 := a10 + a10 * x
  let a12 := a11 + a11 * x
  let a13 := a12 + a12 * x
  let a14 := a13 + a13 * x
  let a15 := a14 + a14 * x
  let a16 := a15 + a15 * x
  let a17 := a16 + a16 * x
  let a18 := a17 + a17 * x
  let a19 := a18 + a18 * x
  ⟪a19, x⟫


end Axle.Tests.Jit
