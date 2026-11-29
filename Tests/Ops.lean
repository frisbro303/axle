import Axle

/-! # The StableHLO Axle prints, as golden tests

Compiling is proven correct, but printing the typed StableHLO as text is trusted, so this file shows
exactly what is printed for every operation, for loops and for shared values, in `f32` and `f64`,
and the build fails if the printed text changes. Review each expected text against the StableHLO
specification. No PJRT plugin is needed. -/

open Axle Arr

namespace Axle.Tests

variable {A : Shape → Type} [ArrayOps A]

def opConst : A [2] := const [2] (1/2)
def opEye : A [2, 2] := eye 2
def opNeg (a : A [2]) : A [2] := -a
def opAbs (a : A [2]) : A [2] := abs a
def opSqrt (a : A [2]) : A [2] := sqrt a
def opExp (a : A [2]) : A [2] := exp a
def opSign (a : A [2]) : A [2] := sign a
def opAdd (a b : A [2]) : A [2] := a + b
def opSub (a b : A [2]) : A [2] := a - b
def opMul (a b : A [2]) : A [2] := a * b
def opDiv (a b : A [2]) : A [2] := a / b
def opScale (c : A []) (a : A [2]) : A [2] := c • a
def opMatmul (a : A [2, 3]) (b : A [3, 4]) : A [2, 4] := matmul a b
def opMulVec (a : A [2, 3]) (v : A [3]) : A [2] := mulVec a v
def opDot (v w : A [3]) : A [] := dot v w
def opTranspose (a : A [2, 3]) : A [3, 2] := transpose a
def opSum (a : A [2, 3]) : A [] := sum a
def opReshape (a : A [2, 3]) : A [6] := reshape [6] a

/-- `M x + b`. -/
def affine (M : A [2, 2]) (x b : A [2]) : A [2] := mulVec M x + b

/-- `x ← x + Xᵢ`: a loop over the rows of a matrix. -/
def rowSum (X : A [3, 2]) : A [2] := loop 3 0 fun i x => x + X[i]

/-- `x ← x + tᵢ`: a loop over the entries of a vector. -/
def runningSum (t : A [5]) (x₀ : A []) : A [] := loop 5 x₀ fun i x => x + t[i]

/-- `v ⊙ v` computed once and used twice. -/
def shared (v : A [3]) : A [] := share (v * v) fun y => sum y + dot y y

/-- `x ⬝ x + Σ exp x / 2`, a scalar program to differentiate. -/
def energy (x : A [3]) : A [] := dot x x + sum (exp x) / 2

/-- Its gradient, `2x + exp x / 2`. -/
def dEnergy (x : A [3]) : A [3] := grad @energy x

/-- The squared residual of a linear fit. -/
def loss (w : A [2]) (X : A [3, 2]) (y : A [3]) : A [] := dot (mulVec X w - y) (mulVec X w - y)

/-- Its gradient in the weights, `2 Xᵀ (X w - y)`, with the data held fixed. -/
def dLoss (w : A [2]) (X : A [3, 2]) (y : A [3]) : A [2] := grad @loss w X y

/-! ## Each operation -/

/--
info: func.func @main() -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x3f000000> : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opConst)

/--
info: func.func @main() -> (tensor<2x2xf32>) {
  %0 = stablehlo.iota dim = 0 : tensor<2x2xi32>
  %1 = stablehlo.iota dim = 1 : tensor<2x2xi32>
  %2 = stablehlo.compare EQ, %0, %1, SIGNED : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %3 = stablehlo.constant dense<0x3f800000> : tensor<2x2xf32>
  %4 = stablehlo.constant dense<0x00000000> : tensor<2x2xf32>
  %5 = stablehlo.select %2, %3, %4 : tensor<2x2xi1>, tensor<2x2xf32>
  return %5 : tensor<2x2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opEye)

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.negate %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opNeg)

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.abs %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opAbs)

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.sqrt %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opSqrt)

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.exponential %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opExp)

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.sign %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opSign)

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.add %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opAdd)

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.subtract %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opSub)

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opMul)

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.divide %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opDiv)

/--
info: func.func @main(%arg0: tensor<f32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %1 = stablehlo.multiply %0, %arg1 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opScale)

/--
info: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>) -> (tensor<2x4xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opMatmul)

/--
info: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opMulVec)

/--
info: func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  return %0 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opDot)

/--
info: func.func @main(%arg0: tensor<2x3xf32>) -> (tensor<3x2xf32>) {
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %0 : tensor<3x2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opTranspose)

/--
info: func.func @main(%arg0: tensor<2x3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opSum)

/--
info: func.func @main(%arg0: tensor<2x3xf32>) -> (tensor<6xf32>) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x3xf32>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opReshape)

/-! ## In `f64` -/

/--
info: func.func @main() -> (tensor<2xf64>) {
  %0 = stablehlo.constant dense<0x3fe0000000000000> : tensor<2xf64>
  return %0 : tensor<2xf64>
}
-/
#guard_msgs in #eval IO.println (stablehlo (ft := .f64) opConst)

/--
info: func.func @main() -> (tensor<2x2xf64>) {
  %0 = stablehlo.iota dim = 0 : tensor<2x2xi32>
  %1 = stablehlo.iota dim = 1 : tensor<2x2xi32>
  %2 = stablehlo.compare EQ, %0, %1, SIGNED : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %3 = stablehlo.constant dense<0x3ff0000000000000> : tensor<2x2xf64>
  %4 = stablehlo.constant dense<0x0000000000000000> : tensor<2x2xf64>
  %5 = stablehlo.select %2, %3, %4 : tensor<2x2xi1>, tensor<2x2xf64>
  return %5 : tensor<2x2xf64>
}
-/
#guard_msgs in #eval IO.println (stablehlo (ft := .f64) opEye)

/--
info: func.func @main(%arg0: tensor<2x3xf64>) -> (tensor<f64>) {
  %0 = stablehlo.constant dense<0x0000000000000000> : tensor<f64>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<2x3xf64>, tensor<f64>) -> tensor<f64>
  return %1 : tensor<f64>
}
-/
#guard_msgs in #eval IO.println (stablehlo (ft := .f64) opSum)

/-! ## Programs, loops and sharing -/

/--
info: func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %1 = stablehlo.add %0, %arg2 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo affine)

/--
info: func.func @main(%arg0: tensor<3x2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2xf32>
  %1 = stablehlo.constant dense<0> : tensor<i32>
  %2:2 = stablehlo.while(%3 = %1, %4 = %0) : tensor<i32>, tensor<2xf32>
  cond {
    %5 = stablehlo.constant dense<3> : tensor<i32>
    %6 = stablehlo.compare LT, %3, %5, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %6 : tensor<i1>
  } do {
    %7 = stablehlo.constant dense<0> : tensor<i32>
    %8 = stablehlo.dynamic_slice %arg0, %3, %7, sizes = [1, 2] : (tensor<3x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %9 = stablehlo.reshape %8 : (tensor<1x2xf32>) -> tensor<2xf32>
    %10 = stablehlo.add %4, %9 : tensor<2xf32>
    %11 = stablehlo.constant dense<1> : tensor<i32>
    %12 = stablehlo.add %3, %11 : tensor<i32>
    stablehlo.return %12, %10 : tensor<i32>, tensor<2xf32>
  }
  return %2#1 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo rowSum)

/--
info: func.func @main(%arg0: tensor<5xf32>, %arg1: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0> : tensor<i32>
  %1:2 = stablehlo.while(%2 = %0, %3 = %arg1) : tensor<i32>, tensor<f32>
  cond {
    %4 = stablehlo.constant dense<5> : tensor<i32>
    %5 = stablehlo.compare LT, %2, %4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %5 : tensor<i1>
  } do {
    %6 = stablehlo.constant dense<0> : tensor<i32>
    %7 = stablehlo.dynamic_slice %arg0, %2, sizes = [1] : (tensor<5xf32>, tensor<i32>) -> tensor<1xf32>
    %8 = stablehlo.reshape %7 : (tensor<1xf32>) -> tensor<f32>
    %9 = stablehlo.add %3, %8 : tensor<f32>
    %10 = stablehlo.constant dense<1> : tensor<i32>
    %11 = stablehlo.add %2, %10 : tensor<i32>
    stablehlo.return %11, %9 : tensor<i32>, tensor<f32>
  }
  return %1#1 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (stablehlo runningSum)

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.multiply %arg0, %arg0 : tensor<3xf32>
  %1 = stablehlo.constant dense<0x00000000> : tensor<f32>
  %2 = stablehlo.reduce(%0 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<f32>
  %3 = stablehlo.dot_general %0, %0, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  %4 = stablehlo.add %2, %3 : tensor<f32>
  return %4 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (stablehlo shared)

/--
info: func.func @main(%arg0: tensor<5xf64>, %arg1: tensor<f64>) -> (tensor<f64>) {
  %0 = stablehlo.constant dense<0> : tensor<i32>
  %1:2 = stablehlo.while(%2 = %0, %3 = %arg1) : tensor<i32>, tensor<f64>
  cond {
    %4 = stablehlo.constant dense<5> : tensor<i32>
    %5 = stablehlo.compare LT, %2, %4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %5 : tensor<i1>
  } do {
    %6 = stablehlo.constant dense<0> : tensor<i32>
    %7 = stablehlo.dynamic_slice %arg0, %2, sizes = [1] : (tensor<5xf64>, tensor<i32>) -> tensor<1xf64>
    %8 = stablehlo.reshape %7 : (tensor<1xf64>) -> tensor<f64>
    %9 = stablehlo.add %3, %8 : tensor<f64>
    %10 = stablehlo.constant dense<1> : tensor<i32>
    %11 = stablehlo.add %2, %10 : tensor<i32>
    stablehlo.return %11, %9 : tensor<i32>, tensor<f64>
  }
  return %1#1 : tensor<f64>
}
-/
#guard_msgs in #eval IO.println (stablehlo (ft := .f64) runningSum)

end Axle.Tests
